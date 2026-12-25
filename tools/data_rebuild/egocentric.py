#!/usr/bin/env python
"""Build the Ropedia W0 human egocentric test set (100 clips) from OpenAoE.

The release ships the captions, the clip list and the frame indices. This script writes, for every clip:
  video.mp4, first_frame.png   the GT video (81 frames, 640x480, 16 fps) and its first frame
  data.npz                     camera: intrinsics (81,3,3), extrinsics_c2w (81,4,4), fps
  hands.npz                    hands: gt_kp3d_cam (81,2,21,3), gt_uv (81,2,21,2), gt_valid (81,2); hand 0 = left
  skeleton.mp4                 the hand-skeleton condition video

Source: Hugging Face dataset inclusionAI/OpenAoE-2000h, pinned revision 8a61176ec60e8f498e67b25baa7c5ddb8e2633be.
Three files per clip are needed: the undistorted video, hands.npz and camera_traj.npz. `--download` fetches them;
`--list_sources` prints them.

The hand joints are computed with the MANO model, which you download yourself: register at
https://mano.is.tue.mpg.de and put MANO_LEFT.pkl and MANO_RIGHT.pkl into one folder (--mano_dir).

Usage:
  python tools/data_rebuild/egocentric.py --src <OpenAoE download folder> --dst <egocentric folder> \\
      --mano_dir <MANO folder> --download [--workers 8]

Video: the 81 source frames `src_frame_indices` of rebuild_index.csv (a 16 fps resampling in real time), centre crop to
4:3 (columns 240..1680 of 1920x1080), cv2 INTER_AREA resize to 640x480, encoded by imageio-ffmpeg (libx264, crf 10).
Hands and cameras: the same source frames, intrinsics adjusted to the crop, poses relative to frame 0.

Every source file and rebuilt video is compared with the SHA-256 values of rebuild_index.csv; differences are reported
but not fatal. An exact video match needs the libx264 bundled with imageio-ffmpeg 0.6.0.
"""
import argparse
import csv
import hashlib
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from common import check_sources, hf_check_revision, sha256_file

T, FPS, W, H = 81, 16.0, 640, 480
REPO, REVISION = "inclusionAI/OpenAoE-2000h", "8a61176ec60e8f498e67b25baa7c5ddb8e2633be"
BUILT = ("video.mp4", "first_frame.png", "data.npz", "hands.npz", "skeleton.mp4")


# ---------------------------------------------------------------- geometry
def crop_params(sw, sh):
    """center crop to 4:3 then scale to 640x480 -> (x0, y0, cw, ch, scale)"""
    if sw * 3 >= sh * 4:
        ch = sh; cw = int(round(sh * 4 / 3)); x0 = (sw - cw) // 2; y0 = 0
    else:
        cw = sw; ch = int(round(sw * 3 / 4)); x0 = 0; y0 = (sh - ch) // 2
    return x0, y0, cw, ch, W / cw


def read_frames(path, idx, sw, sh):
    """OpenCV seek to idx[0]-1, sequential read, crop, INTER_AREA, BGR->RGB."""
    import cv2
    x0, y0, cw, ch, _ = crop_params(sw, sh)
    need = {v: None for v in idx}
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx[0] - 1))
    i = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    while i <= idx[-1]:
        ok, f = cap.read()
        if not ok:
            break
        if i in need:
            if f.shape[1] != sw or f.shape[0] != sh:
                raise RuntimeError(f"decoded {f.shape[1]}x{f.shape[0]} != expected {sw}x{sh}")
            f = cv2.resize(f[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_AREA)
            need[i] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    frames = [need[v] for v in idx]
    if any(f is None for f in frames):
        raise RuntimeError("short decode")
    return frames


def write_clip(frames, out_dir):
    import imageio.v2 as imageio
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, ".video.tmp.mp4")
    vw = imageio.get_writer(tmp, fps=FPS, quality=8, macro_block_size=1)
    for rgb in frames:
        vw.append_data(rgb)
    vw.close()
    os.replace(tmp, os.path.join(out_dir, "video.mp4"))
    tmp = os.path.join(out_dir, ".first_frame.tmp.png")
    imageio.imwrite(tmp, frames[0], format="png")
    os.replace(tmp, os.path.join(out_dir, "first_frame.png"))


# ---------------------------------------------------------------- hashes
def ffmpeg_exe(user=None):
    if user:
        return user
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def yuv_sha256(path, ffmpeg):
    out = subprocess.run([ffmpeg, "-v", "error", "-i", path, "-map", "0:v:0", "-f", "hash", "-hash", "sha256", "-"],
                         capture_output=True, text=True, check=True).stdout.strip()
    return out.split("=", 1)[-1]


def png_sha256(path):
    import imageio.v2 as imageio
    a = np.ascontiguousarray(imageio.imread(path))
    return hashlib.sha256(a.tobytes()).hexdigest()


# ---------------------------------------------------------------- index
def read_index(path):
    csv.field_size_limit(10 ** 9)
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"segment_dir", "dataset", "source_video_path", "src_w", "src_h", "src_frame_indices"}
    if rows and not need <= set(rows[0]):
        sys.exit(f"{path}: expected columns {sorted(need)}; got {list(rows[0])}")
    for r in rows:
        r["idx"] = [int(v) for v in r["src_frame_indices"].split()]
        if len(r["idx"]) != T:
            sys.exit(f"{r['segment_dir']}: {len(r['idx'])} frame indices, expected {T}")
    return rows


def clip_filter(args):
    if not args.manifest:
        return None
    p = args.manifest if os.path.isabs(args.manifest) or os.path.exists(args.manifest) else os.path.join(args.dst, args.manifest)
    with open(p, newline="") as f:
        return {f"{r['dataset']}/{r['clip_id']}" for r in csv.DictReader(f)}


def src_path(args, r):
    return os.path.join(args.src, r["source_video_path"])


def ann_files(r):
    """repo paths of the hand and camera annotations of a clip"""
    d = f"{r['source_video_path'].split('/')[0]}/ego_process/ego_hands_reconstruction"
    return {"hands_sha256": f"{d}/hands.npz", "camera_sha256": f"{d}/camera_traj.npz"}


# ---------------------------------------------------------------- hands and cameras
def write_annotations(r, src_root, mano_dir, out):
    import imageio.v2 as imageio
    from mano import hand_joints, load_mano
    from ropedia_w0.utils.data.hand_skeleton_render import draw_hand
    files = ann_files(r)
    hands = np.load(os.path.join(src_root, files["hands_sha256"]))
    cam = np.load(os.path.join(src_root, files["camera_sha256"]))
    idx = r["idx"]
    # intrinsics of the cropped and resized frames
    x0, y0, _, _, s = crop_params(int(r["src_w"]), int(r["src_h"]))
    K = cam["intrinsic"].astype(np.float64)
    K[0, 0] *= s; K[1, 1] *= s
    K[0, 2] = (K[0, 2] - x0) * s; K[1, 2] = (K[1, 2] - y0) * s
    # camera-to-world poses relative to frame 0
    c2w = cam["cam_c2w"].astype(np.float64)[idx]
    c2w = np.einsum("ij,njk->nik", np.linalg.inv(c2w[0]), c2w)
    # 21 joints per hand in the camera frame and their projection
    kp = np.stack([hand_joints(load_mano(mano_dir, side), *(hands[k][h][idx].astype(np.float64) for k in
                                                         ("pred_hand_pose", "pred_betas", "pred_rot_cam", "pred_trans_cam")))
                   for h, side in enumerate(("left", "right"))], axis=1)
    valid = (hands["pred_valid"].T > 0.5)[idx]
    z = kp[..., 2]
    uv = (kp @ K.T)[..., :2] / np.clip(z, 1e-6, None)[..., None]

    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, ".skeleton.tmp.mp4")
    vw = imageio.get_writer(tmp, fps=FPS, quality=8, macro_block_size=1)
    for t in range(T):
        canvas = np.zeros((H, W, 3), np.uint8)
        for h in range(2):
            if valid[t, h]:
                draw_hand(canvas, np.where(z[t, h, :, None] > 0.05, uv[t, h], np.nan))
        vw.append_data(canvas)
    vw.close()
    np.savez(os.path.join(out, "data.npz"), intrinsics=np.repeat(K[None], T, 0), extrinsics_c2w=c2w, fps=np.float64(FPS))
    np.savez(os.path.join(out, "hands.npz"), gt_kp3d_cam=kp, gt_uv=uv, gt_valid=valid)
    os.replace(tmp, os.path.join(out, "skeleton.mp4"))


# ---------------------------------------------------------------- worker
def build_one(job):
    r, src, dst, ffmpeg, check, delete_after, check_src, src_root, mano_dir = job
    t0 = time.time()
    out = os.path.join(dst, r["segment_dir"])
    rec = {"segment_dir": r["segment_dir"]}
    try:
        if check_src and r.get("source_sha256"):
            rec["source_match"] = sha256_file(src) == r["source_sha256"] and all(
                sha256_file(os.path.join(src_root, f)) == r[k] for k, f in ann_files(r).items() if r.get(k))
        write_annotations(r, src_root, mano_dir, out)
        frames = read_frames(src, r["idx"], int(r["src_w"]), int(r["src_h"]))
        write_clip(frames, out)
        rec["status"] = "ok"
        if check:
            if r.get("yuv_sha256"):
                rec["yuv_match"] = yuv_sha256(os.path.join(out, "video.mp4"), ffmpeg) == r["yuv_sha256"]
            if r.get("first_frame_sha256"):
                rec["first_frame_match"] = png_sha256(os.path.join(out, "first_frame.png")) == r["first_frame_sha256"]
    except Exception as e:
        rec.update(status="error", error=repr(e), tb=traceback.format_exc()[-800:])
    if delete_after and os.path.exists(src):
        os.remove(src)
    rec["sec"] = round(time.time() - t0, 1)
    return rec


# ---------------------------------------------------------------- source integrity / pinned download
def download(r, args):
    from huggingface_hub import hf_hub_download
    for f in list(ann_files(r).values()) + [r["source_video_path"]]:
        path = hf_hub_download(REPO, f, repo_type="dataset", revision=args.revision, local_dir=args.src)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="download folder of inclusionAI/OpenAoE-2000h")
    ap.add_argument("--dst", required=True, help="the egocentric/ folder of the benchmark data (holds rebuild_index.csv)")
    ap.add_argument("--mano_dir", help="folder with MANO_LEFT.pkl and MANO_RIGHT.pkl")
    ap.add_argument("--index", help="default: <dst>/rebuild_index.csv")
    ap.add_argument("--manifest", help="only clips of this manifest (e.g. manifest_100.csv)")
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (smoke test)")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no_check", action="store_true", help="skip the yuv/first-frame hash comparison")
    ap.add_argument("--ffmpeg", help="ffmpeg used for the yuv hash (default: imageio-ffmpeg's)")
    ap.add_argument("--list_sources", action="store_true", help="print the needed source files and exit")
    ap.add_argument("--download", action="store_true", help="fetch missing sources with huggingface_hub")
    ap.add_argument("--revision", default=REVISION, help="dataset revision used by --download (default: the pinned one)")
    ap.add_argument("--skip_source_check", action="store_true",
                    help="do not compare the sha256 of the source videos with source_sha256 of the index")
    ap.add_argument("--download_workers", type=int, default=4)
    ap.add_argument("--delete_downloaded", action="store_true",
                    help="with --download: delete each source this run downloaded once its clip is built "
                         "(keeps disk use to a few GB)")
    args = ap.parse_args()

    rows = read_index(args.index or os.path.join(args.dst, "rebuild_index.csv"))
    keep = clip_filter(args)
    rows = [r for r in rows if keep is None or r["segment_dir"] in keep]
    if args.limit:
        rows = rows[:args.limit]
    if args.list_sources:
        for r in rows:
            print("\n".join([r["source_video_path"], *ann_files(r).values()]))
        return
    if not args.mano_dir or not all(os.path.exists(os.path.join(args.mano_dir, f"MANO_{h}.pkl")) for h in ("LEFT", "RIGHT")):
        sys.exit("--mano_dir must hold MANO_LEFT.pkl and MANO_RIGHT.pkl (register at https://mano.is.tue.mpg.de)")
    ffmpeg = ffmpeg_exe(args.ffmpeg)

    todo, skipped, missing = [], 0, []
    for r in rows:
        out = os.path.join(args.dst, r["segment_dir"])
        if not args.overwrite and all(os.path.exists(os.path.join(out, f)) for f in BUILT):
            skipped += 1; continue
        todo.append(r)
    print(f"{len(rows)} clips selected, {skipped} already built, {len(todo)} to build", flush=True)

    results, t0 = [], time.time()
    have = lambda r: all(os.path.exists(os.path.join(args.src, f)) for f in [r["source_video_path"], *ann_files(r).values()])
    local = [r for r in todo if have(r)]
    remote = [r for r in todo if not have(r)]
    if not args.download:
        missing += [r["segment_dir"] for r in remote]
        remote = []
    if remote:
        hf_check_revision(REPO, args.revision)
    bad_local, checked_local = set(), set()
    if local and not args.skip_source_check:
        expected = {src_path(args, r): r.get("source_sha256", "") for r in local}
        for r in local:
            expected.update({os.path.join(args.src, f): r.get(k, "") for k, f in ann_files(r).items()})
        bad = check_sources(expected,
                            os.path.join(args.dst, ".source_sha256_cache.json"), args.workers, REVISION)
        bad_local = {r["segment_dir"] for r in local if {src_path(args, r), *(os.path.join(args.src, f) for f in ann_files(r).values())} & bad}
        checked_local = {r["segment_dir"] for r in local if r.get("source_sha256")}
    with ProcessPoolExecutor(args.workers) as ex, ThreadPoolExecutor(args.download_workers) as dl:
        futs = {}
        for r in local:
            futs[ex.submit(build_one, (r, src_path(args, r), args.dst, ffmpeg, not args.no_check, False, False,
                                       args.src, args.mano_dir))] = r
        # --download: fetch in parallel, keep at most ~2*download_workers sources waiting on disk
        pending = {}
        it = iter(remote)
        def refill():
            while len(pending) < 2 * args.download_workers:
                r = next(it, None)
                if r is None:
                    return
                pending[dl.submit(download, r, args)] = r
        refill()
        while pending:
            done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for f in done:
                r = pending.pop(f)
                try:
                    s = f.result()
                except Exception as e:
                    results.append({"segment_dir": r["segment_dir"], "status": "error", "error": f"download: {e!r}", "sec": 0})
                    continue
                futs[ex.submit(build_one, (r, s, args.dst, ffmpeg, not args.no_check, args.delete_downloaded,
                                           not args.skip_source_check, args.src, args.mano_dir))] = r
            # do not run ahead of the builders by more than a few sources
            while sum(not f.done() for f in futs) >= 2 * args.workers:
                time.sleep(0.5)
            refill()
        for k, f in enumerate(as_completed(futs)):
            rec = f.result(); results.append(rec)
            if rec["segment_dir"] in checked_local:
                rec["source_match"] = rec["segment_dir"] not in bad_local
            flag = "" if rec["status"] == "ok" else f" {rec.get('error')}"
            if rec.get("source_match") is False:
                flag += " WARNING: source differs from the pinned revision"
            if rec.get("yuv_match") is False or rec.get("first_frame_match") is False:
                flag += f" hash mismatch (yuv={rec.get('yuv_match')} first_frame={rec.get('first_frame_match')})"
            print(f"[{k + 1}/{len(futs)}] {rec['segment_dir']} {rec['status']} {rec['sec']}s{flag}", flush=True)

    ok = [r for r in results if r["status"] == "ok"]
    err = [r for r in results if r["status"] != "ok"]
    print(f"\nbuilt {len(ok)}, errors {len(err)}, missing source {len(missing)}, skipped {skipped} "
          f"({time.time() - t0:.0f}s)")
    if not args.no_check and ok:
        n = sum(1 for r in ok if "yuv_match" in r)
        print(f"pixel-identical to our clips: video {sum(1 for r in ok if r.get('yuv_match'))}/{n}, "
              f"first_frame {sum(1 for r in ok if r.get('first_frame_match'))}/{sum(1 for r in ok if 'first_frame_match' in r)}")
    nbad = sum(1 for r in results if r.get("source_match") is False)
    nchk = sum(1 for r in results if "source_match" in r)
    if nchk:
        print(f"source check: {nchk - nbad}/{nchk} sources match the pinned revision")
    if nbad:
        print(f"WARNING: {nbad} clips were built from a source that differs from the pinned revision; re-download "
              "those sources at the pinned revision (if it is no longer available, contact the dataset authors or us)")
    for m in missing[:20]:
        print("  missing source for", m)
    for r in err[:20]:
        print("  error", r["segment_dir"], r["error"])
    sys.exit(1 if err or missing else 0)


if __name__ == "__main__":
    main()
