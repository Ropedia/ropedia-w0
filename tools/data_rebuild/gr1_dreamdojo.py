#!/usr/bin/env python
"""Rebuild the RGB clips of the Ropedia W0 GR-1 / DreamDojo benchmark.

The release ships our annotations (captions, cameras, arm-skeleton videos, CSVs) but not
the third-party RGB. This script regenerates every RGB clip from the public dataset
nvidia/PhysicalAI-Robotics-GR00T-Teleop-GR1 (CC BY-NC 4.0) exactly as we used it.

Only one ego-view video per clip is needed (18,001 files, 44 GB for all splits; the eval splits alone
need 233 videos). Either let the script fetch exactly the files of the selected splits at the pinned
revision (huggingface_hub; resumable, re-run to continue; for the eval splits it also fetches the episode
parquet files and meta/ that DreamDojo's frame mapping was computed from):
    python gr1_dreamdojo.py --src <SRC> --dst <released gr1_dreamdojo folder> --split all --download --workers 16
or download the dataset yourself and run without --download:
    hf download nvidia/PhysicalAI-Robotics-GR00T-Teleop-GR1 --repo-type dataset \
        --revision 9f68429ad12535d30d1aae33b7945c79c830c8c4 --local-dir <SRC>
    python gr1_dreamdojo.py --src <SRC> --dst <released gr1_dreamdojo folder> --split all --workers 16
(the train splits need only GR1_robot/videos; the eval sets need In-lab_Eval, EgoDex_Eval and DreamDojo-HV_Eval.)
We used revision 9f68429ad12535d30d1aae33b7945c79c830c8c4 (the --revision default).

Clip types (chosen by the first component of segment_dir in rebuild_index.csv):

  train/part{1,2}/...   49-frame training windows -> stereo_left.mp4
      source frames start_frame + 2j (j = 0..48) of the 1280x800 @ 20 fps ego view,
      cv2.resize(INTER_LINEAR) of the full frame to 640x480 (anamorphic, no crop),
      libx264 crf 18, preset fast, yuv420p, 10 fps.
  eval/<set>/sample_NNNN   DreamDojo's saved evaluation GT -> gt.mp4 + first_frame.png
      source frames = the `video_frames=[...]` list in the row's notes. DreamDojo reads steps
      base_index + 2i (i = 0..49), maps each step's parquet timestamp to the nearest video
      frame and drops the baseline frame, so this is normally start_frame + 2j with
      start_frame = base_index + 2; 7 of the 233 samples have irregular timestamps and differ
      in a few frames (resolved with DreamDojo's method; the exact frames are in rebuild_index.csv);
      center crop of the width to 4:3 (1280x800 -> x 107..1172, as DreamDojo's VideoCrop),
      torchvision bilinear antialiased resize to 640x480 on float/255, x255, clamp,
      truncate to uint8; h264 qp 20, yuv420p, 10 fps (mediapy.write_video defaults).
      (original pipeline: DreamDojo groot_dreams dataloader + cosmos_predict2/action_conditioned.py)

Both encoders are run with `-threads 15`, the thread count used for the reference clips. x264
output depends on the thread count, so this pin is needed for an identical rebuild.

Checks (rebuild_index.csv columns):
  yuv_sha256     SHA-256 of the decoded yuv420p planes of the clip we used
                 (`ffmpeg -i <clip>.mp4 -map 0:v:0 -f hash -hash sha256 -`). Every rebuilt clip is compared
                 with it (--no_verify skips this). A match means the clip is pixel-identical to ours; a mismatch
                 is reported but not fatal.
  source_sha256  SHA-256 of the source video at the pinned revision (= its Git LFS sha256 on Hugging Face).
                 Every selected source is hashed once (cached in <out>/.source_sha256_cache.json) and a file
                 that differs is reported as "source differs from the pinned revision" (not fatal;
                 --skip_source_check skips it). Re-download such files at the pinned revision; if that
                 revision is no longer available upstream, contact the dataset authors or us.

Requirements: numpy, opencv-python, imageio, imageio-ffmpeg, av (PyAV); plus torch and torchvision
for the eval clips; huggingface_hub for --download. CPU only.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
import traceback
from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from common import check_sources, hf_download

W_OUT, H_OUT = 640, 480
NUM_FRAMES = 49
STRIDE = 2
FPS = 10.0
X264_THREADS = "15"
REPO = "nvidia/PhysicalAI-Robotics-GR00T-Teleop-GR1"
REVISION = "9f68429ad12535d30d1aae33b7945c79c830c8c4"   # the revision we used
VIDEO_FRAMES_RE = re.compile(r"video_frames=\[([0-9,\s]+)\]")

SPLIT_CSVS = OrderedDict([
    ("train_1pct", "metadata_train_p01.csv"),
    ("train_10pct", "metadata_train_p10.csv"),
    ("train_100pct", "metadata_train_p100.csv"),
    ("eval_inlab", "metadata_eval_inlab49f.csv"),
    ("eval_egodex", "metadata_eval_egodex49f.csv"),
    ("eval_hv", "metadata_eval_hv49f.csv"),
])


# ---------------------------------------------------------------- selection
def read_split_targets(dst, splits):
    """segment_dir -> output file name (basename of the CSV `video` column)."""
    csv.field_size_limit(10 ** 9)
    targets = OrderedDict()
    for s in splits:
        path = os.path.join(dst, SPLIT_CSVS[s])
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                sd, fn = os.path.split(r["video"])
                targets[sd] = fn
    return targets


def read_index(path):
    csv.field_size_limit(10 ** 9)
    with open(path, newline="") as f:
        return {r["segment_dir"]: r for r in csv.DictReader(f)}


def resolve_source(src_roots, rel):
    if os.path.isabs(rel):
        return rel if os.path.isfile(rel) else None
    for root in src_roots:
        p = os.path.join(root, rel)
        if os.path.isfile(p):
            return p
    return None


def dataset_root_of(video_path):
    # <ds>/videos/chunk-XXX/<video_key>/episode_N.mp4
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(video_path))))


_LEN_CACHE = {}


def episode_length(video_path):
    ds = dataset_root_of(video_path)
    if ds not in _LEN_CACHE:
        lens = {}
        p = os.path.join(ds, "meta", "episodes.jsonl")
        if os.path.isfile(p):
            with open(p) as f:
                for line in f:
                    e = json.loads(line)
                    lens[int(e["episode_index"])] = int(e["length"])
        _LEN_CACHE[ds] = lens
    ep = int(os.path.basename(video_path).split("_")[1].split(".")[0])
    return _LEN_CACHE[ds].get(ep)


# ---------------------------------------------------------------- decode
def decode_frames(video_path, wanted, decoder="cv2"):
    """Return {frame_index: RGB uint8 (H,W,3)} for the wanted indices (sequential decode)."""
    wanted = set(wanted)
    last = max(wanted)
    out = {}
    if decoder == "cv2":
        import cv2
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {video_path}")
        i = 0
        while i <= last:
            ok, bgr = cap.read()
            if not ok:
                break
            if i in wanted:
                out[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            i += 1
        cap.release()
    elif decoder == "pyav":
        import av
        with av.open(video_path) as c:
            for i, fr in enumerate(c.decode(video=0)):
                if i > last:
                    break
                if i in wanted:
                    out[i] = fr.to_ndarray(format="rgb24")
    else:
        raise ValueError(decoder)
    miss = sorted(wanted - set(out))
    if miss:
        raise RuntimeError(f"{video_path}: could not decode frames {miss[:5]}... (video too short?)")
    return out


# ---------------------------------------------------------------- transforms
def tf_squash(rgb):
    """Train: cv2 INTER_LINEAR resize of the full frame (the original clips were resized in BGR; same per channel)."""
    import cv2
    return cv2.resize(rgb, (W_OUT, H_OUT))


def tf_dreamdojo(frames_rgb):
    """Eval: DreamDojo VideoToTensor -> VideoCrop (center 4:3) -> VideoResize(bilinear, antialias) -> uint8."""
    import torch
    import torchvision.transforms.functional as TF
    from torchvision.transforms import InterpolationMode
    out = []
    for k in range(0, len(frames_rgb), 7):      # chunks keep memory low; the op is per image
        t = torch.from_numpy(np.stack(frames_rgb[k:k + 7])).to(torch.float32) / 255.0
        t = t.permute(0, 3, 1, 2)
        h, w = t.shape[-2:]
        ratio = W_OUT / H_OUT
        if w / h > ratio:
            th, tw = h, int(h * ratio)
        elif w / h < ratio:
            th, tw = int(w / ratio), w
        else:
            th, tw = h, w
        hc, wc = (h - th) // 2, (w - tw) // 2
        t = t[:, :, hc:hc + th, wc:wc + tw]
        t = TF.resize(t, [H_OUT, W_OUT], interpolation=InterpolationMode.BILINEAR, antialias=True)
        t = torch.clamp(t * 255.0, 0, 255).to(torch.uint8)
        out.append(t.permute(0, 2, 3, 1).numpy())
    return np.concatenate(out, 0)


# ---------------------------------------------------------------- encode
def ffmpeg_exe(user):
    if user:
        return user
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def encode_train(frames, path, ffmpeg):
    """Same call as for the original clips (imageio writer, libx264 crf18 preset fast), plus the thread pin."""
    import imageio.v2 as imageio
    os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg
    w = imageio.get_writer(path, fps=FPS, codec="libx264",
                           ffmpeg_params=["-crf", "18", "-preset", "fast", "-threads", X264_THREADS],
                           pixelformat="yuv420p", macro_block_size=1)
    try:
        for f in frames:
            w.append_data(np.ascontiguousarray(f))
    finally:
        w.close()


def encode_eval(frames, path, ffmpeg):
    """mediapy.write_video(path, frames, fps=10) for a 640x480 uint8 RGB clip (h264, qp 20, yuv420p)."""
    h, w = frames.shape[1:3]
    cmd = [ffmpeg, "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", f"{FPS}", "-i", "-", "-an", "-vcodec", "h264", "-pix_fmt", "yuv420p",
           "-qp", "20", "-threads", X264_THREADS, "-y", path]
    p = subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {path}: {p.stderr.decode(errors='replace')[-800:]}")


def write_png(path, rgb):
    import cv2
    tmp = path[:-4] + ".partial.png"
    if not cv2.imwrite(tmp, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"cannot write {path}")
    os.replace(tmp, path)


def read_video_rgb(path):
    import imageio.v3 as iio
    return np.asarray(iio.imread(path, plugin="pyav"))


def yuv_sha256(ffmpeg, path):
    p = subprocess.run([ffmpeg, "-v", "error", "-i", path, "-map", "0:v:0", "-f", "hash", "-hash", "sha256", "-"],
                       capture_output=True, text=True)
    if p.returncode != 0 or "SHA256=" not in p.stdout:
        raise RuntimeError(f"hash failed for {path}: {p.stderr[-300:]}")
    return p.stdout.strip().split("SHA256=")[-1]


def frames_digest(frames):
    return hashlib.sha256(np.ascontiguousarray(frames).tobytes()).hexdigest()


def clip_ok(path):
    """Cheap validity check for an existing output (non-empty, 49 frames, 640x480)."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return False
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return n == NUM_FRAMES and (w, h) == (W_OUT, H_OUT)
    except Exception:
        return False


# ---------------------------------------------------------------- worker
def build_group(video_path, items, out_root, ffmpeg, decoder, overwrite, checksums, verify):
    """items: list of (segment_dir, out_name, start_frame, num_frames, kind, explicit_frames or None, yuv_sha256).
    One decode pass per source video."""
    import cv2
    cv2.setNumThreads(1)
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    results = []
    todo = []
    ref_yuv = {it[0]: it[6] for it in items}
    for sd, fn, start, n, kind, explicit, _ in items:
        out = os.path.join(out_root, sd, fn)
        need_png = kind == "eval" and not os.path.isfile(os.path.join(out_root, sd, "first_frame.png"))
        if not overwrite and clip_ok(out) and not need_png:
            results.append((sd, "exists", ""))
            continue
        if explicit is not None:
            idx = list(explicit)
        else:
            idx = [start + STRIDE * j for j in range(n)]
            if kind == "eval":
                n_ep = episode_length(video_path)
                if n_ep is not None:
                    idx = [min(max(i, 0), n_ep - 1) for i in idx]   # DreamDojo clamps to the episode
        if len(idx) != n:
            results.append((sd, "FAILED", f"expected {n} frame indices, got {len(idx)}"))
            continue
        todo.append((sd, fn, idx, kind, out))
    if not todo:
        return results
    frames = decode_frames(video_path, {i for t in todo for i in t[2]}, decoder)
    for sd, fn, idx, kind, out in todo:
        try:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            tmp = out[:-4] + ".partial.mp4"
            if kind == "eval":
                clip = tf_dreamdojo([frames[i] for i in idx])
                encode_eval(clip, tmp, ffmpeg)
            else:
                clip = np.stack([tf_squash(frames[i]) for i in idx])
                encode_train(clip, tmp, ffmpeg)
            dec = read_video_rgb(tmp)
            if dec.shape != (NUM_FRAMES, H_OUT, W_OUT, 3):
                raise RuntimeError(f"bad output shape {dec.shape}")
            os.replace(tmp, out)
            if kind == "eval":
                write_png(os.path.join(os.path.dirname(out), "first_frame.png"), dec[0])
            msg = []
            if verify and ref_yuv.get(sd):
                msg.append("checksum ok" if yuv_sha256(ffmpeg, out) == ref_yuv[sd] else "CHECKSUM MISMATCH")
            if checksums is not None and sd in checksums:
                ok = frames_digest(dec) == checksums[sd]
                msg.append("frames checksum ok" if ok else "frames CHECKSUM MISMATCH")
            results.append((sd, "built", "; ".join(msg)))
        except Exception as e:
            results.append((sd, "FAILED", f"{type(e).__name__}: {e}"))
    return results


# ---------------------------------------------------------------- source integrity / pinned download
def download_list(rows):
    """Dataset-relative files to fetch for these index rows: the ego-view video; for eval rows also the episode
    parquet and meta/ (the inputs of DreamDojo's timestamp -> frame mapping recorded in `video_frames`)."""
    rels = []
    for r in rows:
        rel = r["source_video_path"]
        rels.append(rel)
        if r["segment_dir"].startswith("eval/"):
            ds = dataset_root_of(rel)
            chunk = rel.split("/")[-3]
            ep = os.path.splitext(os.path.basename(rel))[0]
            rels += [f"{ds}/data/{chunk}/{ep}.parquet", f"{ds}/meta/episodes.jsonl", f"{ds}/meta/info.json"]
    return rels


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, nargs="+",
                    help="root(s) of the downloaded nvidia/PhysicalAI-Robotics-GR00T-Teleop-GR1 dataset")
    ap.add_argument("--dst", required=True, help="released gr1_dreamdojo folder (holds rebuild_index.csv + CSVs)")
    ap.add_argument("--out", default=None, help="write clips under this root instead of --dst (same layout)")
    ap.add_argument("--split", nargs="+", default=["all"], choices=list(SPLIT_CSVS) + ["all"])
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--overwrite", action="store_true", help="rebuild clips that already exist")
    ap.add_argument("--decoder", default="cv2", choices=["cv2", "pyav"])
    ap.add_argument("--ffmpeg", default=None, help="ffmpeg binary (default: the one bundled with imageio-ffmpeg)")
    ap.add_argument("--sample", type=int, default=0, help="only build a seeded random subset of N clips")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_verify", action="store_true", help="skip the yuv_sha256 check of rebuilt clips")
    ap.add_argument("--checksums", default=None,
                    help="optional extra CSV segment_dir,frames_sha256 (RGB frame hashes)")
    ap.add_argument("--log", default=None, help="write a per-clip status CSV here")
    ap.add_argument("--download", action="store_true",
                    help="fetch the missing source files of the selected clips into the first --src (huggingface_hub)")
    ap.add_argument("--revision", default=REVISION, help=f"dataset revision for --download (default: ours, {REVISION})")
    ap.add_argument("--download_workers", type=int, default=4)
    ap.add_argument("--skip_source_check", action="store_true",
                    help="do not compare the sha256 of the source videos with source_sha256 of the index")
    args = ap.parse_args()

    splits = list(SPLIT_CSVS) if "all" in args.split else args.split
    out_root = args.out or args.dst
    targets = read_split_targets(args.dst, splits)
    index = read_index(os.path.join(args.dst, "rebuild_index.csv"))
    missing_idx = [sd for sd in targets if sd not in index]
    if missing_idx:
        sys.exit(f"{len(missing_idx)} segments are not in rebuild_index.csv, e.g. {missing_idx[:3]}")
    sel = list(targets)
    if args.sample and args.sample < len(sel):
        sel = sorted(random.Random(args.seed).sample(sel, args.sample))
    checksums = None
    if args.checksums:
        with open(args.checksums, newline="") as f:
            checksums = {r["segment_dir"]: r["frames_sha256"] for r in csv.DictReader(f)}

    if args.download:
        hf_download(REPO, args.revision, download_list([index[sd] for sd in sel]), args.src[0], args.download_workers)

    groups, unresolved, src_sha = defaultdict(list), [], {}
    for sd in sel:
        r = index[sd]
        p = resolve_source(args.src, r["source_video_path"])
        if p is None:
            unresolved.append((sd, r["source_video_path"]))
            continue
        kind = sd.split("/")[0]
        kind = "eval" if kind == "eval" else "train"
        m = VIDEO_FRAMES_RE.search(r.get("notes") or "")
        explicit = [int(x) for x in m.group(1).split(",")] if m else None
        groups[p].append((sd, targets[sd], int(r["start_frame"]), int(r["num_frames"]), kind, explicit,
                          r.get("yuv_sha256", "")))
        src_sha[p] = r.get("source_sha256", "")
    print(f"[gr1_dreamdojo] splits={splits} clips={len(sel)} source videos={len(groups)} "
          f"unresolved={len(unresolved)} workers={args.workers} out={out_root}", flush=True)
    for sd, rel in unresolved[:10]:
        print(f"  source not found for {sd}: {rel}")
    bad_src = set()
    if not args.skip_source_check:
        bad_src = check_sources(src_sha, os.path.join(out_root, ".source_sha256_cache.json"), args.workers, REVISION)
    bad_sd = {it[0] for p in bad_src for it in groups[p]}

    ffmpeg = ffmpeg_exe(args.ffmpeg)
    stats = defaultdict(int)
    log_rows = [(sd, "SOURCE_MISSING", rel) for sd, rel in unresolved]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(build_group, p, items, out_root, ffmpeg, args.decoder, args.overwrite, checksums,
                          not args.no_verify): p
                for p, items in groups.items()}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                res = fut.result()
            except Exception as e:
                res = [(it[0], "FAILED", f"{type(e).__name__}: {e}") for it in groups[futs[fut]]]
                traceback.print_exc()
            for sd, st, msg in res:
                if sd in bad_sd:
                    msg = (msg + "; " if msg else "") + "source differs from the pinned revision"
                stats[st] += 1
                if "MISMATCH" in msg:
                    stats["checksum_mismatch"] += 1
                elif "checksum ok" in msg:
                    stats["checksum_ok"] += 1
                if st == "FAILED" or "MISMATCH" in msg:
                    print(f"  {st} {sd} {msg}", flush=True)
                log_rows.append((sd, st, msg))
            if k % 500 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)} videos  {dict(stats)}  {time.time() - t0:.0f}s", flush=True)
    stats["source_missing"] = len(unresolved)
    if args.log:
        with open(args.log, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["segment_dir", "status", "message"])
            w.writerows(sorted(log_rows))
    stats["source_differs"] = len(bad_sd)
    print(f"[gr1_dreamdojo] done: {dict(stats)}")
    if stats["checksum_mismatch"]:
        print("  note: checksum mismatches usually mean a different libx264 build or thread count (we used the "
              "ffmpeg 7.0.2 bundled with imageio-ffmpeg 0.6.0, x264 core 164 r3191); the clips are still usable.")
    if stats["FAILED"] or unresolved:
        sys.exit(1)


if __name__ == "__main__":
    main()
