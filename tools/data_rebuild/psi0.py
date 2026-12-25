#!/usr/bin/env python
"""Rebuild the RGB clips (video.mp4) of the Ropedia W0 psi-0 benchmark.

The release ships our annotations (captions, cameras, skeleton videos, CSVs) but not the
third-party RGB. This script regenerates every 81-frame segment's video.mp4 from the public
dataset USC-PSI-Lab/psi-data exactly as we used it.

The sources are the egocentric episode videos inside the per-task archives real/<task>.zip (9 archives,
4.1 GB). Either let the script fetch the needed archives at the pinned revision and extract only the needed
episode videos (huggingface_hub; resumable, re-run to continue):
    python tools/data_rebuild/psi0.py --src <SRC> --dst <released psi0 folder> --download --workers 16
or download and unzip them yourself and run without --download:
    hf download USC-PSI-Lab/psi-data --repo-type dataset --revision f51bca1a2c0156e0016e46b37d20d4c0d03bae6d \
        --include "real/*.zip" --local-dir <SRC>
    cd <SRC>/real && for z in *.zip; do unzip -q "$z"; done
    python tools/data_rebuild/psi0.py --src <SRC> --dst <released psi0 folder> --workers 16
Either way <SRC>/real/<task>/videos/chunk-000/egocentric/episode_NNNNNN.mp4 must exist. We used revision
f51bca1a2c0156e0016e46b37d20d4c0d03bae6d (the --revision default).

Transform:
  source  <SRC>/real/<task>/videos/chunk-000/egocentric/episode_NNNNNN.mp4, 640x480, 30 fps
  frames  start_frame .. start_frame+80 (start_frame = 81*k for segment seg<k>), decoded sequentially
          from frame 0 with OpenCV; no crop, no resize
  encode  imageio-ffmpeg writer, RGB -> libx264 -crf 18 -preset fast -pix_fmt yuv420p, 30 fps.
          x264 picked 15 threads on the build machine and its output depends on the thread count,
          so -threads 15 is pinned here (with any other count the clip differs slightly).
Output: <dst>/<segment_dir>/video.mp4 (81 frames, 640x480, 30 fps).

rebuild_index.csv columns: segment_dir, source_video_path (relative to <SRC>), episode_id, start_frame,
num_frames, notes, yuv_sha256. yuv_sha256 is the SHA-256 of the decoded yuv420p planes of the clip we
used (`ffmpeg -i video.mp4 -map 0:v:0 -f hash -hash sha256 -`); it does not depend on the decoder, so a
match means the rebuilt clip is pixel-identical to ours. A mismatch is reported but not fatal: another
libx264 build may encode a few clips slightly differently.
Source hashes: source_container is the archive real/<task>.zip, source_container_sha256 its SHA-256 at the
pinned revision (= its Git LFS sha256 on Hugging Face), source_container_member the episode video inside it,
and source_sha256 the SHA-256 of that extracted episode video. Before building, every selected source video
is hashed once (cached in <out>/.source_sha256_cache.json) and a file that differs is reported as "source
differs from the pinned revision" (not fatal; --skip_source_check skips it); --download also checks each
archive it uses. If that happens, re-download at the pinned revision; if the pinned revision is no longer
available upstream, contact the dataset authors or us.

Requirements: numpy, opencv-python, imageio, imageio-ffmpeg (for its bundled ffmpeg; or pass --ffmpeg);
huggingface_hub for --download. CPU only.
"""
import argparse
import csv
import os
import random
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

from common import check_sources, hf_download, probe, read_csv, read_only, x264_revision


W, H, FPS, NF = 640, 480, 30, 81
X264_THREADS = "15"
DATASET_DIRNAME = "psi-data"   # used only to strip absolute paths in older index files
REPO = "USC-PSI-Lab/psi-data"
REVISION = "f51bca1a2c0156e0016e46b37d20d4c0d03bae6d"   # the revision we used


# ---------------------------------------------------------------- index / selection
def rel_source(p):
    """Index paths are relative to the dataset root; strip a local prefix if an absolute path slipped in."""
    if not os.path.isabs(p):
        return p
    parts = p.split("/")
    if DATASET_DIRNAME in parts:
        return "/".join(parts[len(parts) - 1 - parts[::-1].index(DATASET_DIRNAME) + 1:])
    if "real" in parts:
        return "/".join(parts[len(parts) - 1 - parts[::-1].index("real"):])
    return "/".join(["real", parts[-5]] + parts[-4:])   # real/<task>/videos/chunk-000/egocentric/episode_N.mp4


# ---------------------------------------------------------------- encode / check
def ffmpeg_exe(user):
    """--ffmpeg if given; else the first of (imageio-ffmpeg's bundled ffmpeg, ffmpeg on PATH) whose libx264 is
    the build that encoded our clips; else the first one available."""
    if user:
        return user
    import shutil
    cands = []
    try:
        import imageio_ffmpeg
        cands.append(imageio_ffmpeg.get_ffmpeg_exe())
    except ImportError:
        pass
    if shutil.which("ffmpeg"):
        cands.append(shutil.which("ffmpeg"))
    if not cands:
        sys.exit("no ffmpeg found: pip install imageio-ffmpeg, or pass --ffmpeg")
    for c in cands:
        if x264_revision(c) == X264_EXPECTED:
            return c
    return cands[0]


class Encoder:
    """The original imageio writer (libx264 crf 18, preset fast, yuv420p) plus the x264 thread pin."""

    def __init__(self, ffmpeg, path):
        import imageio.v2 as imageio
        os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg
        self.w = imageio.get_writer(path, fps=FPS, codec="libx264",
                                    ffmpeg_params=["-crf", "18", "-preset", "fast", "-threads", X264_THREADS],
                                    macro_block_size=1)

    def write(self, rgb):
        self.w.append_data(rgb)

    def close(self):
        try:
            self.w.close()
            return 0, ""
        except Exception as e:
            return 1, f"{type(e).__name__}: {e}"


X264_EXPECTED = "r3191 4613ac3"   # libx264 build that encoded our clips
X264_HINT = "the ffmpeg 7.0.2 bundled with imageio-ffmpeg 0.6.0 (pip install imageio-ffmpeg==0.6.0)"


def clip_ok(path):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return False
    try:
        n, wh, _ = probe(path)
        return n == NF and wh == (W, H)
    except Exception:
        return False


def yuv_sha256(ffmpeg, path):
    p = subprocess.run([ffmpeg, "-v", "error", "-i", path, "-map", "0:v:0", "-f", "hash", "-hash", "sha256", "-"],
                       capture_output=True, text=True)
    if p.returncode != 0 or "SHA256=" not in p.stdout:
        raise RuntimeError(f"hash failed for {path}: {p.stderr[-300:]}")
    return p.stdout.strip().split("SHA256=")[-1]


# ---------------------------------------------------------------- worker
def build_video(src_path, items, out_root, ffmpeg, overwrite, verify):
    """items: [(segment_dir, start_frame, num_frames, yuv_sha256)]. One sequential decode per source video."""
    import cv2
    cv2.setNumThreads(1)
    res, todo = [], {}
    for sd, start, n, ref_hash in items:
        out = os.path.join(out_root, sd, "video.mp4")
        if n != NF:
            res.append((sd, "FAILED", f"num_frames={n}, expected {NF}"))
        elif not overwrite and clip_ok(out):
            res.append((sd, "exists", ""))
        else:
            todo.setdefault(start, []).append((sd, out, ref_hash))
    if not todo:
        return res
    cap = cv2.VideoCapture(src_path)
    if not cap.isOpened():
        return res + [(sd, "FAILED", f"cannot open {src_path}") for v in todo.values() for sd, _, _ in v]
    last = max(todo) + NF
    open_enc = {}        # (sd) -> [proc, tmp, out, ref_hash, n_written, start]
    fi = 0
    try:
        while fi < last:
            starting = todo.get(fi, [])
            active = bool(starting) or bool(open_enc)
            if not active:
                if not cap.grab():
                    break
                fi += 1
                continue
            ok, img = cap.read()
            if not ok:
                break
            for sd, out, ref_hash in starting:
                os.makedirs(os.path.dirname(out), exist_ok=True)
                tmp = out[:-4] + ".partial.mp4"
                open_enc[sd] = [Encoder(ffmpeg, tmp), tmp, out, ref_hash, 0, fi]
            if open_enc:
                if img.shape[:2] != (H, W):
                    raise RuntimeError(f"{src_path}: source is {img.shape[1]}x{img.shape[0]}, expected {W}x{H}")
                frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                for sd in list(open_enc):
                    e = open_enc[sd]
                    e[0].write(frame)
                    e[4] += 1
                    if e[4] == NF:
                        res.append(finish(sd, e, ffmpeg, verify))
                        del open_enc[sd]
            fi += 1
    finally:
        cap.release()
    for sd, e in open_enc.items():      # source ended early
        e[0].close()
        if os.path.exists(e[1]):
            os.remove(e[1])
        res.append((sd, "FAILED", f"source ended at frame {fi}, window starts at {e[5]} (got {e[4]}/{NF} frames)"))
    started = {sd for v in todo.values() for sd, _, _ in v}
    done = {r[0] for r in res}
    for sd in sorted(started - done):
        res.append((sd, "FAILED", f"source ended at frame {fi} before the window start"))
    return res


def finish(sd, e, ffmpeg, verify):
    proc, tmp, out, ref_hash, n_in, _ = e
    rc, err = proc.close()
    if rc != 0 or not clip_ok(tmp):
        if os.path.exists(tmp):
            os.remove(tmp)
        return (sd, "FAILED", f"encode rc={rc} {err[-300:]}")
    os.replace(tmp, out)
    msg = ""
    if verify and ref_hash:
        msg = "checksum ok" if yuv_sha256(ffmpeg, out) == ref_hash else "CHECKSUM MISMATCH"
    return (sd, "built", msg)


# ---------------------------------------------------------------- source integrity / pinned download
def extract_members(zip_path, members, root):
    """Extract only the given members of zip_path under root (same relative paths)."""
    import shutil
    import zipfile
    done, missing = 0, []
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for m in members:
            if m not in names:
                missing.append(m)
                continue
            out = os.path.join(root, m)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with zf.open(m) as fi, open(out + ".part", "wb") as fo:
                shutil.copyfileobj(fi, fo, 8 << 20)
            os.replace(out + ".part", out)
            done += 1
    return done, missing


def fetch_sources(rows, src, revision, workers, cache_path, check):
    """--download for psi-data: fetch the needed real/<task>.zip (unless already in <src>/real), check them against
    source_container_sha256, and extract only the missing episode videos next to them."""
    need = defaultdict(set)          # container -> members still missing under <src>
    zsha = {}
    for r in rows:
        rel = rel_source(r["source_video_path"])
        cont = r.get("source_container") or f"real/{rel.split('/')[1]}.zip"
        zsha[os.path.join(src, cont)] = r.get("source_container_sha256", "")
        if not os.path.isfile(os.path.join(src, rel)):
            need[cont].add(r.get("source_container_member") or rel[len("real/"):])
    print(f"--download: {sum(len(v) for v in need.values())} episode videos missing, in {len(need)} archives",
          flush=True)
    if not need:
        return
    hf_download(REPO, revision, list(need), src, workers)
    have = [c for c in need if os.path.isfile(os.path.join(src, c))]
    if check:
        check_sources({os.path.join(src, c): zsha[os.path.join(src, c)] for c in have}, cache_path, workers, REVISION)
    for c in have:
        n, miss = extract_members(os.path.join(src, c), sorted(need[c]), os.path.dirname(os.path.join(src, c)))
        print(f"  {c}: extracted {n} episode videos" + (f", {len(miss)} not in the archive, e.g. {miss[0]}" if miss else ""),
              flush=True)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True,
                    help="root of the downloaded USC-PSI-Lab/psi-data dataset (the folder that contains real/)")
    ap.add_argument("--dst", required=True, help="released psi0 folder (holds rebuild_index.csv and the CSVs)")
    ap.add_argument("--index", default=None, help="rebuild index (default: <dst>/rebuild_index.csv)")
    ap.add_argument("--out", default=None, help="write clips under this root instead of --dst (same layout)")
    ap.add_argument("--only", default=None,
                    help="comma-separated list files restricting the segments: metadata CSVs (column video, "
                         "relative to --dst is fine, e.g. metadata_eval_seen.csv), CSVs with segment_dir, or text lists")
    ap.add_argument("--sample", type=int, default=0, help="build only a seeded random subset of N segments")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--overwrite", action="store_true", help="rebuild clips that already exist")
    ap.add_argument("--no_verify", action="store_true", help="skip the yuv_sha256 check of rebuilt clips")
    ap.add_argument("--ffmpeg", default=None, help="ffmpeg binary (default: imageio-ffmpeg's or the one on PATH, "
                                                   "preferring the libx264 build that encoded our clips)")
    ap.add_argument("--log", default=None, help="write a per-segment status CSV here")
    ap.add_argument("--download", action="store_true",
                    help="fetch the archives real/<task>.zip holding the missing sources into --src/real and extract "
                         "only the needed episode videos (huggingface_hub)")
    ap.add_argument("--revision", default=REVISION, help=f"dataset revision for --download (default: ours, {REVISION})")
    ap.add_argument("--download_workers", type=int, default=4)
    ap.add_argument("--skip_source_check", action="store_true",
                    help="do not compare the sha256 of the source files with the index (source_sha256 and, with "
                         "--download, source_container_sha256)")
    args = ap.parse_args()

    out_root = args.out or args.dst
    index = {r["segment_dir"]: r for r in read_csv(args.index or os.path.join(args.dst, "rebuild_index.csv"))}
    sel = list(index)
    if args.only:
        sel = read_only(args.only, args.dst)
        miss = [s for s in sel if s not in index]
        if miss:
            sys.exit(f"{len(miss)} selected segments are not in the rebuild index, e.g. {miss[:3]}")
    if args.sample and args.sample < len(sel):
        sel = sorted(random.Random(args.seed).sample(sel, args.sample))

    cache_path = os.path.join(out_root, ".source_sha256_cache.json")
    if args.download:
        fetch_sources([index[sd] for sd in sel], args.src, args.revision, args.download_workers, cache_path,
                      not args.skip_source_check)

    groups, unresolved, src_sha = defaultdict(list), [], {}
    for sd in sel:
        r = index[sd]
        rel = rel_source(r["source_video_path"])
        p = os.path.join(args.src, rel)
        if not os.path.isfile(p):
            unresolved.append((sd, rel))
            continue
        groups[p].append((sd, int(r["start_frame"]), int(r["num_frames"]), r.get("yuv_sha256", "")))
        src_sha[p] = r.get("source_sha256", "")
    ffmpeg = ffmpeg_exe(args.ffmpeg)
    print(f"[psi0] segments={len(sel)} source videos={len(groups)} unresolved={len(unresolved)} "
          f"workers={args.workers} out={out_root} ffmpeg={ffmpeg}", flush=True)
    x264 = x264_revision(ffmpeg)
    print(f"  libx264 {x264} (our clips: {X264_EXPECTED})", flush=True)
    if x264 != X264_EXPECTED:
        print(f"  note: a different libx264 build may encode a few clips slightly differently from ours "
              f". For identical clips use {X264_HINT}.", flush=True)
    for sd, rel in unresolved[:10]:
        print(f"  source not found for {sd}: {os.path.join(args.src, rel)}")
    bad_src = set()
    if not args.skip_source_check:
        bad_src = check_sources(src_sha, cache_path, args.workers, REVISION)
    bad_sd = {it[0] for p in bad_src for it in groups[p]}

    stats = defaultdict(int)
    log_rows = [(sd, "SOURCE_MISSING", rel) for sd, rel in unresolved]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(build_video, p, items, out_root, ffmpeg, args.overwrite, not args.no_verify): p
                for p, items in groups.items()}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                res = fut.result()
            except Exception as e:
                traceback.print_exc()
                res = [(it[0], "FAILED", f"{type(e).__name__}: {e}") for it in groups[futs[fut]]]
            for sd, st, msg in res:
                if sd in bad_sd:
                    msg = (msg + "; " if msg else "") + "source differs from the pinned revision"
                stats[st] += 1
                if "MISMATCH" in msg:
                    stats["checksum_mismatch"] += 1
                elif msg == "checksum ok":
                    stats["checksum_ok"] += 1
                if st == "FAILED" or "MISMATCH" in msg:
                    print(f"  {st} {sd} {msg}", flush=True)
                log_rows.append((sd, st, msg))
            if k % 200 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)} videos  {dict(stats)}  {time.time() - t0:.0f}s", flush=True)
    stats["source_missing"] = len(unresolved)
    if args.log:
        with open(args.log, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["segment_dir", "status", "message"])
            w.writerows(sorted(log_rows))
    print(f"[psi0] done in {time.time() - t0:.0f}s: built={stats['built']} exists={stats['exists']} "
          f"failed={stats['FAILED']} source_missing={len(unresolved)} checksum_ok={stats['checksum_ok']} "
          f"checksum_mismatch={stats['checksum_mismatch']} source_differs={len(bad_sd)}")
    if stats["checksum_mismatch"]:
        print(f"  note: checksum mismatches usually mean a different libx264 build (expected {X264_EXPECTED}); the "
              "clips are still usable.")
    if stats["FAILED"] or unresolved:
        sys.exit(1)


if __name__ == "__main__":
    main()
