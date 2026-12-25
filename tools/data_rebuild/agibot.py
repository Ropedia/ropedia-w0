#!/usr/bin/env python
"""Rebuild the RGB of the Ropedia W0 AgiBot test set (50 windows).

The release ships our annotations (cameras, robot keypoints, skeleton videos, captions, CSVs) but not the
third-party RGB. This script regenerates every window's `video.mp4` from the public AgiBot World Beta
release (Hugging Face dataset agibot-world/AgiBotWorld-Beta, gated: accept the terms on the dataset page).

Only one file per window is needed: observations/<task>/<episode>/videos/head_color.mp4 (640x480, 30 fps,
AV1). On Hugging Face these files sit inside ~50 GB tar bundles (observations/<task>/<lo>-<hi>.tar, several
per task with overlapping episode ranges). `--fetch` extracts just the 50 head_color.mp4 files (~0.5 GB) with
HTTP range requests instead of downloading ~4 TB of tars: it samples tar headers every 32 MB to find the
bundle and region that hold the episode, then walks the tar headers of that region (a few hundred MB read
per episode; the bundle we used is listed in rebuild_index.csv and tried first). If you already have the
extracted Beta layout, point --src at it and skip --fetch. --fetch reads revision
2252b3fdc88dc67fa5d5e4b771e1b86f5e71c278 (the --revision default), the revision we used.

Usage:
  python tools/data_rebuild/agibot.py --src <AgiBotWorld-Beta root> --dst <released agibot folder> [--fetch]
      [--subset metadata_test.csv] [--workers 8]

Transform:
  frames   the 81 indices `frame_indices` of rebuild_index.csv (= data.npz['frame_indices']; non-uniform,
           ~every 4.5th source frame) into the 0-based decode order of head_color.mp4 (all frames decoded)
  pixels   PyAV decode -> rgb24 (frame.to_ndarray, honours the stream's tv/pc range; some sources
           are full range), no crop / resize (source and clip are both 640x480)
  encode   PyAV libx264, rgb24 -> yuv420p, crf 18, preset veryfast, slice threads x4, 30 fps
           (exactly the x264 option string recorded in our clips: threads=4 sliced_threads=1 slices=4)
Output: <dst>/<segment_dir>/video.mp4 (81 frames, 640x480, 30 fps).
PyAV wheels bundle libdav1d, so they decode the AV1 sources (OpenCV wheels usually cannot).

Rebuilt clips have the same frames, geometry, frame count and frame rate as our clips
and are re-encoded from the source videos; compare methods on the same rebuilt clips. yuv_sha256 in rebuild_index.csv
is the hash of our clip (`ffmpeg -i video.mp4 -map 0:v:0 -f hash -hash sha256 -`), kept for reference.

rebuild_index.csv (in --dst) columns: segment_dir, source_video_path (relative to the Beta root),
episode_id (<task>/<episode>), num_frames, frame_indices (space separated), yuv_sha256, source_container
(the tar bundle on Hugging Face), source_container_member (the file inside it), source_container_sha256
(SHA-256 of the bundle at the pinned revision = its Git LFS sha256), source_sha256 (SHA-256 of head_color.mp4).
Every source is hashed before building (cached in <dst>/.source_sha256_cache.json; --fetch also checks each
extracted file) and a file that differs is reported as "source differs from the pinned revision" (not fatal;
--skip_source_check skips it). Re-fetch such files at the pinned revision; if that revision is no longer
available upstream, contact the dataset authors or us.

Requirements: numpy, av (PyAV), imageio-ffmpeg (or --ffmpeg; only for the hash check); requests +
huggingface_hub for --fetch. CPU only.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tarfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

from common import check_sources, hf_check_revision, sha256_file


W, H, FPS, NF = 640, 480, 30, 81
REPO = "agibot-world/AgiBotWorld-Beta"
REVISION = "2252b3fdc88dc67fa5d5e4b771e1b86f5e71c278"  # observations unchanged since 2025-04-12


def ffmpeg_exe(user=None):
    if user:
        return user
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


# ---------------------------------------------------------------- index
def read_index(path):
    csv.field_size_limit(10 ** 9)
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"segment_dir", "source_video_path", "episode_id", "frame_indices"}
    if rows and not need <= set(rows[0]):
        sys.exit(f"{path}: expected columns {sorted(need)}; got {list(rows[0])}")
    for r in rows:
        r["idx"] = [int(v) for v in r["frame_indices"].split()]
        if len(r["idx"]) != NF:
            sys.exit(f"{r['segment_dir']}: {len(r['idx'])} frame indices, expected {NF}")
    return rows


def subset_filter(args):
    if not args.subset:
        return None
    p = args.subset if os.path.exists(args.subset) else os.path.join(args.dst, args.subset)
    with open(p, newline="") as f:
        return {os.path.dirname(r["video"]) for r in csv.DictReader(f)}


# ---------------------------------------------------------------- build
def build_one(job):
    r, src, dst, ffmpeg, check = job
    t0 = time.time()
    out_dir = os.path.join(dst, r["segment_dir"])
    rec = {"segment_dir": r["segment_dir"]}
    try:
        import av
        idx = r["idx"]
        want = set(idx)
        frames = {}
        # decode every frame in order (no seeking); frame i of the decode order = source index i
        with av.open(src) as c:
            for i, f in enumerate(c.decode(video=0)):
                if i in want:
                    frames[i] = f.to_ndarray(format="rgb24")
                if i >= idx[-1]:
                    break
        if len(frames) != len(want):
            raise RuntimeError(f"source ended before index {idx[-1]} ({len(frames)}/{len(want)} frames found)")
        if frames[idx[0]].shape != (H, W, 3):
            raise RuntimeError(f"unexpected source size {frames[idx[0]].shape}")
        os.makedirs(out_dir, exist_ok=True)
        tmp = os.path.join(out_dir, ".video.tmp.mp4")
        with av.open(tmp, "w", format="mp4") as o:
            s = o.add_stream("libx264", rate=FPS)
            s.width, s.height, s.pix_fmt = W, H, "yuv420p"
            s.options = {"crf": "18", "preset": "veryfast"}
            s.thread_type, s.thread_count = "SLICE", 4      # our clips: sliced_threads=1 threads=4 slices=4
            for i in idx:
                for p in s.encode(av.VideoFrame.from_ndarray(frames[i], format="rgb24")):
                    o.mux(p)
            for p in s.encode():
                o.mux(p)
        os.replace(tmp, os.path.join(out_dir, "video.mp4"))
        rec["status"] = "ok"
        if check and r.get("yuv_sha256"):
            h = subprocess.run([ffmpeg, "-v", "error", "-i", os.path.join(out_dir, "video.mp4"), "-map", "0:v:0",
                                "-f", "hash", "-hash", "sha256", "-"], capture_output=True, text=True).stdout
            rec["yuv_match"] = h.strip().split("=", 1)[-1] == r["yuv_sha256"]
    except Exception as e:
        rec.update(status="error", error=repr(e), tb=traceback.format_exc()[-800:])
    rec["sec"] = round(time.time() - t0, 1)
    return rec


# ---------------------------------------------------------------- --fetch: head_color.mp4 out of the HF tars
class RangeFile:
    """Random access to one HF-hosted file: one hub request to resolve the CDN url, then range GETs."""

    def __init__(self, path, revision, block=8 << 20):
        import requests
        from huggingface_hub import get_token, hf_hub_url
        self.requests = requests
        self.url = hf_hub_url(REPO, path, repo_type="dataset", revision=revision)
        self.auth = {}
        tok = get_token()
        if tok:
            self.auth["Authorization"] = f"Bearer {tok}"
        self.block, self.cache, self.nbytes = block, {}, 0
        self.resolve()

    def resolve(self):
        for _ in range(40):
            r = self.requests.head(self.url, headers=self.auth, allow_redirects=False, timeout=60)
            if r.status_code != 429:
                break
            time.sleep(int(r.headers.get("Retry-After", 30)) + 1)
        if r.status_code in (401, 403):
            sys.exit(f"{r.status_code} for {self.url}: log in (`hf auth login`) and accept the dataset terms")
        loc = r.headers.get("Location")
        if not loc:
            raise RuntimeError(f"no redirect for {self.url}: HTTP {r.status_code}")
        self.cdn = loc if loc.startswith("http") else "https://huggingface.co" + loc
        r2 = self.requests.head(self.cdn, allow_redirects=True, timeout=60)
        self.size = int(r2.headers["Content-Length"])

    def get(self, a, b):
        for k in range(8):
            try:
                r = self.requests.get(self.cdn, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=300)
                if r.status_code in (401, 403):
                    self.resolve(); continue
                r.raise_for_status()
                self.nbytes += len(r.content)
                return r.content
            except Exception:
                if k == 7:
                    raise
                time.sleep(2 * (k + 1))

    def read(self, off, n):
        out = b""
        while n > 0:
            bi = off // self.block
            if bi not in self.cache:
                if len(self.cache) > 8:
                    self.cache.clear()
                self.cache[bi] = self.get(bi * self.block, min(self.size, (bi + 1) * self.block))
            chunk = self.cache[bi][off - bi * self.block: off - bi * self.block + n]
            if not chunk:
                break
            out += chunk; off += len(chunk); n -= len(chunk)
        return out


def _header_after(rf, off, span=192 << 10):
    off = off // 512 * 512
    b = rf.get(off, min(rf.size, off + span))
    for i in range(0, len(b) - 511, 512):
        blk = b[i:i + 512]
        if blk[257:262] != b"ustar":
            continue
        try:
            ti = tarfile.TarInfo.frombuf(blk, "utf-8", "surrogateescape")
        except Exception:
            continue
        return off + i, ti.name
    return None


def tar_probes(rf, cache_file, stride=32 << 20, workers=16):
    """(offset, member name) of the first tar header after every `stride` bytes; cached per tar."""
    if os.path.exists(cache_file):
        return [tuple(x) for x in json.load(open(cache_file))]
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda o: _header_after(rf, o), range(0, rf.size, stride)))
    probes = sorted({x for x in res if x})
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    json.dump(probes, open(cache_file, "w"))
    return probes


def find_member(rf, start, ep, member):
    """walk tar headers from a known header offset until <ep>/<member> (None once past the episode)"""
    off, seen = start, False
    while off < rf.size:
        h = rf.read(off, 512)
        if len(h) < 512 or h == b"\0" * 512:
            return None
        ti = tarfile.TarInfo.frombuf(h, "utf-8", "surrogateescape")
        top = ti.name.split("/")[0]
        if top == ep:
            seen = True
        elif seen:
            return None
        if ti.name == f"{ep}/{member}":
            return off + 512, ti.size
        off += 512 + (ti.size + 511) // 512 * 512
    return None


def fetch_episode(task, ep, out_path, tars, revision, cache_dir, prefer=None):
    member = "videos/head_color.mp4"
    cands = []
    for t in tars:
        lo, hi = (int(v) for v in os.path.basename(t)[:-4].split("-"))
        if lo <= int(ep) <= hi:
            cands.append(t)
    if prefer in cands:                  # the bundle we extracted it from
        cands.remove(prefer)
        cands.insert(0, prefer)
    for t in cands:
        rf = RangeFile(t, revision)
        probes = tar_probes(rf, os.path.join(cache_dir, t.replace("/", "__") + ".json"))
        hits = [i for i, (_, n) in enumerate(probes) if n.split("/")[0] == ep]
        if not hits:
            continue
        start = probes[hits[0] - 1][0] if hits[0] > 0 else 0
        loc = find_member(rf, start, ep, member)
        if loc is None:
            continue
        a, n = loc
        data = rf.get(a, a + n)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        tmp = out_path + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, out_path)
        return t
    raise RuntimeError(f"{task}/{ep}/{member} not found in {cands}")


def fetch_all(rows, args):
    from huggingface_hub import HfApi
    api = HfApi()
    cache_dir = os.path.join(args.src, ".tar_probe_cache")
    todo = [r for r in rows if not os.path.exists(os.path.join(args.src, r["source_video_path"]))]
    print(f"--fetch: {len(todo)} head_color.mp4 to extract from {REPO}@{args.revision}", flush=True)
    if todo:
        hf_check_revision(REPO, args.revision)
    tars = {}
    for r in todo:
        task = r["episode_id"].split("/")[0]
        if task not in tars:
            tars[task] = [f.path for f in api.list_repo_tree(REPO, path_in_repo=f"observations/{task}",
                                                             repo_type="dataset", revision=args.revision)
                          if f.path.endswith(".tar")]

    def one(r):
        task, ep = r["episode_id"].split("/")
        t0 = time.time()
        try:
            out = os.path.join(args.src, r["source_video_path"])
            t = fetch_episode(task, ep, out, tars[task], args.revision, cache_dir, r.get("source_container"))
            msg = f"ok from {t} ({time.time() - t0:.0f}s)"
            if not args.skip_source_check and r.get("source_sha256") and sha256_file(out) != r["source_sha256"]:
                msg += " WARNING: source differs from the pinned revision"
            return r["episode_id"], msg
        except Exception as e:
            return r["episode_id"], f"FAILED {e!r}"

    with ThreadPoolExecutor(args.fetch_workers) as ex:
        for k, (e, msg) in enumerate(ex.map(one, todo)):
            print(f"  fetch [{k + 1}/{len(todo)}] {e} {msg}", flush=True)


# ---------------------------------------------------------------- source integrity / pinned download
# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="AgiBotWorld-Beta root (observations/<task>/<ep>/videos/head_color.mp4)")
    ap.add_argument("--dst", required=True, help="the released agibot/ folder (holds rebuild_index.csv)")
    ap.add_argument("--index", help="default: <dst>/rebuild_index.csv")
    ap.add_argument("--subset", help="only windows of this CSV (e.g. metadata_test.csv)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--ffmpeg", help="ffmpeg for the yuv hash check (default: imageio-ffmpeg's)")
    ap.add_argument("--fetch", "--download", dest="fetch", action="store_true",
                    help="extract the missing head_color.mp4 from the HF tars into --src (pinned --revision)")
    ap.add_argument("--fetch_workers", type=int, default=4)
    ap.add_argument("--revision", default=REVISION, help=f"dataset revision for --fetch (default: ours, {REVISION})")
    ap.add_argument("--skip_source_check", action="store_true",
                    help="do not compare the sha256 of the source videos with source_sha256 of the index")
    args = ap.parse_args()

    rows = read_index(args.index or os.path.join(args.dst, "rebuild_index.csv"))
    keep = subset_filter(args)
    rows = [r for r in rows if keep is None or r["segment_dir"] in keep]
    if args.limit:
        rows = rows[:args.limit]
    if args.fetch:
        fetch_all(rows, args)
    ffmpeg = ffmpeg_exe(args.ffmpeg)

    todo, missing, skipped = [], [], 0
    for r in rows:
        if not args.overwrite and os.path.exists(os.path.join(args.dst, r["segment_dir"], "video.mp4")):
            skipped += 1; continue
        s = os.path.join(args.src, r["source_video_path"])
        if not os.path.exists(s):
            missing.append(r["segment_dir"]); continue
        todo.append((r, s, args.dst, ffmpeg, True))
    print(f"{len(rows)} windows selected, {skipped} already built, {len(todo)} to build, {len(missing)} missing source",
          flush=True)
    bad_sd = set()
    if todo and not args.skip_source_check:
        bad = check_sources({j[1]: j[0].get("source_sha256", "") for j in todo},
                            os.path.join(args.dst, ".source_sha256_cache.json"), args.workers, REVISION)
        bad_sd = {j[0]["segment_dir"] for j in todo if j[1] in bad}
    results, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(build_one, j) for j in todo]
        for k, f in enumerate(as_completed(futs)):
            rec = f.result(); results.append(rec)
            print(f"[{k + 1}/{len(futs)}] {rec['segment_dir']} {rec['status']} {rec['sec']}s"
                  + ("" if rec["status"] == "ok" else f" {rec['error']}")
                  + (" WARNING: source differs from the pinned revision" if rec["segment_dir"] in bad_sd else ""),
                  flush=True)
    err = [r for r in results if r["status"] != "ok"]
    print(f"\nbuilt {len(results) - len(err)}, errors {len(err)}, missing source {len(missing)}, skipped {skipped} "
          f"({time.time() - t0:.0f}s)")
    if bad_sd:
        print(f"WARNING: {len(bad_sd)} windows were built from a source that differs from the pinned revision")
    for m in missing[:20]:
        print("  missing source:", m)
    for r in err[:20]:
        print("  error", r["segment_dir"], r["error"])
    sys.exit(1 if err or missing else 0)


if __name__ == "__main__":
    main()
