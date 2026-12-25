"""Helpers shared by the rebuild scripts in this folder: source download at a pinned Hugging Face revision,
source integrity check, and small video / CSV readers."""
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor


def read_csv(path):
    csv.field_size_limit(10 ** 9)
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_only(spec, dst):
    """--only: comma-separated files; metadata CSVs (column `video`), CSVs with `segment_dir`, or plain lists."""
    sel = []
    for path in spec.split(","):
        path = path.strip()
        if not os.path.isfile(path) and os.path.isfile(os.path.join(dst, path)):
            path = os.path.join(dst, path)
        with open(path, newline="") as f:
            head = f.readline()
        cols = [c.strip() for c in head.strip().split(",")]
        if "segment_dir" in cols or "video" in cols:
            for r in read_csv(path):
                sel.append(r["segment_dir"] if "segment_dir" in r else os.path.dirname(r["video"]))
        else:
            with open(path) as f:
                sel += [ln.strip().rstrip("/") for ln in f if ln.strip()]
    return list(dict.fromkeys(s[:-len("/video.mp4")] if s.endswith("/video.mp4") else s for s in sel))


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _sha_job(path):
    try:
        return path, sha256_file(path)
    except OSError as e:
        return path, f"error: {e}"


def check_sources(expected, cache_path, workers, revision):
    """expected: {local source path: sha256 of that file at the pinned revision}. Hashes every file once (cached in
    cache_path by path, size and mtime) and warns about files that differ. Never fatal; returns the differing paths."""
    import json
    expected = {p: h for p, h in expected.items() if h}
    cache = {}
    try:
        with open(cache_path) as f:
            cache = json.load(f)
    except (OSError, ValueError):
        pass
    got, todo = {}, []
    for p in expected:
        st = os.stat(p)
        c = cache.get(os.path.abspath(p))
        if c and c[0] == st.st_size and c[1] == st.st_mtime_ns:
            got[p] = c[2]
        else:
            todo.append(p)
    if todo:
        print(f"  source check: hashing {len(todo)} source files (sha256; cached in {cache_path})", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for p, h in ex.map(_sha_job, todo, chunksize=4):
                got[p] = h
                if not h.startswith("error"):
                    st = os.stat(p)
                    cache[os.path.abspath(p)] = [st.st_size, st.st_mtime_ns, h]
        try:
            os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
            with open(cache_path + ".tmp", "w") as f:
                json.dump(cache, f)
            os.replace(cache_path + ".tmp", cache_path)
        except OSError as e:
            print(f"  note: could not write {cache_path}: {e}")
    bad = sorted(p for p, h in expected.items() if got.get(p) != h)
    for p in bad[:20]:
        print(f"  WARNING: source differs from the pinned revision {revision}: {p} "
              f"(sha256 {got.get(p)}, expected {expected[p]})", flush=True)
    if bad:
        print(f"  WARNING: {len(bad)}/{len(expected)} source files differ from the pinned revision. Their clips are "
              "rebuilt anyway but will probably not match ours. Re-download them at the pinned revision (--download "
              "with the default --revision); if that revision is no longer available, contact the dataset authors "
              "or us.", flush=True)
    else:
        print(f"  source check: {len(expected)}/{len(expected)} source files match the pinned revision", flush=True)
    return set(bad)


def hf_check_revision(repo, revision):
    """Fail early, with a clear message, if the pinned revision is gone or the gated terms are not accepted."""
    from huggingface_hub import HfApi
    try:
        HfApi().dataset_info(repo, revision=revision)
    except Exception as e:
        name = type(e).__name__
        if "RevisionNotFound" in name:
            sys.exit(f"revision {revision} of {repo} is not available on Hugging Face any more. The clips can only be "
                     "rebuilt exactly from that revision: contact the dataset authors or us.")
        if "Gated" in name or "401" in str(e) or "403" in str(e):
            sys.exit(f"{repo} is gated: accept its terms on the dataset page and log in (`hf auth login`). ({e})")
        raise


def hf_download(repo, revision, rels, root, workers):
    """Fetch dataset-relative files at `revision` into root with huggingface_hub (skips files already there;
    an interrupted download resumes on the next run). Returns the files that failed."""
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import hf_hub_download
    rels = sorted(set(rels))
    todo = [r for r in rels if not os.path.isfile(os.path.join(root, r))]
    if not todo:
        print(f"--download: all {len(rels)} files already under {root}", flush=True)
        return []
    print(f"--download: {len(todo)} of {len(rels)} files missing under {root}; fetching from {repo}@{revision}",
          flush=True)
    hf_check_revision(repo, revision)

    def one(rel):
        err = None
        for k in range(3):
            try:
                hf_hub_download(repo, rel, repo_type="dataset", revision=revision, local_dir=root)
                return rel, None
            except Exception as e:
                err = e
                if "NotFound" in type(e).__name__:
                    break
                time.sleep(5 * (k + 1))
        return rel, err

    failed = []
    with ThreadPoolExecutor(workers) as ex:
        for k, (rel, err) in enumerate(ex.map(one, todo), 1):
            if err is not None:
                failed.append(rel)
                print(f"  download FAILED {rel}: {type(err).__name__}: {err}", flush=True)
            if k % 100 == 0 or k == len(todo):
                print(f"  downloaded {k - len(failed)}/{len(todo)} (failed {len(failed)})", flush=True)
    return failed


def probe(path):
    import cv2
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n, wh, fps


def x264_revision(ffmpeg):
    """'rNNNN hash' of the libx264 linked into ffmpeg, read from the SEI of a tiny test encode."""
    import re
    data = subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:d=0.1", "-c:v", "libx264",
                           "-f", "h264", "-"], capture_output=True).stdout
    m = re.search(rb"x264 - core \d+ (r\d+ [0-9a-f]+)", data)
    return m.group(1).decode() if m else "unknown"
