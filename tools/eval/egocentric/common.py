"""Shared plumbing for the egocentric metric scripts.

Everything is keyed by (dataset, clip_id) from a manifest CSV (default:
manifest_100.csv, the 100 benchmark clips; override with --manifest). A "method" is a
directory under outputs/; the pseudo-method `_gt` resolves to the GT video itself
(used for floors / sanity rows).

Layout (relative to --root):
  evalset/<dataset>/<clip_id>/{video.mp4,data.npz,hands.npz}
  outputs/<method>/<dataset>/<clip_id>/{pred.mp4,run.json}
  metrics/<method>/<metric>.json                        merged per-clip results
  metrics/<method>/<metric>.shard{i}of{n}.json          per-shard results (merged by summarize.py)
  metrics/_gtcache/...                                  GT-side estimates, computed once per clip

Caches (model weights, temp frames) live under the cache dir:
  --cache, else $EGO_EVAL_CACHE, else <root>/metrics/cache
TORCH_HOME / HF_HOME / TMPDIR / ... default to sub-dirs of it (existing env values win).
"""
import argparse, csv, json, os, shutil, tempfile

import numpy as np

DEFAULT_ROOT = os.environ.get("EGO_EVAL_ROOT", ".")
DEFAULT_MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest_100.csv")
N_FRAMES, H, W = 81, 480, 640


def setup_cache(root, cache=None):
    """Point every cache / temp dir at <cache> (default <root>/metrics/cache). Call before importing torch."""
    cache = os.path.abspath(cache or os.environ.get("EGO_EVAL_CACHE") or os.path.join(root, "metrics", "cache"))
    os.environ["EGO_EVAL_CACHE"] = cache
    for _k, _v in (("TORCH_HOME", f"{cache}/torch"), ("HF_HOME", f"{cache}/hf"),
                   ("PIP_CACHE_DIR", f"{cache}/pip"), ("TMPDIR", f"{cache}/tmp"),
                   ("XDG_CACHE_HOME", f"{cache}/xdg"), ("MPLCONFIGDIR", f"{cache}/mpl"),
                   ("VBENCH_CACHE_DIR", f"{cache}/vbench")):
        os.environ.setdefault(_k, _v)
        os.makedirs(os.environ[_k], exist_ok=True)
    tempfile.tempdir = os.environ["TMPDIR"]
    return cache


def base_parser(desc):
    p = argparse.ArgumentParser(description=desc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=DEFAULT_ROOT, help="eval root holding evalset/, outputs/, metrics/ "
                   "(default: $EGO_EVAL_ROOT or the current directory)")
    p.add_argument("--cache", default=None, help="cache dir for weights / temp files "
                   "(default: $EGO_EVAL_CACHE or <root>/metrics/cache)")
    p.add_argument("--method", required=True, help="dir under outputs/, or _gt")
    p.add_argument("--manifest", default=DEFAULT_MANIFEST, help="clip list (default: manifest_100.csv)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--gpu", default="0", help="value for CUDA_VISIBLE_DEVICES")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    return p


def parse(ap):
    """parse_args + cache setup."""
    args = ap.parse_args()
    setup_cache(args.root, args.cache)
    return args


def load_manifest(args):
    rows = list(csv.DictReader(open(args.manifest)))
    rows.sort(key=lambda r: (r["dataset"], r["clip_id"]))
    return rows


def shard_rows(rows, args):
    rows = [r for i, r in enumerate(rows) if i % args.nshards == args.shard]
    return rows[: args.limit] if args.limit else rows


def key(r):
    return f"{r['dataset']}/{r['clip_id']}"


def clip_dir(root, r):
    return os.path.join(root, "evalset", r["dataset"], r["clip_id"])


def gt_video(root, r):
    return os.path.join(clip_dir(root, r), "video.mp4")


def pred_video(root, method, r):
    if method == "_gt":
        return gt_video(root, r)
    return os.path.join(root, "outputs", method, r["dataset"], r["clip_id"], "pred.mp4")


def valid_frames(root, method, r):
    """run.json may declare valid_frames < 81; both pred and GT are cut to it."""
    if method == "_gt":
        return N_FRAMES
    p = os.path.join(root, "outputs", method, r["dataset"], r["clip_id"], "run.json")
    if os.path.exists(p):
        try:
            v = json.load(open(p)).get("valid_frames")
            if v:
                return int(min(int(v), N_FRAMES))
        except Exception:
            pass
    return N_FRAMES


def read_video(path, n=None):
    """-> uint8 (T,H,W,3) RGB, first n frames."""
    import cv2
    cap = cv2.VideoCapture(path)
    frames = []
    while n is None or len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"cannot read {path}")
    return np.stack(frames)


def write_video(path, frames, fps=16):
    import imageio.v2 as iio
    w = iio.get_writer(path, fps=fps, codec="libx264", quality=10, macro_block_size=1,
                       ffmpeg_params=["-pix_fmt", "yuv420p"])
    for f in frames:
        w.append_data(f)
    w.close()


def out_path(args, metric):
    d = os.path.join(args.root, "metrics", args.method)
    os.makedirs(d, exist_ok=True)
    if args.nshards > 1:
        return os.path.join(d, f"{metric}.shard{args.shard}of{args.nshards}.json")
    return os.path.join(d, f"{metric}.json")


def load_json(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def dump_json(obj, p):
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_np_default)
    os.replace(tmp, p)


def _np_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def gtcache_dir(root, *parts):
    d = os.path.join(root, "metrics", "_gtcache", *parts)
    os.makedirs(d, exist_ok=True)
    return d


def mkwork(prefix):
    return tempfile.mkdtemp(prefix=prefix, dir=os.environ["TMPDIR"])


def rmwork(d):
    shutil.rmtree(d, ignore_errors=True)


def fnum(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except Exception:
        return None
