#!/usr/bin/env python
"""Scorer for the Xp-Teleop, omega-HOME, psi-0 and AgiBot World benchmarks.

Protocol: 640x480, GT frames 2,4,...,80 (40 frames, the conditioning frame is never scored);
PSNR / SSIM / LPIPS(alex v0.1) + motion (mean |frame diff|) + sharpness (Laplacian var);
seen / unseen reported separately; bootstrap 95% CI on PSNR (2000 resamples, seed 0).

Layout:
  <data_root>/<metadata_dir>/metadata_<split>.csv   rows: video (GT path relative to data_root), ...
  <pred_dir>/metadata_<split>/idx<i>_pred.mp4      81-frame 640x480 predictions (row i of the CSV)
  --splits seen_split,unseen_split (default eval_seen,eval_unseen; omega-HOME: val_seen,val_unseen)
           or a single split name (e.g. AgiBot: --splits test), in which case only the overall
           ("all") columns are reported
That is exactly what scripts/infer_benchmark.sh writes.

usage: python tools/eval/score_f40.py --data_root <dir> --pred "label=<pred_dir>" [--pred ...] [--json_out x.json]
"""
import argparse, csv, json, os

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_fn

FRAMES = list(range(2, 82, 2))  # real 2..80


def read(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.asarray(out, np.uint8)


def load_pred(path):
    v = read(path)
    assert v.shape[1:3] == (480, 640) and len(v) >= 81, v.shape
    return v[FRAMES]


def psnr(a, b):
    mse = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 99.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def motion(v):
    return float(np.abs(np.diff(v.astype(np.float64).mean(-1), axis=0)).mean())


def sharp(v):
    return float(np.mean([cv2.Laplacian(f, cv2.CV_32F).var() for f in v.astype(np.float32).mean(-1)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True, help="dir the CSV 'video' paths are relative to")
    ap.add_argument("--metadata_dir", default=None, help="dir holding metadata_eval_*.csv (default: data_root)")
    ap.add_argument("--pred", action="append", required=True, help="label=<pred_dir>")
    ap.add_argument("--splits", default="eval_seen,eval_unseen", help="seen_split,unseen_split, or one split name")
    ap.add_argument("--json_out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    import lpips
    net = lpips.LPIPS(net="alex").to(a.device).eval()
    md = a.metadata_dir or a.data_root
    SPLITS = tuple(a.splits.split(","))
    assert len(SPLITS) in (1, 2), "--splits takes one name or two names: seen,unseen"
    two = len(SPLITS) == 2
    W = [dict(split=s, idx=i, gt=os.path.join(a.data_root, r["video"]))
         for s in SPLITS for i, r in enumerate(csv.DictReader(open(os.path.join(md, f"metadata_{s}.csv"), newline="")))]
    gts = {(w["split"], w["idx"]): read(w["gt"])[FRAMES] for w in W}
    gt_m, gt_s = np.mean([motion(g) for g in gts.values()]), np.mean([sharp(g) for g in gts.values()])
    res = {}
    for spec in a.pred:
        label, pdir = spec.split("=", 1); rows, missing = [], []
        for w in W:
            p = os.path.join(pdir, f"metadata_{w['split']}", f"idx{w['idx']}_pred.mp4")
            if not os.path.exists(p):
                missing.append(p); continue
            gt, pr = gts[(w["split"], w["idx"])], load_pred(p)
            s = float(np.mean([ssim_fn(gt[i], pr[i], channel_axis=2, data_range=255) for i in range(40)]))
            with torch.no_grad():
                g = torch.from_numpy(gt).permute(0, 3, 1, 2).float().div(127.5).sub(1); q = torch.from_numpy(pr).permute(0, 3, 1, 2).float().div(127.5).sub(1)
                l = float(torch.cat([net(g[i:i + 8].to(a.device), q[i:i + 8].to(a.device)).flatten().cpu() for i in range(0, 40, 8)]).mean())
            rows.append(dict(split=w["split"], idx=w["idx"], psnr=psnr(gt, pr), ssim=s, lpips=l, motion=motion(pr), sharp=sharp(pr)))
        res[label] = dict(pred_dir=pdir, rows=rows, missing=len(missing), missing_example=missing[0] if missing else None)
    m = lambda rows, k, f=lambda r: True: float(np.mean([r[k] for r in rows if f(r)])) if any(f(r) for r in rows) else float("nan")
    seen, unseen = (lambda r: r["split"] == SPLITS[0]), (lambda r: r["split"] == SPLITS[1])
    rng = np.random.default_rng(0)
    if two:
        print(f"{len(W)} windows ({sum(w['split'] == SPLITS[0] for w in W)} seen + {sum(w['split'] == SPLITS[1] for w in W)} unseen) | 640x480 | real frames 2..80 step 2 (40 frames)")
        print(f"{'model':<34}{'n':>3}{'PSNR':>7}{' 95% CI':>15}{'SSIM':>7}{'LPIPS':>7}{'motion':>8}{'sharp':>8} |{'seen PSNR/SSIM/LPIPS':>24} |{'unseen PSNR/SSIM/LPIPS':>24}")
        print(f"{'ground truth':<34}{'':>3}{'-':>7}{'':>15}{'-':>7}{'-':>7}{gt_m:8.2f}{gt_s:8.1f} |")
    else:
        print(f"{len(W)} windows (split {SPLITS[0]}, reported as all) | 640x480 | real frames 2..80 step 2 (40 frames)")
        print(f"{'model':<34}{'n':>3}{'PSNR':>7}{' 95% CI':>15}{'SSIM':>7}{'LPIPS':>7}{'motion':>8}{'sharp':>8}")
        print(f"{'ground truth':<34}{'':>3}{'-':>7}{'':>15}{'-':>7}{'-':>7}{gt_m:8.2f}{gt_s:8.1f}")
    for label, r in res.items():
        rows = r["rows"]
        if not rows:
            print(f"{label:<34} (not available: {r['missing']} missing, e.g. {r['missing_example']})"); continue
        ps = np.array([x["psnr"] for x in rows]); bs = [ps[rng.integers(0, len(ps), len(ps))].mean() for _ in range(2000)]
        r["psnr_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        tail = "" if not r["missing"] else f"  [{r['missing']} missing]"
        head = f"{label:<34}{len(rows):>3}{m(rows,'psnr'):7.2f}  [{r['psnr_ci95'][0]:5.2f},{r['psnr_ci95'][1]:5.2f}]{m(rows,'ssim'):7.3f}{m(rows,'lpips'):7.3f}{m(rows,'motion'):8.2f}{m(rows,'sharp'):8.1f}"
        if two:
            print(head + " |"
                  f"{m(rows,'psnr',seen):10.2f}{m(rows,'ssim',seen):7.3f}{m(rows,'lpips',seen):7.3f} |{m(rows,'psnr',unseen):10.2f}{m(rows,'ssim',unseen):7.3f}{m(rows,'lpips',unseen):7.3f}{tail}")
        else:
            print(head + tail)
    if a.json_out:
        json.dump(dict(frames=FRAMES, gt=dict(motion=float(gt_m), sharp=float(gt_s)), results=res), open(a.json_out, "w"), indent=1)
        print(f"\nwrote {a.json_out}")


if __name__ == "__main__":
    main()
