#!/usr/bin/env python
"""Score 49-frame predictions against the eval-49f GT with DreamDojo's exact metrics.

DreamDojo (`cosmos_predict2/action_conditioned.py:406-410`) does:
    x = clamp(pred/255, 0, 1).permute(0,3,1,2)   # (T,C,H,W) in [0,1]
    y = clamp(gt  /255, 0, 1).permute(0,3,1,2)
    psnr  = piq.psnr(x, y).mean()
    ssim  = piq.ssim(x, y).mean()
    lpips = piq.LPIPS()(x, y).mean()
then averages the per-sample scalars over samples.

Both sides are decoded from mp4 here, so every model goes through the same codec
pass. DreamDojo scores arrays before encoding, so scores from this script are not
directly comparable with its published numbers.

Usage (needs `pip install piq==0.8.0`):
    python tools/eval/score_gr1.py --pred_dir <preds> --gt_root <gr1_dreamdojo folder>/eval/<set> --n 100 --out <metrics dir>
In-lab / EgoDex / HV have 100 / 65 / 68 samples.
"""
import argparse
import json
import os

import imageio.v2 as imageio
import numpy as np
import piq
import torch


def read_mp4(path, n=None):
    r = imageio.get_reader(path)
    try:
        frames = [np.asarray(f) for f in r]
    finally:
        r.close()
    if n is not None:
        frames = frames[:n]
    return np.stack(frames)


def score_pair(pred, gt, lpips_fn, device="cpu"):
    x = torch.clamp(torch.from_numpy(pred).float() / 255.0, 0, 1).permute(0, 3, 1, 2).to(device)
    y = torch.clamp(torch.from_numpy(gt).float() / 255.0, 0, 1).permute(0, 3, 1, 2).to(device)
    return {
        "psnr": float(piq.psnr(x, y).mean().item()),
        "ssim": float(piq.ssim(x, y).mean().item()),
        "lpips": float(lpips_fn(x, y).mean().item()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--pred_pattern", default="idx{i}_pred.mp4",
                    help="e.g. 'idx{i}_pred.mp4' (Ropedia W0 CLI) or '{i:04d}_pred.mp4' (DreamDojo)")
    ap.add_argument("--gt_root", default=None,
                    help="eval-49f package; GT = <root>/sample_{i:04d}/gt.mp4")
    ap.add_argument("--gt_pattern", default=None,
                    help="override: GT lives in pred_dir, e.g. '{i:04d}_gt.mp4'")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--num_frames", type=int, default=49)
    ap.add_argument("--out", required=True, help="output dir for metrics")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="LPIPS/SSIM device")
    args = ap.parse_args()
    assert args.gt_root or args.gt_pattern, "pass --gt_root (or --gt_pattern)"

    os.makedirs(args.out, exist_ok=True)
    lpips_fn = piq.LPIPS().to(args.device)
    per, missing = {}, []

    for i in range(args.n):
        pred_p = os.path.join(args.pred_dir, args.pred_pattern.format(i=i))
        if args.gt_pattern:
            gt_p = os.path.join(args.pred_dir, args.gt_pattern.format(i=i))
        else:
            gt_p = os.path.join(args.gt_root, f"sample_{i:04d}", "gt.mp4")
        if not (os.path.isfile(pred_p) and os.path.isfile(gt_p)):
            missing.append(i)
            continue
        pred = read_mp4(pred_p, args.num_frames)
        gt = read_mp4(gt_p, args.num_frames)
        if pred.shape != gt.shape:
            raise RuntimeError(f"idx {i}: pred {pred.shape} != gt {gt.shape}")
        m = score_pair(pred, gt, lpips_fn, args.device)
        per[i] = m
        print(f"[{i:04d}] psnr={m['psnr']:.3f} ssim={m['ssim']:.4f} lpips={m['lpips']:.4f}", flush=True)

    if missing:
        print(f"[warn] missing {len(missing)} samples: {missing}")
    summ = {
        "n": len(per),
        "psnr": float(np.mean([v["psnr"] for v in per.values()])),
        "ssim": float(np.mean([v["ssim"] for v in per.values()])),
        "lpips": float(np.mean([v["lpips"] for v in per.values()])),
        "missing": missing,
        "pred_dir": os.path.abspath(args.pred_dir),
        "gt": args.gt_pattern or f"{args.gt_root}/sample_XXXX/gt.mp4",
    }
    with open(os.path.join(args.out, "per_sample.json"), "w") as f:
        json.dump(per, f, indent=2)
    with open(os.path.join(args.out, "all_summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps({k: summ[k] for k in ("n", "psnr", "ssim", "lpips")}, indent=2))


if __name__ == "__main__":
    main()
