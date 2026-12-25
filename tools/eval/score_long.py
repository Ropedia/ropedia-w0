#!/usr/bin/env python
"""Score a chained long-horizon rollout frame by frame against GT (e.g. omega-HOME, ≈32 s).

A sequence is a CSV of consecutive 81-frame windows (one row per window, same columns as the benchmark CSVs,
paths relative to --data_root). The rollout is the CLI output of `--chain --chain_len N`: one
`idx{k}_pred.mp4` per window. Window 0 contributes all 81 frames; every later window drops its first frame
(the handoff frame, which is the previous window's last generated frame), so 12 windows give 81 + 11*80 = 961
frames. Global frame g maps to window ci and in-window frame j; GT is frame j of that window's video.mp4.

Metrics per frame: PSNR (RGB, 8-bit), SSIM (grayscale, 11x11 Gaussian, sigma 1.5, skimage constants),
LPIPS (AlexNet). Reported: overall mean over all frames, and the mean per window ("segment").

usage:
  python tools/eval/score_long.py --data_root <root> --csv <sequence.csv> --pred_dir <dir with idx{k}_pred.mp4> \
      [--first_idx 0] [--fps 30] [--json out.json]
--first_idx: index of the sequence's first window in the CLI's --idx numbering (when several sequences
were run in one process, e.g. sequence s of 12 windows starts at 12*s).
"""
import argparse, csv, json, os
import numpy as np
import cv2
import imageio.v2 as iio

W, H = 640, 480


def read(path):
    return [np.asarray(f) for f in iio.mimread(path, memtest=False)]


def read_gt(path):
    """GT is decoded with OpenCV, predictions with imageio."""
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(cv2.resize(f, (W, H)), cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--first_idx", type=int, default=0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--json", default="")
    ap.add_argument("--device", default=None, help="torch device for LPIPS (default: cuda if available, else cpu)")
    a = ap.parse_args()

    rows_csv = list(csv.DictReader(open(a.csv)))
    import torch, lpips
    if a.device is None:
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    net = lpips.LPIPS(net="alex").to(a.device).eval()

    def to_t(x):
        return (torch.from_numpy(x).float().permute(2, 0, 1)[None] / 127.5 - 1.0).to(a.device)

    rows, g = [], 0
    for ci, r in enumerate(rows_csv):
        pred = read(os.path.join(a.pred_dir, f"idx{a.first_idx + ci}_pred.mp4"))
        gt = read_gt(os.path.join(a.data_root, r["video"]))
        for j in range(0 if ci == 0 else 1, len(pred)):
            if j >= len(gt):
                break
            gt_f = gt[j]
            pr = cv2.resize(pred[j], (W, H)) if pred[j].shape[:2] != (H, W) else pred[j]
            mse = float(np.mean((gt_f.astype(np.float64) - pr.astype(np.float64)) ** 2))
            psnr = 10 * np.log10(255.0 ** 2 / max(mse, 1e-12))
            g1 = cv2.cvtColor(gt_f, cv2.COLOR_RGB2GRAY).astype(np.float64)
            g2 = cv2.cvtColor(pr, cv2.COLOR_RGB2GRAY).astype(np.float64)
            C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
            k, s = (11, 11), 1.5
            mu1 = cv2.GaussianBlur(g1, k, s); mu2 = cv2.GaussianBlur(g2, k, s)
            s11 = cv2.GaussianBlur(g1 * g1, k, s) - mu1 * mu1
            s22 = cv2.GaussianBlur(g2 * g2, k, s) - mu2 * mu2
            s12 = cv2.GaussianBlur(g1 * g2, k, s) - mu1 * mu2
            ssim = float(np.mean(((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) /
                                 ((mu1 ** 2 + mu2 ** 2 + C1) * (s11 + s22 + C2))))
            with torch.no_grad():
                lp = float(net(to_t(gt_f), to_t(pr)).item())
            rows.append(dict(frame=g, t=g / a.fps, seg=ci + 1, psnr=psnr, ssim=ssim, lpips=lp))
            g += 1

    segs = {}
    for r in rows:
        segs.setdefault(r["seg"], []).append(r)
    mean = lambda v, m: float(np.mean([x[m] for x in v]))
    out = dict(csv=os.path.abspath(a.csv), n_frames=len(rows),
               overall={m: mean(rows, m) for m in ("psnr", "ssim", "lpips")},
               per_seg=[dict(seg=s, t0=v[0]["t"], t1=v[-1]["t"], n=len(v), **{m: mean(v, m) for m in ("psnr", "ssim", "lpips")})
                        for s, v in sorted(segs.items())],
               rows=rows)
    if a.json:
        json.dump(out, open(a.json, "w"))
    o = out["overall"]
    print(f"{os.path.basename(a.csv)}: {len(rows)} frames, {len(segs)} windows | PSNR {o['psnr']:.2f}  SSIM {o['ssim']:.3f}  LPIPS {o['lpips']:.3f}")
    for s in out["per_seg"]:
        print(f"  seg{s['seg']:<2} {s['t0']:5.1f}-{s['t1']:5.1f}s  PSNR {s['psnr']:6.2f}  SSIM {s['ssim']:.3f}  LPIPS {s['lpips']:.3f}")


if __name__ == "__main__":
    main()
