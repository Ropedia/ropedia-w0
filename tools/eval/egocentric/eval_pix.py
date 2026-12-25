#!/usr/bin/env python
"""Pixel fidelity vs GT: PSNR / SSIM / LPIPS, per-frame then averaged over frames.

  psnr   dB, on uint8 RGB 640x480, data_range 255; per-frame MSE clamped at 1e-10
         (identical frames -> 148.1 dB instead of inf)
  ssim   skimage.metrics.structural_similarity(channel_axis=2, data_range=255),
         default 7x7 uniform window, gaussian_weights=False
  lpips  lpips.LPIPS(net='alex', version='0.1'), inputs scaled to [-1,1], full res
Frames: 1..valid_frames-1 (frame 0 = conditioning frame skipped) unless --include-first.
Per clip the per-frame arrays are also stored (for temporal curves).
"""
import os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


def main():
    ap = C.base_parser(__doc__)
    ap.add_argument("--include-first", action="store_true")
    ap.add_argument("--no-perframe", action="store_true")
    args = C.parse(ap)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import torch, lpips
    from skimage.metrics import structural_similarity
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = lpips.LPIPS(net="alex", version="0.1", verbose=False).to(dev).eval()

    rows = C.shard_rows(C.load_manifest(args), args)
    outp = C.out_path(args, "pix")
    done = {} if args.overwrite else C.load_json(outp)
    for i, r in enumerate(rows):
        k = C.key(r)
        if k in done:
            continue
        t0 = time.time()
        pv = C.pred_video(args.root, args.method, r)
        if not os.path.exists(pv):
            done[k] = {"skipped": "missing_pred"}
            C.dump_json(done, outp); continue
        n = C.valid_frames(args.root, args.method, r)
        P = C.read_video(pv, n)
        G = C.read_video(C.gt_video(args.root, r), n)
        T = min(len(P), len(G))
        if P.shape[1:] != G.shape[1:]:
            done[k] = {"skipped": f"shape_mismatch pred{P.shape} gt{G.shape}"}
            C.dump_json(done, outp); continue
        s0 = 0 if args.include_first else 1
        P, G = P[s0:T], G[s0:T]
        mse = ((P.astype(np.float64) - G.astype(np.float64)) ** 2).mean(axis=(1, 2, 3))
        psnr = 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-10))
        ssim = np.array([structural_similarity(p, g, channel_axis=2, data_range=255) for p, g in zip(P, G)])
        lp = []
        with torch.no_grad():
            for b in range(0, len(P), 16):
                tp = torch.from_numpy(P[b:b + 16]).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
                tg = torch.from_numpy(G[b:b + 16]).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
                lp.append(net(tp, tg).flatten().cpu().numpy())
        lp = np.concatenate(lp)
        rec = {"psnr": float(psnr.mean()), "ssim": float(ssim.mean()), "lpips": float(lp.mean()),
               "n_frames": int(len(P)), "first_frame": s0, "valid_frames": n,
               "sec": round(time.time() - t0, 1)}
        if n < C.N_FRAMES or T < n:
            rec["frames_read"] = T
        if not args.no_perframe:
            rec["perframe"] = {"psnr": np.round(psnr, 3).tolist(), "ssim": np.round(ssim, 4).tolist(),
                               "lpips": np.round(lp, 4).tolist()}
        done[k] = rec
        C.dump_json(done, outp)
        print(f"[{args.shard}] {i+1}/{len(rows)} {k} psnr={rec['psnr']:.2f} ssim={rec['ssim']:.3f} "
              f"lpips={rec['lpips']:.3f} {rec['sec']}s", flush=True)
    print("DONE", outp, flush=True)


if __name__ == "__main__":
    main()
