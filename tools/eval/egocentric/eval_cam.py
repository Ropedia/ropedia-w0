#!/usr/bin/env python
"""Camera following: DA3-Streaming recovers a camera path from the video, compared
against the conditioning trajectory data.npz:extrinsics_c2w (OpenCV, metric,
frame0 = I). Uses Umeyama alignment (Sim(3) and SE(3)) plus rotation errors.

Per clip (both for `pred` and for the GT video = estimator floor, cached once):
  ate_m        RMSE of camera centres after Umeyama Sim(3) alignment (m)
  rpe_m        mean |s*|d est| - |d gt|| over consecutive frames, s = Sim(3) scale (m/frame)
  ate_se3_m    same with rigid SE(3) alignment (no scale; DA3-nested poses are metric)
  rpe_se3_m    mean ||d est| - |d gt|| (no scale)
  rre_deg      mean_i angle(R_est_i^T R_gt_i), both re-anchored to frame 0 (deg)
  rpe_rot_deg  mean_i angle of relative-rotation mismatch between consecutive frames
  dir_cos      mean cosine between per-step translation directions
  gt_path_m    GT path length (m);  gt_rot_deg  GT total rotation of last vs first frame
Only the first valid_frames frames (run.json) of pred, GT video and trajectory are used.

usage: eval_cam.py --root R --method M [--shard i --nshards n --gpu g]
DA3-Streaming runs as a subprocess in its own environment, configured by env vars:
  DA3_STREAMING  path to <Depth-Anything-3 checkout>/da3_streaming (required)
  DA3_PY         python of the env with the depth_anything_3 deps (default: python)
  DA3_CONFIG     DA3-Streaming config (default: da3_nested_eval.yaml next to this script;
                 its weight paths are relative to $DA3_STREAMING)
The depth_anything_3 package is imported from <checkout>/src (PYTHONPATH), not from site-packages.
"""
import os, subprocess, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

DA3 = os.environ.get("DA3_STREAMING")
DA3_CFG = os.environ.get("DA3_CONFIG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "da3_nested_eval.yaml"))
DA3_PY = os.environ.get("DA3_PY", "python")
DA3_SRC = os.path.join(os.path.dirname(os.path.abspath(DA3)), "src") if DA3 else None


def umeyama(src, dst, with_scale=True):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    Cm = D.T @ S / len(src)
    U, sig, Vt = np.linalg.svd(Cm)
    F = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        F[2, 2] = -1
    R = U @ F @ Vt
    var = (S ** 2).sum() / len(src)
    s = float((sig * np.diag(F)).sum() / var) if (with_scale and var > 1e-12) else 1.0
    return s, R, mu_d - s * R @ mu_s


def run_da3(video, n, gpu):
    """first n frames of video -> ((n,4,4) c2w, None) or (None, err)."""
    work = C.mkwork("da3_")
    try:
        fr = os.path.join(work, "frames")
        os.makedirs(fr)
        import cv2
        for i, f in enumerate(C.read_video(video, n)):
            cv2.imwrite(f"{fr}/{i:05d}.jpg", cv2.cvtColor(f, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        out = os.path.join(work, "out")
        env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH=DA3_SRC, CUDA_VISIBLE_DEVICES=str(gpu), TMPDIR=work)
        r = subprocess.run([DA3_PY, "da3_streaming.py", "--image_dir", fr, "--config", os.path.abspath(DA3_CFG),
                            "--output_dir", out], cwd=DA3, env=env, capture_output=True, text=True, timeout=1800)
        p = os.path.join(out, "camera_poses.txt")
        if not os.path.exists(p):
            return None, (r.stderr or r.stdout or "")[-400:]
        rows = [l.split() for l in open(p) if l.strip()]
        return np.array([np.array(x, np.float64).reshape(4, 4) for x in rows]), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    finally:
        C.rmwork(work)


def rot_angle_deg(R):
    tr = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(tr))


def compare(est, gt):
    T = min(len(est), len(gt))
    if T < 5:
        return {"fail": f"too_few_frames T={T}"}
    est, gt = est[:T], gt[:T]
    if not (np.isfinite(est).all() and np.isfinite(gt).all()):
        return {"fail": "nonfinite"}
    # anchor both at frame 0 (GT already is; DA3 need not be)
    est = np.einsum("ij,tjk->tik", np.linalg.inv(est[0]), est)
    gt = np.einsum("ij,tjk->tik", np.linalg.inv(gt[0]), gt)
    a, b = est[:, :3, 3], gt[:, :3, 3]
    s, R, t = umeyama(a, b)
    aligned = s * (R @ a.T).T + t
    ate = float(np.sqrt(((aligned - b) ** 2).sum(1).mean()))
    da, db = np.diff(a, axis=0), np.diff(b, axis=0)
    na, nb = np.linalg.norm(da, axis=1), np.linalg.norm(db, axis=1)
    rpe = float(np.mean(np.abs(na * s - nb)))
    # metric variants (DA3 nested output is metric): rigid SE(3) alignment, no scale fit.
    # Sim(3) can inflate a near-static estimate's jitter to fit the GT path; SE(3) cannot.
    s1, R1, t1 = umeyama(a, b, with_scale=False)
    ate_se3 = float(np.sqrt((((R1 @ a.T).T + t1 - b) ** 2).sum(1).mean()))
    rpe_se3 = float(np.mean(np.abs(na - nb)))
    ok = (na > 1e-8) & (nb > 1e-8)
    cos = float(np.mean(np.sum(da[ok] / na[ok, None] * db[ok] / nb[ok, None], 1))) if ok.any() else None
    Re, Rg = est[:, :3, :3], gt[:, :3, :3]
    rre = float(rot_angle_deg(np.einsum("tji,tjk->tik", Re[1:], Rg[1:])).mean())
    ra = np.einsum("tij,tkj->tik", Re[1:], Re[:-1])
    rb = np.einsum("tij,tkj->tik", Rg[1:], Rg[:-1])
    rpe_rot = float(rot_angle_deg(np.einsum("tij,tkj->tik", ra, rb)).mean())
    return {"ate_m": ate, "rpe_m": rpe, "ate_se3_m": ate_se3, "rpe_se3_m": rpe_se3, "rre_deg": rre, "rpe_rot_deg": rpe_rot, "dir_cos": cos,
            "sim3_scale": s, "gt_path_m": float(nb.sum()),
            "gt_rot_deg": float(rot_angle_deg(Rg[-1])), "T": T}


def main():
    ap = C.base_parser(__doc__)
    args = C.parse(ap)
    if not DA3 or not os.path.isfile(os.path.join(DA3, "da3_streaming.py")):
        sys.exit("set DA3_STREAMING to <Depth-Anything-3 checkout>/da3_streaming (see README.md)")
    rows = C.shard_rows(C.load_manifest(args), args)
    outp = C.out_path(args, "cam")
    done = {} if args.overwrite else C.load_json(outp)
    for i, r in enumerate(rows):
        k = C.key(r)
        if k in done and "fail" not in (done[k].get("pred") or {}):
            continue
        t0 = time.time()
        rec = {}
        dnpz = os.path.join(C.clip_dir(args.root, r), "data.npz")
        pv = C.pred_video(args.root, args.method, r)
        if not os.path.exists(dnpz):
            done[k] = {"skipped": "no_data_npz"}
            C.dump_json(done, outp); continue
        if not os.path.exists(pv):
            done[k] = {"skipped": "missing_pred"}
            C.dump_json(done, outp); continue
        n = C.valid_frames(args.root, args.method, r)
        gt = np.load(dnpz)["extrinsics_c2w"].astype(np.float64)[:n]
        rec["valid_frames"] = n
        cp = os.path.join(C.gtcache_dir(args.root, "cam", r["dataset"]), f"{r['clip_id']}_T{n}.npy")
        pp = os.path.join(args.root, "metrics", args.method, "_campose", f"{r['dataset']}__{r['clip_id']}_T{n}.npy")
        if args.method == "_gt":
            pp = cp          # pred video == GT video: share the cached estimate
        os.makedirs(os.path.dirname(pp), exist_ok=True)
        if os.path.exists(pp):
            est, err = np.load(pp), None
        else:
            est, err = run_da3(pv, n, args.gpu)
            if est is not None:
                np.save(pp, est)
        rec["pred"] = compare(est, gt) if est is not None else {"fail": err}
        # GT-video floor: cached per (clip, T); failures are not cached
        if os.path.exists(cp):
            gest = np.load(cp)
        else:
            gest, err = run_da3(C.gt_video(args.root, r), n, args.gpu)
            if gest is not None:
                np.save(cp, gest)
        rec["gt_floor"] = compare(gest, gt) if gest is not None else {"fail": err}
        rec["sec"] = round(time.time() - t0, 1)
        done[k] = rec
        C.dump_json(done, outp)
        p = rec["pred"]
        print(f"[{args.shard}] {i+1}/{len(rows)} {k} ate={p.get('ate_m')} rre={p.get('rre_deg')} "
              f"floor_ate={rec['gt_floor'].get('ate_m')} {rec['sec']}s", flush=True)
    print("DONE", outp, flush=True)


if __name__ == "__main__":
    main()
