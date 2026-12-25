#!/usr/bin/env python
"""Hand keypoints: MediaPipe HandLandmarker on the video vs reference keypoints.

Detector: MediaPipe HandLandmarker (hand_landmarker.task, num_hands=2, IMAGE mode),
every STRIDE-th frame; each present reference hand is greedily matched to the
detection whose centroid (over the reference's valid joints) is nearest; a
reference hand with no detection in that frame contributes misses for all its
valid joints (never skipped).

References (640x480 px, hand order 0=left 1=right):
  gt      PRIMARY. hands.npz gt_uv (projected dataset annotation); a joint is valid iff
          gt_valid[hand] and 0<=u<640, 0<=v<480 and gt_kp3d_cam z > 0.05 m.
  det_gt  SECONDARY. the same detector run on the GT video (cached once per clip).
If hands.npz is missing, `gt` is skipped (flag gt_skipped) and only det_gt is reported.

Per clip, per reference (joints = valid reference joints on scored frames):
  pck@0.05, pck@0.1   hits / valid reference joints, threshold = frac * diag(640,480) = 40 / 80 px
  l2_px               mean L2 px over joints of matched hands (frames with >=1 detection)
  det_rate            frames with >=1 detection / frames with >=1 reference hand
  hand_det_rate       sum_frames min(#detections, #reference hands) / sum_frames #reference hands
  n_frames, n_hands, n_joints
gt_floor = the same numbers for the detector on the GT video vs `gt` (only for ref gt;
det_gt vs itself is trivially 1).
Frame 0 (the conditioning frame) is skipped unless --include-first.

The benchmark uses `--conf 0.3` (columns HandL2 / PCK@.1 / PCKm@.1 / Det = pred.gt.{l2_px, pck@0.1,
pck_matched@0.1, det_rate}). Runs on CPU. Model file: $HAND_TASK, default
<cache>/mediapipe/hand_landmarker.task (md5 15318430ea3851670fe9914116a9cfad).
"""
import os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

PCK_FRACS = (0.05, 0.1)
_DET = None


def detector(conf):
    global _DET
    if _DET is None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        kw = {}
        if conf is not None:
            kw = dict(min_hand_detection_confidence=conf, min_hand_presence_confidence=conf,
                      min_tracking_confidence=conf)
        task = os.environ.get("HAND_TASK") or os.path.join(os.environ["EGO_EVAL_CACHE"], "mediapipe", "hand_landmarker.task")
        _DET = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=task),
            running_mode=vision.RunningMode.IMAGE, num_hands=2, **kw))
    return _DET


def detect(video, n, frames_idx, conf):
    """-> ({frame: [ (21,2) px arrays ]}, H, W)"""
    import mediapipe as mp
    det = detector(conf)
    vid = C.read_video(video, n)
    out = {}
    for i in frames_idx:
        if i >= len(vid):
            break
        f = np.ascontiguousarray(vid[i])
        h, w = f.shape[:2]
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=f))
        out[i] = [np.array([[p.x * w, p.y * h] for p in hd], np.float64)
                  for hd in (r.hand_landmarks or [])]
    return out, vid.shape[1], vid.shape[2]


def det_to_array(det, T):
    """detections -> (T,2,21,2) NaN-filled (detector order); frames not run stay NaN."""
    a = np.full((T, 2, 21, 2), np.nan)
    for i, hands in det.items():
        if i < T:
            for j, hd in enumerate(hands[:2]):
                a[i, j] = hd
    return a


def array_to_det(a, frames_idx):
    return {i: [a[i, j] for j in range(2) if np.isfinite(a[i, j]).all()]
            for i in frames_idx if i < len(a)}


def score(det, ref, H, W):
    """ref (T,2,21,2), NaN for invalid joints / absent hands."""
    diag = np.hypot(H, W)
    thr = {f: f * diag for f in PCK_FRACS}
    hits = {f: 0 for f in PCK_FRACS}
    tot = 0
    # denominators restricted to reference hands the detector actually matched: separates "where the hand is"
    # from "whether the detector could find it at all" (a miss otherwise fails all 21 joints of that hand)
    hits_m = {f: 0 for f in PCK_FRACS}
    tot_m = 0
    dists = []
    fc = fd = nh = nhd = 0
    for i, hands in det.items():
        if i >= len(ref):
            continue
        vmask = np.isfinite(ref[i]).all(-1)            # (2,21)
        present = [j for j in range(ref.shape[1]) if vmask[j].any()]
        if not present:
            continue
        fc += 1
        fd += bool(hands)
        nh += len(present)
        nhd += min(len(hands), len(present))
        for j in present:
            v = vmask[j]
            g = ref[i, j][v]
            if hands:
                k = int(np.argmin([np.linalg.norm(h[v].mean(0) - g.mean(0)) for h in hands]))
                d = np.linalg.norm(hands[k][v] - g, axis=1)
                for f in PCK_FRACS:
                    n_hit = int((d < thr[f]).sum())
                    hits[f] += n_hit; hits_m[f] += n_hit
                dists += d.tolist()
                tot_m += len(g)
            tot += len(g)
    if not fc:
        return {"skipped": "no_reference_hands"}
    res = {f"pck@{f}": hits[f] / tot for f in PCK_FRACS}
    res.update({f"pck_matched@{f}": (hits_m[f] / tot_m if tot_m else None) for f in PCK_FRACS})
    res["n_joints_matched"] = tot_m
    res.update({"l2_px": float(np.mean(dists)) if dists else None, "det_rate": fd / fc,
                "hand_det_rate": nhd / nh, "n_frames": fc, "n_hands": nh, "n_joints": tot})
    return res


def load_gt_ref(cdir, n):
    p = os.path.join(cdir, "hands.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    a = z["gt_uv"].astype(np.float64)[:n].copy()
    ok = z["gt_valid"][:n].astype(bool)[..., None] & np.isfinite(a).all(-1)
    ok &= (a[..., 0] >= 0) & (a[..., 0] < C.W) & (a[..., 1] >= 0) & (a[..., 1] < C.H)
    if "gt_kp3d_cam" in z.files:
        ok &= z["gt_kp3d_cam"][:n, ..., 2] > 0.05
    a[~ok] = np.nan
    return a


def main():
    ap = C.base_parser(__doc__)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--include-first", action="store_true")
    ap.add_argument("--conf", type=float, default=None,
                    help="detection/presence/tracking confidence; default = mediapipe default (0.5). The benchmark uses 0.3")
    args = C.parse(ap)
    rows = C.shard_rows(C.load_manifest(args), args)
    outp = C.out_path(args, "hand")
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
        fidx = list(range(0 if args.include_first else args.stride, n, args.stride))
        gref = load_gt_ref(C.clip_dir(args.root, r), n)
        rec = {"valid_frames": n, "stride": args.stride, "include_first": args.include_first,
               "conf": args.conf}
        # GT-video detections on the stride grid of the full clip, cached once per clip
        tag = f"s{args.stride}_c{args.conf}"
        cp = os.path.join(C.gtcache_dir(args.root, "hand", r["dataset"]), f"{r['clip_id']}_{tag}.npy")
        if os.path.exists(cp):
            garr = np.load(cp)
        else:
            gd, _, _ = detect(C.gt_video(args.root, r), None, list(range(0, C.N_FRAMES, args.stride)), args.conf)
            garr = det_to_array(gd, C.N_FRAMES)
            np.save(cp, garr)
        gdet = array_to_det(garr, fidx)
        pdet, H, W = detect(pv, n, fidx, args.conf)
        rec["pred"] = {"det_gt": score(pdet, garr[:n], H, W)}
        if gref is None:
            rec["gt_skipped"] = "no_hands_npz"
        else:
            rec["pred"]["gt"] = score(pdet, gref, H, W)
            rec["gt_floor"] = {"gt": score(gdet, gref, C.H, C.W)}
        rec["sec"] = round(time.time() - t0, 1)
        done[k] = rec
        C.dump_json(done, outp)
        pm = rec["pred"].get("gt", rec["pred"]["det_gt"])
        print(f"[{args.shard}] {i+1}/{len(rows)} {k} pck0.1={pm.get('pck@0.1')} "
              f"det={pm.get('det_rate')} {rec['sec']}s", flush=True)
    print("DONE", outp, flush=True)


if __name__ == "__main__":
    main()
