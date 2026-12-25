#!/usr/bin/env python
"""FVD of one method: all its pred clips vs the GT videos of the same clips.

Two steps (feature extraction is shardable, aggregation is one CPU call):
  eval_fvd.py --root R --method M [--shard i --nshards n --gpu g]    # I3D features
  eval_fvd.py --root R --method M --aggregate [--boot 200]           # -> metrics/M/fvd.json
FVD is a set statistic: run --aggregate with the same --manifest you want the number for
(default: the 100-clip manifest). I3D weights: $I3D_PATH, default <cache>/fvd/i3d_torchscript.pt.
Definitions: see fvd_lib.py (StyleGAN-V i3d_torchscript, 224x224, 400-d logits;
modes w16 = pooled non-overlapping 16-frame windows from frame 1, full = all frames).
GT features follow the pred clip's valid_frames and are cached under
metrics/_gtcache/fvd/.  Aggregation also reports a bootstrap std over clips
(resample clip ids with replacement, pred/GT kept paired) and a per-dataset split.
"""
import os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import fvd_lib as F


def feat_path(args, r):
    d = os.path.join(args.root, "metrics", args.method, "_fvdfeat")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{r['dataset']}__{r['clip_id']}.npz")


def extract(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    rows = C.shard_rows(C.load_manifest(args), args)
    for i, r in enumerate(rows):
        fp = feat_path(args, r)
        if os.path.exists(fp) and not args.overwrite:
            continue
        pv = C.pred_video(args.root, args.method, r)
        if not os.path.exists(pv):
            continue
        t0 = time.time()
        n = C.valid_frames(args.root, args.method, r)
        pf = F.feats_video(C.read_video(pv, n))
        gp = os.path.join(C.gtcache_dir(args.root, "fvd", r["dataset"]), f"{r['clip_id']}_T{n}.npz")
        if os.path.exists(gp):
            gz = np.load(gp); gf = {"w16": gz["w16"], "full": gz["full"]}
        else:
            gf = F.feats_video(C.read_video(C.gt_video(args.root, r), n))
            np.savez(gp, **gf)
        np.savez(fp, pred_w16=pf["w16"], pred_full=pf["full"], gt_w16=gf["w16"], gt_full=gf["full"],
                 valid_frames=n)
        print(f"[{args.shard}] {i+1}/{len(rows)} {C.key(r)} {time.time()-t0:.1f}s", flush=True)
    print("DONE extract", flush=True)


def fvd_block(P, G, clip_of_p, clip_of_g, boot, rng):
    res = {"fvd": F.frechet(P, G), "n_samples": int(len(P))}
    if boot:
        ids = np.unique(clip_of_p)
        pi = {c: np.where(clip_of_p == c)[0] for c in ids}
        gi = {c: np.where(clip_of_g == c)[0] for c in ids}
        vals = []
        for _ in range(boot):
            pick = rng.choice(ids, len(ids), replace=True)
            vals.append(F.frechet(P[np.concatenate([pi[c] for c in pick])],
                                  G[np.concatenate([gi[c] for c in pick])]))
        res["boot_std"] = float(np.std(vals))
        res["boot_p05_p95"] = [float(np.percentile(vals, 5)), float(np.percentile(vals, 95))]
    return res


def aggregate(args):
    rows = C.load_manifest(args)
    rng = np.random.default_rng(0)
    data = []
    for r in rows:
        fp = feat_path(args, r)
        if os.path.exists(fp):
            data.append((r["dataset"], C.key(r), np.load(fp)))
    out = {"method": args.method, "n_clips": len(data), "n_manifest": len(rows),
           "detector": "stylegan-v i3d_torchscript md5 8d45542982dc92282a73cb852e3c53d4",
           "resolution": 224, "boot": args.boot}
    if len(data) < 2:
        out["skipped"] = "fewer_than_2_clips"
    else:
        for ds in [None] + sorted({d[0] for d in data}):
            sub = [d for d in data if ds is None or d[0] == ds]
            if len(sub) < 2:
                continue
            blk = {"n_clips": len(sub)}
            for mode in ("w16", "full"):
                P = np.concatenate([z[f"pred_{mode}"] for _, _, z in sub])
                G = np.concatenate([z[f"gt_{mode}"] for _, _, z in sub])
                cp = np.concatenate([[k] * len(z[f"pred_{mode}"]) for _, k, z in sub])
                cg = np.concatenate([[k] * len(z[f"gt_{mode}"]) for _, k, z in sub])
                blk[f"fvd_{mode}"] = fvd_block(P, G, cp, cg, args.boot, rng) if len(P) > 1 else None
            out["all" if ds is None else f"dataset:{ds}"] = blk
    C.dump_json(out, os.path.join(args.root, "metrics", args.method, "fvd.json"))
    print(out.get("all", out), flush=True)


def main():
    ap = C.base_parser(__doc__)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--boot", type=int, default=200)
    args = C.parse(ap)
    aggregate(args) if args.aggregate else extract(args)


if __name__ == "__main__":
    main()
