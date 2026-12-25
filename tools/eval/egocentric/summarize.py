#!/usr/bin/env python
"""Merge shard jsons and write summary tables.

  summarize.py [--root R] [--methods a,b,...]      (default: every metrics/<m>/ not starting with _, plus _gt)
1. metrics/<m>/<metric>.shard*of*.json  -> merged into metrics/<m>/<metric>.json
   (shard files are kept; a clip present in several files: the later file wins)
2. metrics/summary_long.csv  method,metric,value,n_clips
   metrics/summary.csv       one row per method (wide)
Clip-level means (macro) over all clips present in the jsons (for the benchmark table on a
given manifest use print_table.py).  "floor" columns = same metric on the GT video, over the
same clips that have a valid pred value.
"""
import argparse, csv, glob, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

METRICS = ("cam", "hand", "pix", "vbench")


def merge(mdir, metric):
    shards = sorted(glob.glob(os.path.join(mdir, f"{metric}.shard*of*.json")))
    main = os.path.join(mdir, f"{metric}.json")
    if not shards:
        return C.load_json(main)
    merged = C.load_json(main)
    for s in shards:
        merged.update(C.load_json(s))
    C.dump_json(merged, main)
    return merged


def mean(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return (float(np.mean(v)) if v else None), len(v)


def summarize_method(root, m):
    mdir = os.path.join(root, "metrics", m)
    row = {}

    def put(name, vals):
        v, n = mean(vals)
        row[name] = v
        row[name + "#n"] = n

    cam = merge(mdir, "cam")
    ok = [r for r in cam.values() if "pred" in r and "fail" not in r["pred"]]
    row["cam#fail"] = sum(1 for r in cam.values() if "pred" in r and "fail" in r["pred"])
    row["cam#skipped"] = sum(1 for r in cam.values() if "skipped" in r)
    for f in ("ate_m", "rpe_m", "ate_se3_m", "rpe_se3_m", "rre_deg", "rpe_rot_deg"):
        put(f"cam.{f}", [r["pred"][f] for r in ok])
        put(f"cam.floor.{f}", [r["gt_floor"].get(f) for r in ok if "fail" not in r["gt_floor"]])

    hand = merge(mdir, "hand")
    hs = [r for r in hand.values() if "pred" in r]
    row["hand#skipped"] = sum(1 for r in hand.values() if "skipped" in r)
    for ref in ("gt", "det_gt"):
        for f in ("pck@0.05", "pck@0.1", "l2_px", "det_rate", "hand_det_rate"):
            put(f"hand.{ref}.{f}", [r["pred"].get(ref, {}).get(f) for r in hs])
            if ref == "gt":
                put(f"hand.gt.floor.{f}", [r.get("gt_floor", {}).get("gt", {}).get(f) for r in hs
                                           if r["pred"].get("gt", {}).get(f) is not None])

    pix = merge(mdir, "pix")
    ps = [r for r in pix.values() if "psnr" in r]
    row["pix#skipped"] = sum(1 for r in pix.values() if "skipped" in r)
    for f in ("psnr", "ssim", "lpips"):
        put(f"pix.{f}", [r[f] for r in ps])

    vb = merge(mdir, "vbench")
    for d in ("subject_consistency", "background_consistency", "motion_smoothness",
              "dynamic_degree", "aesthetic_quality", "imaging_quality"):
        put(f"vbench.{d}", [r.get(d) for r in vb.values()])

    fvd = C.load_json(os.path.join(mdir, "fvd.json")).get("all", {})
    for mode in ("w16", "full"):
        b = fvd.get(f"fvd_{mode}") or {}
        row[f"fvd.{mode}"] = b.get("fvd")
        row[f"fvd.{mode}.boot_std"] = b.get("boot_std")
        row[f"fvd.{mode}#n"] = fvd.get("n_clips")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=C.DEFAULT_ROOT)
    ap.add_argument("--methods", default=None)
    a = ap.parse_args()
    mroot = os.path.join(a.root, "metrics")
    methods = a.methods.split(",") if a.methods else sorted(
        d for d in os.listdir(mroot) if os.path.isdir(os.path.join(mroot, d)) and (not d.startswith("_") or d == "_gt")
        and d not in ("code", "cache", "envs", "third_party"))
    rows = {m: summarize_method(a.root, m) for m in methods}
    keys = []
    for r in rows.values():
        keys += [k for k in r if k not in keys]
    with open(os.path.join(mroot, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method"] + keys)
        for m, r in rows.items():
            w.writerow([m] + [("" if r.get(k) is None else (round(r[k], 5) if isinstance(r[k], float) else r[k]))
                              for k in keys])
    with open(os.path.join(mroot, "summary_long.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "metric", "value", "n_clips"])
        for m, r in rows.items():
            for k in keys:
                if "#" in k:
                    continue
                w.writerow([m, k, r.get(k), r.get(k + "#n")])
    print(open(os.path.join(mroot, "summary_long.csv")).read())


if __name__ == "__main__":
    main()
