#!/usr/bin/env python
"""Arrange benchmark-CLI predictions in the layout used by the egocentric scripts.

`scripts/infer_benchmark.sh` writes `<OUT>/metadata_<split>/idx<i>_pred.mp4`, where i is the row of
the CSV. The egocentric metric scripts read `<root>/outputs/<method>/<dataset>/<clip_id>/pred.mp4`. Row i of
`metadata_ego_100.csv` is row i of `manifest_100.csv`, so this script links (or copies) each prediction to its
clip directory.

usage: python collect_preds.py --preds <OUT>/metadata_ego_100 --manifest tools/eval/egocentric/manifest_100.csv \
           --root <eval root> --method <name> [--copy]
"""
import argparse, csv, os, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--preds", required=True, help="dir with idx<i>_pred.mp4")
ap.add_argument("--manifest", required=True, help="manifest CSV (columns dataset, clip_id), same row order as the inference CSV")
ap.add_argument("--root", required=True, help="eval root; writes <root>/outputs/<method>/<dataset>/<clip_id>/pred.mp4")
ap.add_argument("--method", required=True)
ap.add_argument("--copy", action="store_true", help="copy instead of symlinking")
a = ap.parse_args()

rows = list(csv.DictReader(open(a.manifest, newline="")))
done = missing = 0
for i, r in enumerate(rows):
    src = os.path.abspath(os.path.join(a.preds, f"idx{i}_pred.mp4"))
    if not os.path.exists(src):
        missing += 1
        continue
    d = os.path.join(a.root, "outputs", a.method, r["dataset"], r["clip_id"])
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, "pred.mp4")
    if os.path.lexists(dst):
        os.remove(dst)
    shutil.copy(src, dst) if a.copy else os.symlink(src, dst)
    done += 1
print(f"{done}/{len(rows)} predictions placed under {os.path.join(a.root, 'outputs', a.method)}; {missing} missing")
