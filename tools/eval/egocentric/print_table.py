#!/usr/bin/env python
"""Print the 15 metrics of the human egocentric benchmark for one or more methods.

Each column is the mean over the manifest clips of one per-clip field (clips missing a value are
skipped; the count is printed when it differs from the manifest size):
  ATE   = cam.pred.ate_se3_m * 100 (cm)   RPE = cam.pred.rpe_se3_m * 100 (cm)   RRE = cam.pred.rre_deg
  HandL2 / PCK / PCKm / Det = hand.pred.gt.{l2_px, pck@0.1*100, pck_matched@0.1*100, det_rate*100}
                              (from an eval_hand.py run with --conf 0.3)
  PSNR / SSIM / LPIPS = pix.{psnr, ssim, lpips}
  Cons / Dyn / Aes = vbench.{subject_consistency, dynamic_degree, aesthetic_quality} * 100
  FVD16 / FVDfull = fvd.json all.{fvd_w16, fvd_full}; FVD is a set statistic, so fvd.json must have
                    been aggregated over the same manifest (a warning is printed otherwise).

usage:
  print_table.py --root R --methods my_5b,my_a14b [--manifest M] [--csv out.csv]
Per-metric directories can be overridden (default <root>/metrics), e.g. to read the hand jsons
from a separate run: --hand_dir <dir holding <method>/hand.json>.
"""
import argparse, csv, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MANIFEST = os.path.join(HERE, "manifest_100.csv")
# column: (metric file, getter on one clip record, scale)
COLS = {
    "ATE": ("cam", lambda r: r["pred"]["ate_se3_m"], 100), "RPE": ("cam", lambda r: r["pred"]["rpe_se3_m"], 100),
    "RRE": ("cam", lambda r: r["pred"]["rre_deg"], 1),
    "HandL2": ("hand", lambda r: r["pred"]["gt"]["l2_px"], 1), "PCK": ("hand", lambda r: r["pred"]["gt"]["pck@0.1"], 100),
    "PCKm": ("hand", lambda r: r["pred"]["gt"]["pck_matched@0.1"], 100), "Det": ("hand", lambda r: r["pred"]["gt"]["det_rate"], 100),
    "PSNR": ("pix", lambda r: r["psnr"], 1), "SSIM": ("pix", lambda r: r["ssim"], 1), "LPIPS": ("pix", lambda r: r["lpips"], 1),
    "Cons": ("vbench", lambda r: r["subject_consistency"], 100), "Dyn": ("vbench", lambda r: r["dynamic_degree"], 100),
    "Aes": ("vbench", lambda r: r["aesthetic_quality"], 100),
}
FMT = dict(ATE="{:.3f}", RPE="{:.3f}", RRE="{:.3f}", HandL2="{:.1f}", PCK="{:.2f}", PCKm="{:.2f}", Det="{:.2f}",
           PSNR="{:.2f}", SSIM="{:.4f}", LPIPS="{:.4f}", Cons="{:.2f}", Dyn="{:.2f}", Aes="{:.2f}",
           FVD16="{:.1f}", FVDfull="{:.1f}")


def load(d, method, metric):
    f = os.path.join(d, method, f"{metric}.json")
    return json.load(open(f)) if os.path.exists(f) else {}


def column(recs, keys, col):
    _, get, scale = COLS[col]
    vals = []
    for k in keys:
        try:
            v = get(recs[k])
            if v is not None:
                vals.append(scale * float(v))
        except (KeyError, TypeError):
            pass
    return (float(np.mean(vals)) if vals else None), len(vals)


def fvd_values(d, method, n_manifest, warn):
    f = os.path.join(d, method, "fvd.json")
    if not os.path.exists(f):
        return {}
    j = json.load(open(f))
    a = j.get("all", {})
    if a.get("n_clips") != n_manifest:
        warn.append(f"{method}: fvd.json aggregates {a.get('n_clips')} clips, manifest has {n_manifest} "
                    f"(re-run eval_fvd.py --aggregate --manifest <this manifest>)")

    def value(mode):
        item = a.get(mode)
        return item.get("fvd") if isinstance(item, dict) else item
    return {"FVD16": value("fvd_w16"), "FVDfull": value("fvd_full")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("EGO_EVAL_ROOT", "."))
    ap.add_argument("--methods", required=True, help="comma list of method names (dirs under metrics/)")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST, help="default: manifest_100.csv")
    for m in ("cam", "hand", "pix", "vbench", "fvd"):
        ap.add_argument(f"--{m}_dir", default=None, help=f"dir holding <method>/{m}.json (default <root>/metrics)")
    ap.add_argument("--csv", default=None, help="also write the table to this CSV file")
    a = ap.parse_args()
    mdir = os.path.join(a.root, "metrics")
    dirs = {m: getattr(a, f"{m}_dir") or mdir for m in ("cam", "hand", "pix", "vbench", "fvd")}
    keys = [f"{r['dataset']}/{r['clip_id']}" for r in csv.DictReader(open(a.manifest))]
    cols = list(COLS) + ["FVD16", "FVDfull"]
    warn, rows = [], []
    for m in a.methods.split(","):
        recs = {metric: load(dirs[metric], m, metric) for metric in ("cam", "hand", "pix", "vbench")}
        confs = {(recs["hand"].get(k) or {}).get("conf") for k in keys if k in recs["hand"]}
        if recs["hand"] and confs != {0.3}:
            warn.append(f"{m}: hand.json was computed with conf {sorted(map(str, confs))}; the benchmark uses --conf 0.3")
        row, ns = {}, {}
        for col in COLS:
            row[col], ns[col] = column(recs[COLS[col][0]], keys, col)
        row.update(fvd_values(dirs["fvd"], m, len(keys), warn))
        rows.append((m, row, ns))
    w = max(12, max(len(m) for m, _, _ in rows) + 2)
    print(f"manifest: {a.manifest} ({len(keys)} clips)")
    print(f"{'method':{w}}" + "".join(f"{c:>9}" for c in cols))
    for m, row, ns in rows:
        cell = lambda c: "-" if row.get(c) is None else FMT[c].format(row[c])
        print(f"{m:{w}}" + "".join(f"{cell(c):>9}" for c in cols))
        short = {c: n for c, n in ns.items() if n != len(keys)}
        if short:
            print(f"{'  n_clips':{w}}" + "".join(f"{(str(short[c]) if c in short else ''):>9}" for c in cols))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["method"] + cols)
            for m, row, _ in rows:
                wr.writerow([m] + ["" if row.get(c) is None else row[c] for c in cols])
    for x in warn:
        print("WARNING:", x, file=sys.stderr)


if __name__ == "__main__":
    main()
