"""e1_uf_postprocess.py -- documented post-processing of the R1-M5 finite-T
unstable-region battery output (tag 2026-11-19_unstable_finiteT).

Why: methods M3 (inner_gl) and M4 (ismc_mixture) are evaluated at a FROZEN
saddle; the first version of e1_unstable_finiteT.py wrote their estimate columns
but left M,q,Q,chi blank in methods.csv.  They were all evaluated at the same
"best GH saddle" per point, which run.json records in
`best_saddle_per_point`.  This script fills those four columns for those rows
and keeps the raw table as methods_asrun.csv (nothing is dropped or changed in
the estimate columns).

Usage: python scripts/e1_uf_postprocess.py --tag 2026-11-19_unstable_finiteT
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = ROOT / "data" / "processed" / "E1_quadrature_convergence"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="2026-11-19_unstable_finiteT")
    args = ap.parse_args()
    d = DATA_ROOT / args.tag
    run = json.loads((d / "run.json").read_text())
    best = run["best_saddle_per_point"]
    src = d / "methods.csv"
    raw = d / "methods_asrun.csv"
    if not raw.exists():
        shutil.copyfile(src, raw)
    rows = list(csv.DictReader(open(raw)))
    filled = 0
    for r in rows:
        if r["method"] in ("inner_gl", "ismc_mixture") and not r.get("M"):
            b = best.get(r["id"])
            if not b:
                continue
            r["M"] = b["M"]
            r["q"] = b["q"]
            r["Q"] = b["Q"]
            chi = (float(r["Delta"]) ** 2) * (b["q"] - b["Q"]) if "Delta" in r else ""
            r["chi"] = chi
            r["n_v"] = b["n_v"]
            r["n_u"] = b["n_u"]
            filled += 1
    fields = list(rows[0].keys())
    with open(src, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (d / "postprocess.json").write_text(json.dumps(dict(
        script="code/E1_quadrature_convergence/scripts/e1_uf_postprocess.py",
        action="filled M,q,Q,chi,n_v,n_u for frozen-saddle rows (inner_gl, "
               "ismc_mixture) from run.json best_saddle_per_point",
        rows_filled=filled, raw_file="methods_asrun.csv",
        note="estimate columns unchanged; raw table kept"), indent=2))
    print(f"filled {filled} frozen-saddle rows; wrote {src}")


if __name__ == "__main__":
    main()
