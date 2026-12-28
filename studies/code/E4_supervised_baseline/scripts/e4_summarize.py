#!/usr/bin/env python3
"""Summarise the 560 E4 training jobs into per-cell statistics + meta.json."""
from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PKG))  # studies
sys.path.insert(0, HERE)

TAG = "2026-11-18_main"
RUNS = os.path.join(ROOT, "data", "processed", "E4_supervised_baseline", TAG, "runs")
OUT = os.path.join(ROOT, "data", "processed", "E4_supervised_baseline", TAG)

MAIN_CELLS = [(a, d, N, enc, loss, 1.0)
              for a in (0.3, 1.2) for d in (0.3, 0.6) for N in (100, 200, 500)
              for enc in ("aggregated", "raw3p") for loss in ("logistic", "hinge")]
KAPPA_CELLS = [(0.3, 0.6, 500, enc, "hinge", k)
               for k in (0.5, 2.0) for enc in ("aggregated", "raw3p")]


def run_path(alpha, Delta, N, rep, enc, loss, kappa=1.0):
    k = "" if kappa == 1.0 else f"_k{kappa}"
    return os.path.join(RUNS, f"{enc}_{loss}_a{alpha}_D{Delta}_N{N}_r{rep}{k}.npz")


def load_cell(alpha, Delta, N, enc, loss, kappa=1.0, reps=range(10)):
    recs = []
    for rep in reps:
        p = run_path(alpha, Delta, N, rep, enc, loss, kappa)
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=False)
        recs.append(dict(Acc=float(z["Acc"]), M=float(z["M_emp"]),
                         Q=float(z["Q_emp"]), align=float(z["align"]),
                         Dplus2=float(z["Dplus2"]), Dminus2=float(z["Dminus2"]),
                         converged=json.loads(str(z["info"]))["converged"],
                         grad=json.loads(str(z["info"]))["grad_norm_Lsum_rel"]))
    return recs


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for cell in MAIN_CELLS + KAPPA_CELLS:
        alpha, Delta, N, enc, loss, kappa = cell
        recs = load_cell(alpha, Delta, N, enc, loss, kappa)
        if not recs:
            print(f"[e4_summarize] MISSING {cell}", flush=True)
            continue
        n_conv = sum(r["converged"] for r in recs)
        for key in ("Acc", "M", "Q", "align", "Dplus2", "Dminus2"):
            vals = np.array([r[key] for r in recs])
            rows.append(dict(alpha=alpha, Delta=Delta, N=N, encoding=enc,
                             loss=loss, kappa=kappa, quantity=key,
                             n=len(vals), n_conv=n_conv,
                             mean=float(vals.mean()),
                             sd=float(vals.std(ddof=1)),
                             sem=float(vals.std(ddof=1) / np.sqrt(len(vals)))))
    path = os.path.join(OUT, "summary.csv")
    with open(path, "w", newline="") as fh:
        dw = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        dw.writeheader()
        dw.writerows(rows)
    meta = dict(generated_by="code/E4_supervised_baseline/scripts/e4_summarize.py",
                generated_at=datetime.now().isoformat(timespec="seconds"),
                tag=TAG, n_cells=len(MAIN_CELLS + KAPPA_CELLS),
                cells=list(MAIN_CELLS + KAPPA_CELLS),
                n_rows=len(rows),
                protocol_note="see config/config.json; data/init/test seeds identical to "
                              "fig/gaussian_theory_experiment_comparison triplet runs (paired)",
                grad_tol=1e-6)
    with open(os.path.join(OUT, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[e4_summarize] wrote {path} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
