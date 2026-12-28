#!/usr/bin/env python3
"""Aggregate the 10 repeats per (alpha, Delta, N, dF) into mean / sd / sem / n.

Reads data/runs/*.npz (each has 10 margins for one repeat) and writes
data/summary/summary.{csv,npz}.  Also merges the beta=20 theory lines and
records per-point experiment-minus-theory differences.

sd is the sample standard deviation (ddof=1) as required by PLAN.md Sec. 7;
sem = sd / sqrt(n) is saved as a field but is NOT used for the main error bars.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "data", "runs")
THEORY = os.path.join(ROOT, "data", "theory", "theory_lines.csv")
OUT_DIR = os.path.join(ROOT, "data", "summary")


def load_theory():
    th = {}
    with open(THEORY) as fh:
        for r in csv.DictReader(fh):
            key = (round(float(r["alpha"]), 9), round(float(r["Delta"]), 9),
                   round(float(r["dF"]), 9))
            th[key] = {k: float(r[k]) for k in ("M", "Q", "q", "Acc", "Dm2", "Dp2")}
    return th


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(RUNS, "*.npz")))
    theory = load_theory()

    # gather per (alpha, Delta, N, dF) the 10 repeat values
    groups = {}
    for fp in files:
        d = np.load(fp, allow_pickle=False)
        alpha = float(d["alpha"]); Delta = float(d["Delta"]); N = int(d["N"])
        for k in range(len(d["dF"])):
            dF = float(d["dF"][k])
            key = (alpha, Delta, N, dF)
            g = groups.setdefault(key, {"Acc": [], "Dplus2": [], "Dminus2": [],
                                          "M_emp": [], "Q_emp": [], "converged": [],
                                          "grad_norm_Lsum_rel": []})
            g["Acc"].append(float(d["Acc"][k]))
            g["Dplus2"].append(float(d["Dplus2"][k]))
            g["Dminus2"].append(float(d["Dminus2"][k]))
            g["M_emp"].append(float(d["M_emp"][k]))
            g["Q_emp"].append(float(d["Q_emp"][k]))
            g["converged"].append(bool(d["converged"][k]))
            g["grad_norm_Lsum_rel"].append(float(d["grad_norm_Lsum_rel"][k]))

    rows = []
    for key in sorted(groups.keys()):
        alpha, Delta, N, dF = key
        g = groups[key]
        n = len(g["Acc"])
        # count only converged runs for the main statistics
        conv_idx = [i for i in range(n) if g["converged"][i]]
        n_conv = len(conv_idx)
        row = {"alpha": alpha, "Delta": Delta, "N": N, "dF": dF,
               "n_total": n, "n_conv": n_conv}
        for obs in ("Acc", "Dplus2", "Dminus2", "M_emp", "Q_emp"):
            vals = np.array([g[obs][i] for i in conv_idx], dtype=float)
            if n_conv == 0:
                row[f"{obs}_mean"] = np.nan; row[f"{obs}_sd"] = np.nan
                row[f"{obs}_sem"] = np.nan
            else:
                row[f"{obs}_mean"] = float(vals.mean())
                row[f"{obs}_sd"] = float(vals.std(ddof=1)) if n_conv > 1 else 0.0
                row[f"{obs}_sem"] = float(vals.std(ddof=1) / math_sqrt(n_conv)) if n_conv > 1 else 0.0
        # theory comparison at this point
        tkey = (round(alpha, 9), round(Delta, 9), round(dF, 9))
        if tkey in theory:
            t = theory[tkey]
            row["theory_Acc"] = t["Acc"]
            row["theory_Dm2"] = t["Dm2"]
            row["theory_Dp2"] = t["Dp2"]
            for obs, tob in (("Acc", "Acc"), ("Dminus2", "Dm2"), ("Dplus2", "Dp2")):
                if row.get(f"{obs}_mean") is not None and not np.isnan(row[f"{obs}_mean"]):
                    row[f"{obs}_minus_theory"] = row[f"{obs}_mean"] - t[tob]
                else:
                    row[f"{obs}_minus_theory"] = np.nan
        else:
            row["theory_Acc"] = np.nan; row["theory_Dm2"] = np.nan
            row["theory_Dp2"] = np.nan
        rows.append(row)

    cols = ["alpha", "Delta", "N", "dF", "n_total", "n_conv",
            "Acc_mean", "Acc_sd", "Acc_sem",
            "Dminus2_mean", "Dminus2_sd", "Dminus2_sem",
            "Dplus2_mean", "Dplus2_sd", "Dplus2_sem",
            "M_emp_mean", "M_emp_sd", "Q_emp_mean", "Q_emp_sd",
            "theory_Acc", "theory_Dm2", "theory_Dp2",
            "Acc_minus_theory", "Dminus2_minus_theory", "Dplus2_minus_theory"]
    csv_path = os.path.join(OUT_DIR, "summary.csv")
    with open(csv_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow(r)

    # npz for the figure script
    alphas = sorted({r["alpha"] for r in rows})
    deltas = sorted({r["Delta"] for r in rows})
    Ns = sorted({r["N"] for r in rows})
    dFs = sorted({r["dF"] for r in rows})
    shape = (len(alphas), len(deltas), len(Ns), len(dFs))
    arrs = {c: np.full(shape, np.nan) for c in
            ("Acc_mean", "Acc_sd", "Dminus2_mean", "Dminus2_sd",
             "Dplus2_mean", "Dplus2_sd", "n_conv")}
    idx = {a: i for i, a in enumerate(alphas)}
    jdx = {d: i for i, d in enumerate(deltas)}
    kdx = {N: i for i, N in enumerate(Ns)}
    ldx = {f: i for i, f in enumerate(dFs)}
    for r in rows:
        i, j, k, l = idx[r["alpha"]], jdx[r["Delta"]], kdx[r["N"]], ldx[r["dF"]]
        for c in arrs:
            arrs[c][i, j, k, l] = r[c]
    npz_path = os.path.join(OUT_DIR, "summary.npz")
    np.savez_compressed(npz_path, alphas=np.array(alphas), deltas=np.array(deltas),
                        Ns=np.array(Ns), dF=np.array(dFs), **arrs)
    print(f"[summarize] {len(rows)} summary points -> {csv_path}", flush=True)
    print(f"[summarize] wrote {npz_path}", flush=True)
    # coverage
    nconv_ok = sum(1 for r in rows if r["n_conv"] == 10)
    print(f"[summarize] points with n_conv==10: {nconv_ok}/{len(rows)}", flush=True)
    return 0


def math_sqrt(x):
    import math
    return math.sqrt(x)


if __name__ == "__main__":
    sys.exit(main())
