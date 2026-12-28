#!/usr/bin/env python3
"""Aggregate the 10 repeats per (dataset, dF, condition, observable) into
mean / sd / sem / n and write data/summary/summary.{csv,npz}.

Reads data/runs/<dataset>_r<repeat>.npz (pilot files are ignored).  Each run
file holds one repeat with all 10 margins.  sd is the sample standard deviation
(ddof=1); sem = sd / sqrt(n) is saved but NOT used for the main error bars
(PLAN.md Sec. 8).  Also saves the per-model distance gap G = D_-^2 - D_+^2 and
the per-noise Gaussian variation for the report.
"""
from __future__ import annotations

import csv
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "data", "runs")
OUT_DIR = os.path.join(ROOT, "data", "summary")

CONDITIONS = ["clean", "gaussian", "fgsm"]
OBS = ["Acc", "Dminus2", "Dplus2"]
DIAG = ["gauss_linf", "gauss_l2", "gauss_clip_frac",
        "fgsm_linf", "fgsm_l2", "fgsm_clip_frac", "fgsm_zero_grad_frac",
        "train_loss_final"]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(RUNS, "*_r*.npz")))
    files = [f for f in files if "PILOT" not in os.path.basename(f)]

    # gather per (dataset, dF, field) the repeat values
    groups = {}
    datasets = set()
    for fp in files:
        d = np.load(fp, allow_pickle=False)
        ds = str(d["dataset"])
        datasets.add(ds)
        r = int(d["repeat"])
        dF = [float(x) for x in d["dF"]]
        for j, m in enumerate(dF):
            key = (ds, m)
            g = groups.setdefault(key, {"repeat": []})
            g["repeat"].append(r)
            for cond in CONDITIONS:
                for obs in OBS:
                    g.setdefault(f"{obs}_{cond}", []).append(float(d[f"{obs}_{cond}"][j]))
            for dd in DIAG:
                if dd in d:
                    g.setdefault(dd, []).append(float(d[dd][j]))
            # per-noise Gaussian variation (K values per model)
            for obs in OBS:
                g.setdefault(f"per_{obs}", []).append(d[f"per_{obs}"][j].astype(float))

    datasets = sorted(datasets)
    dFs = sorted({k[1] for k in groups.keys()})

    # long-format CSV
    rows = []
    for key in sorted(groups.keys()):
        ds, m = key
        g = groups[key]
        n = len(g["repeat"])
        row = {"dataset": ds, "dF": m, "n": n}
        for cond in CONDITIONS:
            for obs in OBS:
                vals = np.array(g[f"{obs}_{cond}"], dtype=float)
                row[f"{obs}_{cond}_mean"] = float(vals.mean())
                row[f"{obs}_{cond}_sd"] = float(vals.std(ddof=1)) if n > 1 else 0.0
                row[f"{obs}_{cond}_sem"] = float(vals.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        for dd in DIAG:
            if dd in g and g[dd]:
                vals = np.array(g[dd], dtype=float)
                row[f"{dd}_mean"] = float(vals.mean())
                row[f"{dd}_sd"] = float(vals.std(ddof=1)) if n > 1 else 0.0
        # distance gap (per model, then aggregated)
        for cond in CONDITIONS:
            gap = np.array(g[f"Dminus2_{cond}"], dtype=float) - np.array(g[f"Dplus2_{cond}"], dtype=float)
            row[f"Gap_{cond}_mean"] = float(gap.mean())
            row[f"Gap_{cond}_sd"] = float(gap.std(ddof=1)) if n > 1 else 0.0
        # internal Gaussian noise variation (mean over models of std over K)
        for obs in OBS:
            per = np.stack(g[f"per_{obs}"])  # (n, K)
            row[f"per_{obs}_within_model_sd_mean"] = float(per.std(ddof=1, axis=1).mean())
        rows.append(row)

    cols = ["dataset", "dF", "n"]
    for cond in CONDITIONS:
        for obs in OBS:
            cols += [f"{obs}_{cond}_mean", f"{obs}_{cond}_sd", f"{obs}_{cond}_sem"]
    for cond in CONDITIONS:
        cols += [f"Gap_{cond}_mean", f"Gap_{cond}_sd"]
    for dd in DIAG:
        cols += [f"{dd}_mean", f"{dd}_sd"]
    for obs in OBS:
        cols += [f"per_{obs}_within_model_sd_mean"]

    csv_path = os.path.join(OUT_DIR, "summary.csv")
    with open(csv_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow(r)

    # structured npz for the figure script
    shape = (len(datasets), len(CONDITIONS), len(OBS), len(dFs))
    mean = np.full(shape, np.nan)
    sd = np.full(shape, np.nan)
    n_arr = np.full((len(datasets), len(dFs)), 0)
    didx = {ds: i for i, ds in enumerate(datasets)}
    fidx = {f: i for i, f in enumerate(dFs)}
    for r in rows:
        i = didx[r["dataset"]]
        l = fidx[r["dF"]]
        n_arr[i, l] = r["n"]
        for ci, cond in enumerate(CONDITIONS):
            for oi, obs in enumerate(OBS):
                mean[i, ci, oi, l] = r[f"{obs}_{cond}_mean"]
                sd[i, ci, oi, l] = r[f"{obs}_{cond}_sd"]

    npz_path = os.path.join(OUT_DIR, "summary.npz")
    np.savez_compressed(npz_path, datasets=np.array(datasets), dF=np.array(dFs),
                        conditions=np.array(CONDITIONS), obs=np.array(OBS),
                        mean=mean, sd=sd, n=n_arr)

    # coverage report
    n_ok = sum(1 for r in rows if r["n"] == 10)
    print(f"[summarize] {len(rows)} points -> {csv_path}", flush=True)
    print(f"[summarize] wrote {npz_path}", flush=True)
    print(f"[summarize] points with n==10: {n_ok}/{len(rows)}", flush=True)
    for r in rows:
        if r["n"] != 10:
            print(f"[summarize] WARNING n={r['n']} at {r['dataset']} dF={r['dF']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
