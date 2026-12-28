#!/usr/bin/env python3
"""E6 evidence checker: prints every number quoted in the R1-M4 response.

Reads data/processed/E6_multiclass_geometry/<tag>/summary.csv and prints:
  * completeness check (subsets x margins x repeats);
  * observed vs predicted dF*, FGSM windows, hinge crossings;
  * D_-^2/b_K and merge diagnostics;
  * K=10 reused baseline numbers.
All printed values are traceable to summary.csv (listed at the top).
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
PR_ROOT = os.path.abspath(os.path.join(PKG, "..", ".."))
DATA_ROOT = os.path.join(PR_ROOT, "data", "processed", "E6_multiclass_geometry")

with open(os.path.join(PKG, "config", "config.json")) as _fh:
    CFG = json.load(_fh)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "2026-11-18_main"
    run_dir = os.path.join(DATA_ROOT, tag)
    df = pd.read_csv(os.path.join(run_dir, "summary.csv"))
    print(f"[source] {os.path.join(run_dir, 'summary.csv')}")
    print(f"[rows] {len(df)}  subsets={sorted(df['subset_id'].unique())}")
    print("\n== completeness (expected margins, repeats, evidence) ==")
    for sid, g in df.groupby("subset_id"):
        exp = len(CFG["margin_base"]) + len(CFG["margin_refine"].get(f"K{int(g['K'].iloc[0])}", []))
        exp = len([m for m in sorted(set(CFG["margin_base"] + CFG["margin_refine"].get(f"K{int(g['K'].iloc[0])}", [])))])
        print(f"  {sid:6s} K={int(g['K'].iloc[0]):2d} margins={len(g)}/{exp} repeats={int(g['n_repeats'].iloc[0])}")

    print("\n== predictions vs observations ==")
    pred = pd.read_csv(os.path.join(run_dir, "predictions.csv"))
    print(pred.round(4).to_string(index=False))

    print("\n== per-subset summary ==")
    for sid, g in df.groupby("subset_id"):
        K = int(g["K"].iloc[0])
        print(f"\n-- {sid} (K={K}, bK={g['bK'].iloc[0]:.4f})")
        stars = g["dF_star"].iloc[0]
        print(f"   dF*={stars:.2f} (sd {g['dF_star_sd'].iloc[0]:.2f}, "
              f"no_breakdown_frac={g['dF_star_no_breakdown_frac'].iloc[0]:.2f})")
        print(f"   FGSM argmax={g['fgsm_argmax'].iloc[0]:.2f} window=[{g['fgsm_window'].iloc[0]}]")
        print(f"   hinge cross={g['hinge_cross'].iloc[0]:.2f}")
        print(f"   Dm2/bK: mean={g['Dm2_over_bK_mean'].mean():.4f} min={g['Dm2_over_bK_mean'].min():.4f} "
              f"max={g['Dm2_over_bK_mean'].max():.4f}")
        print(f"   mu2: max={g['mu2_clean_mean'].max():.2e}")
        print(f"   mmin: min={g['mmin_clean_mean'].min():.3f}")
        print(f"   merge_frac: max={g['merge_frac'].max():.2f}")
        mstart = g[g["merge_frac"] > 0]
        print(f"   merge starts at dF={mstart['dF'].iloc[0] if len(mstart) else 'none'}")
        plate = g[g["dF"] <= 1.0]["Acc_clean_mean"].mean()
        print(f"   clean plateau={plate:.4f}")
        sel = lambda m: g[np.isclose(g["dF"], m)]
        for m in (0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 4.5):
            r = sel(m)
            if len(r):
                r = r.iloc[0]
                print(f"   dF={m:4.1f}: clean={r['Acc_clean_mean']:.3f}±{r['Acc_clean_sd']:.3f} "
                      f"gauss={r['Acc_gaussian_mean']:.3f} fgsm={r['Acc_fgsm_mean']:.3f} "
                      f"Dm2/bK={r['Dm2_over_bK_mean']:.3f} haf={r['hinge_active_clean_mean']:.2f}")

    print("\n== mechanism: per-repeat merge start vs breakdown margin ==")
    run_dir_files = sorted(glob.glob(os.path.join(run_dir, "MNIST_*_r*.npz")))
    import collections
    by_sub = collections.defaultdict(list)
    for f in run_dir_files:
        r = np.load(f, allow_pickle=True)
        marg = r["dF"]
        mmin = r["mmin_clean"]
        acc = r["Acc_clean"]
        plateau = np.mean([acc[int(np.argmin(np.abs(marg - m)))] for m in (0.0, 1.0)])
        thr = plateau - 0.05
        star = None
        for j in range(len(marg)):
            if marg[j] >= 1.5 and np.all(acc[j:] <= thr):
                star = float(marg[j]); break
        merge_start = float(marg[np.where(mmin < 0.25)[0][0]]) if np.any(mmin < 0.25) else None
        by_sub[str(r["subset_id"])].append((star, merge_start))
    for sid, vals in sorted(by_sub.items()):
        stars = [v[0] for v in vals if v[0] is not None]
        merges = [v[1] for v in vals if v[1] is not None]
        print(f"  {sid:6s} n={len(vals)} breakdown_margins={stars} merge_starts={merges}")

    print("\n== K=10 reused baseline (original summary, 10 seeds) ==")
    g10 = df[df["subset_id"] == "K10"]
    if len(g10):
        print(g10[["dF", "Acc_clean_mean", "Acc_clean_sd", "Acc_fgsm_mean",
                   "Dminus2_clean_mean", "Dm2_over_bK_mean"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
