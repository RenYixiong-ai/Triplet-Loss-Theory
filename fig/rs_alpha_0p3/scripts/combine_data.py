"""Combine the original (coarse) grid and the refined transition-window grid.

For the Delta window [0.1, 1.5]:
  - Delta in [0.1, 0.7) is taken from the original merged grid (step 0.1);
  - Delta in [0.7, 1.5] is taken from the refined recomputed grid (step 0.025,
    includes the M = q = 0 brentq fallback, zero failures).

The two pieces share the same dF grid, so they are concatenated along the
Delta axis and written to data/rs_alpha_0p3_scan_combined.npz.  All paths
resolve relative to this script.

Usage:
    python3 combine_data.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.dont_write_bytecode = True

FIELDS = ["M", "Q", "q", "A", "Acc", "Dm2", "Dp2", "residual",
          "converged", "nontrivial", "n_iter"]
CUT = 0.7   # Delta < CUT from the coarse grid, Delta >= CUT from the fine grid


def main():
    coarse = np.load(os.path.join(ROOT, "data", "rs_alpha_0p3_scan_merged.npz"))
    fine = np.load(os.path.join(ROOT, "data",
                                "rs_alpha_0p3_scan_delta07_15.npz"))

    dF = coarse["dF"]
    # coarse part: Delta < CUT
    c_keep = coarse["Delta"] < CUT
    # fine part: Delta >= CUT
    f_keep = fine["Delta"] >= CUT

    Delta = np.concatenate([coarse["Delta"][c_keep], fine["Delta"][f_keep]])
    order = np.argsort(Delta)
    Delta = Delta[order]

    out = {"dF": dF, "Delta": Delta}
    for f in FIELDS:
        c = coarse[f][c_keep, :]
        f_ = fine[f][f_keep, :]
        out[f] = np.concatenate([c, f_], axis=0)[order, :]

    path = os.path.join(ROOT, "data", "rs_alpha_0p3_scan_combined.npz")
    np.savez_compressed(path, **out)
    print(f"saved {path}")
    print(f"combined Delta grid: {Delta.min():.3f} - {Delta.max():.3f} "
          f"({Delta.size} points)")
    print(f"coarse part (Delta < {CUT}): {int(c_keep.sum())} points, "
          f"fine part (Delta >= {CUT}): {int(f_keep.sum())} points")
    print(f"NaN Acc remaining: {int(np.isnan(out['Acc']).sum())}")


if __name__ == "__main__":
    main()
