"""Merge the high-precision region re-solve back into the combined grid.

Replaces the (dF > 1, Delta > 0.8) block of data/rs_alpha_0p3_scan_combined.npz
with the values from data/rs_alpha_0p3_scan_hiprec.npz and writes
data/rs_alpha_0p3_scan_final.npz (full combined grid, 39 Delta x 46 dF).

Usage:
    python3 merge_hiprec.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    comb = np.load(os.path.join(ROOT, "data", "rs_alpha_0p3_scan_combined.npz"))
    hp = np.load(os.path.join(ROOT, "data", "rs_alpha_0p3_scan_hiprec.npz"))

    Delta = comb["Delta"]
    dF = comb["dF"]

    i_sel = Delta > 0.8
    j_sel = dF > 1.0
    Delta_sub = Delta[i_sel]
    dF_sub = dF[j_sel]

    assert np.allclose(Delta_sub, hp["Delta"]), "Delta sub-grid mismatch"
    assert np.allclose(dF_sub, hp["dF"]), "dF sub-grid mismatch"

    out = {k: comb[k].copy() for k in comb.files}

    for f in ["M", "Q", "q", "A", "Acc", "Dm2", "Dp2"]:
        out[f][np.ix_(i_sel, j_sel)] = hp[f]

    # metadata: recompute from the merged M/Q/flags
    flag = hp["flag"]
    out["converged"][np.ix_(i_sel, j_sel)] = (flag >= 0).astype(float)
    out["residual"][np.ix_(i_sel, j_sel)] = hp["xres"]
    out["nontrivial"][np.ix_(i_sel, j_sel)] = (
        np.abs(hp["M"]) > 1e-2).astype(float)
    out["n_iter"][np.ix_(i_sel, j_sel)] = 0.0

    # NaN for failed points in the solved observables
    for f in ["M", "Q", "q", "A", "Acc", "Dm2", "Dp2"]:
        out[f][np.ix_(i_sel, j_sel)][flag < 0] = np.nan

    dest = os.path.join(ROOT, "data", "rs_alpha_0p3_scan_final.npz")
    np.savez_compressed(dest, **out)
    print(f"saved {dest}")

    # report
    n_nan = int(np.isnan(out["Acc"]).sum())
    n_tot = out["Acc"].size
    region_nan = int(np.isnan(out["Acc"][np.ix_(i_sel, j_sel)]).sum())
    region_tot = int((i_sel.sum()) * (j_sel.sum()))
    print(f"total NaN Acc: {n_nan}/{n_tot}")
    print(f"region NaN Acc: {region_nan}/{region_tot}")
    Qr = out["Q"][np.ix_(i_sel, j_sel)]
    print(f"region Q range: {np.nanmin(Qr):.4f} - {np.nanmax(Qr):.4f}")
    print(f"region Q>2 count: {int((Qr > 2.0).sum())}")


if __name__ == "__main__":
    main()
