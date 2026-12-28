"""Merge the resolved failed points back into the scan grid.

Reads data/rs_alpha_0p3_scan.npz and data/rs_alpha_0p3_resolved.npz, fills
the 388 previously-failed grid cells with the recovered M = q = 0 saddle,
recomputes Acc / D_-^2 / D_+^2 there, and writes the complete grid to
data/rs_alpha_0p3_scan_merged.npz.  All paths resolve relative to this script.

Usage:
    python3 merge_resolved.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True

from rs_solver import observables  # noqa: E402


def main():
    scan = np.load(os.path.join(ROOT, "data", "rs_alpha_0p3_scan.npz"))
    res = np.load(os.path.join(ROOT, "data", "rs_alpha_0p3_resolved.npz"))

    dF = scan["dF"]
    Delta = scan["Delta"]
    conv = scan["converged"].astype(bool)

    M = scan["M"].copy()
    Q = scan["Q"].copy()
    q = scan["q"].copy()
    A = scan["A"].copy()
    Acc = scan["Acc"].copy()
    Dm2 = scan["Dm2"].copy()
    Dp2 = scan["Dp2"].copy()
    residual = scan["residual"].copy()
    converged = conv.copy()
    n_iter = scan["n_iter"].copy()

    failed_idx = np.argwhere(~conv)  # same order as resolve_failed.py
    n_filled = 0
    for k, (i, j) in enumerate(failed_idx):
        if k >= len(res["M"]):
            continue
        if not np.isfinite(res["residual"][k]):
            continue
        M[i, j] = res["M"][k]
        Q[i, j] = res["Q"][k]
        q[i, j] = res["q"][k]
        A[i, j] = res["A"][k]
        residual[i, j] = res["residual"][k]
        converged[i, j] = True
        obs = observables(1.0, float(Delta[i]), float(M[i, j]),
                          float(Q[i, j]))
        Acc[i, j] = obs["Acc"]
        Dm2[i, j] = obs["Dm2"]
        Dp2[i, j] = obs["Dp2"]
        n_filled += 1

    nontrivial = (np.abs(M) > 1e-2) & converged & (Q >= q - 1e-12)

    out = os.path.join(ROOT, "data", "rs_alpha_0p3_scan_merged.npz")
    np.savez_compressed(out, dF=dF, Delta=Delta, M=M, Q=Q, q=q, A=A,
                        Acc=Acc, Dm2=Dm2, Dp2=Dp2, residual=residual,
                        converged=converged, nontrivial=nontrivial,
                        n_iter=n_iter)
    print(f"saved {out}")
    print(f"filled {n_filled} resolved points; "
          f"converged {int(converged.sum())}/{converged.size}; "
          f"NaN remaining {int(np.isnan(Acc).sum())}; "
          f"nontrivial {int(nontrivial.sum())}")
    print(f"Acc range {np.nanmin(Acc):.4f}-{np.nanmax(Acc):.4f}; "
          f"Dm2 range {np.nanmin(Dm2):.4f}-{np.nanmax(Dm2):.4f}; "
          f"Dp2 range {np.nanmin(Dp2):.4f}-{np.nanmax(Dp2):.4f}")


if __name__ == "__main__":
    main()
