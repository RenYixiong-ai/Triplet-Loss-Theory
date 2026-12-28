"""Detect branch discontinuities in the continuation branch along dF.

For each (alpha, Delta) row the production scan continues along dF (ascending);
when coexisting RS branches are present the continuation can switch branch,
which shows up as a large jump in A (or M) between adjacent dF points even
though both points converged.  This script reports those jumps so the
multi-branch region can be documented honestly (read-only on the NPZ).

Writes data/branch_jumps.csv and prints a summary.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")


def main():
    npz_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        DATA, "rs_finite_temperature_at_stability_scan.npz")
    if not os.path.isabs(npz_path):
        npz_path = os.path.join(ROOT, npz_path)
    prod = np.load(npz_path, allow_pickle=True)
    alphas = np.asarray(prod["alphas"], float)
    dF = np.asarray(prod["dF"], float)
    Delta = np.asarray(prod["Delta"], float)
    A = np.asarray(prod["A"], float)
    M = np.asarray(prod["M"], float)
    conv = np.asarray(prod["converged"], float).astype(bool)

    rows = []
    for ia, a in enumerate(alphas):
        for jd in range(Delta.size):
            for jf in range(dF.size - 1):
                if not (conv[ia, jd, jf] and conv[ia, jd, jf + 1]):
                    continue
                dA = abs(A[ia, jd, jf + 1] - A[ia, jd, jf])
                rel = dA / max(abs(A[ia, jd, jf]), abs(A[ia, jd, jf + 1]), 1e-12)
                # a relative A jump > 25% between adjacent dF points flags a switch
                if rel > 0.25:
                    rows.append(dict(alpha=float(a), Delta=float(Delta[jd]),
                                     dF_lo=float(dF[jf]), dF_hi=float(dF[jf + 1]),
                                     A_lo=float(A[ia, jd, jf]),
                                     A_hi=float(A[ia, jd, jf + 1]),
                                     M_lo=float(M[ia, jd, jf]),
                                     M_hi=float(M[ia, jd, jf + 1]),
                                     rel_jump=float(rel)))

    hdr = "alpha,Delta,dF_lo,dF_hi,A_lo,A_hi,M_lo,M_hi,rel_jump"
    out = [hdr]
    for r in rows:
        out.append(",".join([f"{r['alpha']:.8g}", f"{r['Delta']:.8g}",
                             f"{r['dF_lo']:.8g}", f"{r['dF_hi']:.8g}",
                             f"{r['A_lo']:.6g}", f"{r['A_hi']:.6g}",
                             f"{r['M_lo']:.6g}", f"{r['M_hi']:.6g}",
                             f"{r['rel_jump']:.4g}"]))
    with open(os.path.join(DATA, "branch_jumps.csv"), "w") as fh:
        fh.write(chr(10).join(out) + chr(10))

    print(f"wrote data/branch_jumps.csv with {len(rows)} flagged jumps")
    for ia, a in enumerate(alphas):
        ra = [r for r in rows if abs(r["alpha"] - a) < 1e-9]
        Ds = sorted({r["Delta"] for r in ra})
        print(f"  alpha={a:g}: {len(ra)} jumps across Delta "
              f"{Ds if Ds else '[]'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
