"""Regenerate the per-point CSV from the production NPZ (no re-scanning).

The NPZ holds the full grid (alpha x Delta x dF); this script emits the
manuscript-convention CSV (Q = self-overlap, q = inter-replica overlap) plus
lambda_AT / A^2, with 'nan' for the fields of non-converged points.  This is
also the documented way to recover the pointwise records from the compact NPZ.

Usage:
    python3 npz_to_csv.py [data/<tag>.npz] [data/<tag>.csv]
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")


def fnum(v):
    return "nan" if (isinstance(v, float) and not np.isfinite(v)) else f"{v:.9g}"


def fint(v):
    return "nan" if not np.isfinite(v) else f"{int(v)}"


def main():
    npz_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        DATA, "rs_finite_temperature_at_stability_scan.npz")
    csv_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        DATA, "rs_finite_temperature_at_stability_scan.csv")
    if not os.path.isabs(npz_path):
        npz_path = os.path.join(ROOT, npz_path)
    if not os.path.isabs(csv_path):
        csv_path = os.path.join(ROOT, csv_path)

    d = np.load(npz_path, allow_pickle=True)
    alphas = np.asarray(d["alphas"], float)
    Delta = np.asarray(d["Delta"], float)
    dF = np.asarray(d["dF"], float)
    nA, nD, ndF = len(alphas), len(Delta), len(dF)

    def g(name):
        return np.asarray(d[name])

    M, Q, q = g("M"), g("Q"), g("q")
    A, Mh, qh, Qh = g("A"), g("Mh"), g("qh"), g("Qh")
    res, conv = g("residual"), g("converged")
    ntriv, nit = g("nontrivial"), g("n_iter")
    lam, KAT = g("lamAT"), g("KAT")
    status = np.asarray(d["status"])
    branch = np.asarray(d["branch"])

    hdr = ("alpha,Delta,dF,M,Q,q,A,Mh,qh,Qh,residual,converged,nontrivial,"
           "n_iter,lamAT,KAT,lamAT_over_A2,status,branch")
    rows = [hdr]
    for ia, a in enumerate(alphas):
        for jd in range(nD):
            for jf in range(ndF):
                av = A[ia, jd, jf]
                lamv = lam[ia, jd, jf]
                lamA2 = (lamv / (av * av)) if (np.isfinite(av) and av != 0
                                               and np.isfinite(lamv)) else np.nan
                rows.append(",".join([
                    f"{a:.8g}", f"{Delta[jd]:.8g}", f"{dF[jf]:.8g}",
                    fnum(float(M[ia, jd, jf])), fnum(float(Q[ia, jd, jf])),
                    fnum(float(q[ia, jd, jf])), fnum(float(av)),
                    fnum(float(Mh[ia, jd, jf])), fnum(float(qh[ia, jd, jf])),
                    fnum(float(Qh[ia, jd, jf])),
                    f"{res[ia, jd, jf]:.3e}",
                    fint(float(conv[ia, jd, jf])),
                    fint(float(ntriv[ia, jd, jf])),
                    fint(float(nit[ia, jd, jf])),
                    fnum(float(lamv)), fnum(float(KAT[ia, jd, jf])),
                    fnum(lamA2),
                    str(status[ia, jd, jf]), str(branch[ia, jd, jf])]))
    with open(csv_path, "w") as fh:
        fh.write(chr(10).join(rows) + chr(10))
    print(f"wrote {csv_path} ({len(rows) - 1} rows)")


if __name__ == "__main__":
    sys.exit(main())
