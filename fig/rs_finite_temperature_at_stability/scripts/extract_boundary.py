"""Extract the precision-checked AT boundary (lambda_AT = 0) from the fine grid.

For each alpha, walks the dF-direction (fixed Delta) and Delta-direction (fixed
dF) between adjacent *valid* grid points and records sign changes of lambda_AT,
with a linear-in-lambda_AT interpolation of the crossing coordinate.  Only
same-branch, valid, finite neighbours are used; failed or NaN points never
participate, so no boundary segment is drawn across a failure or an unresolved
region.

Writes data/at_boundary.csv (one row per crossing) and a summary printed to
stdout.  Read-only on the production NPZ.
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
    lam = np.asarray(prod["lamAT"], float)
    conv = np.asarray(prod["converged"], float).astype(bool)

    rows = []
    for ia, a in enumerate(alphas):
        # dF-direction crossings (fixed Delta)
        for jd in range(Delta.size):
            for jf in range(dF.size - 1):
                v1, v2 = lam[ia, jd, jf], lam[ia, jd, jf + 1]
                if not (conv[ia, jd, jf] and conv[ia, jd, jf + 1]):
                    continue
                if not (np.isfinite(v1) and np.isfinite(v2)):
                    continue
                if v1 * v2 < 0:
                    t = v1 / (v1 - v2)  # fraction from point 1 to point 2
                    rows.append(dict(alpha=float(a), direction="dF",
                                     Delta=float(Delta[jd]),
                                     dF=float(dF[jf] + t * (dF[jf + 1] - dF[jf])),
                                     lam1=float(v1), lam2=float(v2),
                                     dF1=float(dF[jf]), dF2=float(dF[jf + 1])))
        # Delta-direction crossings (fixed dF)
        for jf in range(dF.size):
            for jd in range(Delta.size - 1):
                v1, v2 = lam[ia, jd, jf], lam[ia, jd + 1, jf]
                if not (conv[ia, jd, jf] and conv[ia, jd + 1, jf]):
                    continue
                if not (np.isfinite(v1) and np.isfinite(v2)):
                    continue
                if v1 * v2 < 0:
                    t = v1 / (v1 - v2)
                    rows.append(dict(alpha=float(a), direction="Delta",
                                     Delta=float(Delta[jd] + t * (Delta[jd + 1] - Delta[jd])),
                                     dF=float(dF[jf]),
                                     lam1=float(v1), lam2=float(v2),
                                     D1=float(Delta[jd]), D2=float(Delta[jd + 1])))

    hdr = "alpha,direction,Delta,dF,lam1,lam2,dF1,dF2,D1,D2"
    out = [hdr]
    for r in rows:
        out.append(",".join([
            f"{r['alpha']:.8g}", r["direction"],
            f"{r.get('Delta', np.nan):.8g}", f"{r.get('dF', np.nan):.8g}",
            f"{r['lam1']:.9g}", f"{r['lam2']:.9g}",
            f"{r.get('dF1', np.nan):.8g}", f"{r.get('dF2', np.nan):.8g}",
            f"{r.get('D1', np.nan):.8g}", f"{r.get('D2', np.nan):.8g}"]))
    with open(os.path.join(DATA, "at_boundary.csv"), "w") as fh:
        fh.write(chr(10).join(out) + chr(10))

    print(f"wrote data/at_boundary.csv with {len(rows)} crossings")
    for ia, a in enumerate(alphas):
        ra = [r for r in rows if abs(r["alpha"] - a) < 1e-9]
        ds = sorted({r["direction"] for r in ra})
        dFmin = min((r.get("dF", np.inf) for r in ra), default=np.nan)
        dFmax = max((r.get("dF", -np.inf) for r in ra), default=np.nan)
        Dmin = min((r.get("Delta", np.inf) for r in ra), default=np.nan)
        Dmax = max((r.get("Delta", -np.inf) for r in ra), default=np.nan)
        print(f"  alpha={a:g}: {len(ra)} crossings, directions={ds}, "
              f"dF {dFmin:.3g}..{dFmax:.3g}, Delta {Dmin:.3g}..{Dmax:.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
