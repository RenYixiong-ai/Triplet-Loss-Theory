"""make_phase_files.py -- derive the (dF, alpha) and (dF, lambda) phase-diagram
data files required by PLAN.md task 2 from the full scans.

data/dF_alpha_phase.csv   <- data/alpha_scan.csv   at Delta = 0.5
data/dF_lambda_phase.csv  <- data/lambda_scan.csv  at Delta = 0.5

The full scans contain the phase planes as subsets; this script materialises the
subsets (with their own meta files) so that the figures and the AT-overlay
reproduce from a single file each.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")

JOBS = [("alpha_scan.csv", "dF_alpha_phase.csv", "alpha"),
        ("lambda_scan.csv", "dF_lambda_phase.csv", "lam")]


def main():
    for src, dst, xcol in JOBS:
        sp = os.path.join(DATA, src)
        if not os.path.exists(sp):
            print("missing", sp)
            continue
        df = pd.read_csv(sp)
        sub = df[df["delta"] == 0.5].sort_values([xcol, "dF"]).reset_index(drop=True)
        out = os.path.join(DATA, dst)
        sub.to_csv(out, index=False)
        nconv = int((sub["status"] == "converged").sum())
        with open(out + ".meta.md", "w") as fh:
            fh.write(f"# {dst}\n\n")
            fh.write(f"- generated: {datetime.now().isoformat(timespec='seconds')}\n")
            fh.write(f"- derivation: subset of data/{src} at Delta = 0.5 "
                     "(code/make_phase_files.py); no new solver calls\n")
            fh.write(f"- solver: code/rs_core.py, matched Gauss-Hermite, "
                     f"n_v = {int(sub['n_v'].iloc[0])}, n_u = {int(sub['n_u'].iloc[0])}, "
                     "fixed-point relative residual < 1e-10\n")
            fh.write(f"- points: {len(sub)}, converged: {nconv}; "
                     f"{xcol} values: {sub[xcol].nunique()}, dF values: {sub['dF'].nunique()}\n")
            fh.write("- columns: alpha, dF, delta, tau, beta, lam, m, status, residual, "
                     "iterations, M, q, Q, Mh, qh, Qh, A, KAT, lamAT, kappa, accuracy, "
                     "Dminus, Dplus, Dminus2, Dplus2, n_v, n_u, seconds, tag, branch\n")
            fh.write("- the AT boundary lambda_AT = 0 is the lamAT column; the overlay in "
                     "figures/dF_" + xcol.replace("alpha", "alpha").replace("lam", "lambda")
                     + "_phase.pdf uses it directly\n")
        print(f"wrote {out} ({len(sub)} rows, {nconv} converged)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
