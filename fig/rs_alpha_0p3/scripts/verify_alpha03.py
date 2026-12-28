"""Verification of the alpha=0.3 RS figure data (read-only on production data).

Checks (writes only logs/verify_alpha03.log):
  1. cross-check against theory_reinforcement/data/at_alpha_scan.csv (the
     independent robust-solver reference) at shared grid points;
  2. quadrature-order convergence: re-solve representative points at
     (n_v, n_u) = (9,4), (10,5), (12,6) and report the observable shift;
  3. consistency of the production grid: fixed-point residual <= 1e-10,
     Q >= q, M >= 0, lambda_AT > 0 (RS locally stable);
  4. existence and location of the Acc = 0.9 iso-accuracy contour.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True

from rs_core import Params, RSCore  # noqa: E402

DATA = os.path.join(ROOT, "data")
LOGS = os.path.join(ROOT, "logs")
REF_CSV = os.path.join(ROOT, "..", "..", "theory_reinforcement", "data", "at_alpha_scan.csv")

NL = chr(10)
lines = []


def log(*args):
    line = " ".join(map(str, args))
    print(line, flush=True)
    lines.append(line)


def solve(dF, delta, nv, nu):
    p = Params(m=1.0, beta=20.0, lam=0.8, tau=0.25, alpha=0.3,
               dF=dF, delta=delta, n_v=nv, n_u=nu)
    core = RSCore(p)
    return core.solve(tol=1e-11, max_iter=500, multistart=False)


def main():
    prod = np.load(os.path.join(DATA, "rs_alpha_0p3_scan_final.npz"))
    dF = np.asarray(prod["dF"], float)
    Delta = np.asarray(prod["Delta"], float)

    log("== 3. production-grid consistency ==")
    Acc = np.asarray(prod["Acc"], float)
    M = np.asarray(prod["M"], float)
    Q = np.asarray(prod["Q"], float)
    q = np.asarray(prod["q"], float)
    res = np.asarray(prod["residual"], float)
    lamAT = np.asarray(prod["lamAT"], float)
    conv = np.asarray(prod["converged"], float).astype(bool)
    log("shape", Acc.shape, "converged", int(conv.sum()), "/", conv.size)
    log("NaN Acc", int(np.isnan(Acc).sum()))
    log("residual max (converged)", float(np.nanmax(res[conv])))
    log("Q<q violations", int(np.sum(Q < q - 1e-12)))
    log("M<0 violations", int(np.sum(M[conv] < 0)))
    log("lamAT min", float(np.nanmin(lamAT[conv])), "n(lamAT<0)",
        int(np.sum(lamAT[conv] < 0)))
    log("Acc range", float(np.nanmin(Acc)), float(np.nanmax(Acc)))

    log("== 4. Acc = 0.9 contour ==")
    has_above = np.nanmax(Acc) >= 0.9
    has_below = np.nanmin(Acc) <= 0.9
    log("Acc >= 0.9 present:", bool(has_above), " Acc <= 0.9 present:", bool(has_below))
    if has_above and has_below:
        above = Acc >= 0.9
        ii, jj = np.where(above)
        log("Acc=0.9 region: dF in [%.2f, %.2f], Delta in [%.2f, %.2f]"
            % (float(dF[jj].min()), float(dF[jj].max()),
               float(Delta[ii].min()), float(Delta[ii].max())))

    log("== 1. cross-check vs theory_reinforcement ==")
    try:
        import pandas as pd
        ref = pd.read_csv(REF_CSV)
        ref = ref[ref.alpha == 0.3].copy()
        log("reference rows", len(ref))
        for dF0, d0 in [(0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (2.0, 1.0),
                        (3.0, 1.5), (4.0, 1.0)]:
            r = ref.iloc[np.argmin((ref.dF - dF0) ** 2 + (ref.delta - d0) ** 2)]
            if r.status != "converged":
                log("  skip", dF0, d0, "ref not converged")
                continue
            i = int(np.argmin(np.abs(Delta - d0)))
            j = int(np.argmin(np.abs(dF - dF0)))
            log("  dF=%.1f Delta=%.1f  prod(Acc=%.6f M=%.6f) ref(Acc=%.6f M=%.6f) dAcc=%.2e dM=%.2e"
                % (dF0, d0, Acc[i, j], M[i, j], r.accuracy, r.M,
                   abs(Acc[i, j] - r.accuracy), abs(M[i, j] - r.M)))
    except Exception as e:  # noqa: BLE001
        log("  cross-check unavailable:", e)

    log("== 2. quadrature-order convergence ==")
    for dF0, d0 in [(1.0, 0.5), (1.0, 1.0), (3.0, 1.5)]:
        log("-- dF=%.1f Delta=%.1f" % (dF0, d0))
        prev = None
        for nv, nu in [(9, 4), (10, 5), (12, 6)]:
            out = solve(dF0, d0, nv, nu)
            log("   (nv,nu)=(%d,%d) status=%s res=%.2e M=%.7f Acc=%.7f Dm2=%.7f Dp2=%.7f lamAT=%.3f"
                % (nv, nu, out["status"], out.get("residual", np.nan),
                   out.get("M", np.nan), out.get("accuracy", np.nan),
                   out.get("Dminus2", np.nan), out.get("Dplus2", np.nan),
                   out.get("lamAT", np.nan)))
            prev = out

    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "verify_alpha03.log"), "w") as fh:
        fh.write(NL.join(lines) + NL)
    log("wrote logs/verify_alpha03.log")


if __name__ == "__main__":
    main()
