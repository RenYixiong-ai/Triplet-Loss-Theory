"""Retry the failed points of data/beta20_phase_grid.csv with more
initializations (including zero-T warm starts), appending to the CSV.

Usage: python retry_beta20_failures.py
"""

import csv
from pathlib import Path

import numpy as np

import finite_beta_solver as fb
from zero_T_core import ZeroTSolver

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
GRID = DATA / "beta20_phase_grid.csv"
ZT = DATA / "zero_T_phase_grid.csv"

FIELDS = ["alpha", "dF", "Delta", "beta", "tau", "status", "residual", "nIter",
          "M", "qd", "q", "chi", "A", "kappa", "R1", "gamma1",
          "accuracy", "Dplus2", "Dminus2", "Dplus", "Dminus",
          "sigmaAttack", "gaussianAccuracy", "epsilonAttack", "fgsmAccuracy",
          "lambdaAT", "KAT"]


def solve_point(dF, delta, alpha, lam, m, beta, tau, init):
    s = fb.FiniteBetaSolver(m=m, delta=delta, alpha=alpha, dF=dF, lam=lam,
                            beta=beta, tau=tau, n_v=7, n_u=6)
    best = None
    starts = [np.asarray(init, dtype=float)] if init is not None else []
    starts += [np.array([1.5, 2.5, 1.0]), np.array([2.0, 4.5, 0.6]),
               np.array([0.5, 0.7, 0.4])]
    for x0 in starts:
        if not np.all(np.isfinite(x0)):
            continue
        x, conv, it, res, st = s.solve(x0=x0, max_iter=300, tol=2e-4)
        if best is None or (np.all(np.isfinite(x)) and res < best[3]):
            best = (x, conv, it, res, st)
        if conv and x[0] >= 0.005:
            break
    return best


def main():
    rows = list(csv.DictReader(open(GRID)))
    zt_rows = {}
    if ZT.exists():
        for r in csv.DictReader(open(ZT)):
            key = (float(r["alpha"]), float(r["Delta"]), float(r["dF"]))
            if r.get("M") not in ("", None):
                zt_rows[key] = (float(r["M"]), float(r["q"]), float(r["chi"]))
    n_fixed = 0
    with open(GRID, "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        wcsv.writeheader()
        for r in rows:
            if r["status"] == "converged":
                wcsv.writerow(r)
                continue
            dF = float(r["dF"])
            delta = float(r["Delta"])
            alpha = float(r["alpha"])
            zt = zt_rows.get((alpha, delta, dF))
            init = None
            if zt is not None and np.all(np.isfinite(zt)):
                init = np.array([zt[0], zt[1] + zt[2] / 20.0, zt[1]])
            best = solve_point(dF, delta, alpha, 0.8, 1.0, 20.0, 0.25, init)
            x, conv, it, res, st = best
            M, qd, q = x
            row = dict(r)
            if conv and np.all(np.isfinite(x)) and x[0] >= 0.005:
                chi = 20.0 * (qd - q)
                ob = fb.finite_beta_observables(M, qd, q, 1.0, delta, dF,
                                                alpha, 0.8, 20.0)
                row.update(dict(status="converged", residual=res, nIter=it,
                                M=M, qd=qd, q=q, chi=chi,
                                A=st.get("A", np.nan), kappa=ob["kappa"],
                                R1=ob["R1"], gamma1=ob["gamma1"],
                                accuracy=ob["accuracy"],
                                Dplus2=ob["Dplus2"], Dminus2=ob["Dminus2"],
                                Dplus=ob["Dplus"], Dminus=ob["Dminus"],
                                gaussianAccuracy=fb.norm_cdf(
                                    ob["kappa"] / np.sqrt(delta ** 2 + 0.25)),
                                fgsmAccuracy=fb.norm_cdf(
                                    (ob["kappa"] - 0.5 * ob["gamma1"]) / delta),
                                lambdaAT=st.get("lamAT", np.nan),
                                KAT=st.get("KAT", np.nan)))
                n_fixed += 1
            wcsv.writerow(row)
            print(f"Delta={delta} dF={dF}: {'FIXED' if row['status']=='converged' else 'still failed'}",
                  flush=True)
    print("fixed:", n_fixed)


if __name__ == "__main__":
    main()
