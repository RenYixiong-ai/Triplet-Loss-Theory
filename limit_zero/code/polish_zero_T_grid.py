"""Polish pass over data/zero_T_phase_grid.csv: recompute the zero-T AT
with the tau-regularized envelope Hessian (finite, the correct limit of
the finite-beta sequence) and refresh observables at higher MC accuracy.

Output: data/zero_T_phase_grid_polished.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from zero_T_core import ZeroTSolver, observables, at_replicon0_reg

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"

FIELDS = ["alpha", "dF", "Delta", "status", "residual", "nIter",
          "M", "q", "chi", "e0", "kappa", "R1", "gamma1",
          "accuracy", "Dplus2", "Dminus2", "Dplus", "Dminus",
          "sigmaAttack", "gaussianAccuracy", "epsilonAttack", "fgsmAccuracy",
          "lambdaAT0", "KAT", "fracViolated", "fracInterior", "fracBoundary"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default=str(DATA / "zero_T_phase_grid.csv"))
    ap.add_argument("--out", default=str(DATA / "zero_T_phase_grid_polished.csv"))
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--n-samples", type=int, default=131072)
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.grid)))
    out = Path(args.out)
    with out.open("w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        wcsv.writeheader()
        for i, r in enumerate(rows):
            M = float(r.get("M") or np.nan)
            q = float(r.get("q") or np.nan)
            chi = float(r.get("chi") or np.nan)
            row = dict(r)
            if np.all(np.isfinite([M, q, chi])) and M >= 0.005:
                alpha = float(r["alpha"])
                delta = float(r["Delta"])
                dF = float(r["dF"])
                s = ZeroTSolver(m=1.0, delta=delta, alpha=alpha, dF=dF,
                                lam=0.8, seed=7, n_samples=args.n_samples)
                at = at_replicon0_reg(M, q, chi, 1.0, delta, alpha, dF,
                                      s.v, s.y, s.w, tau=args.tau)
                ob = observables(M, q, chi, 1.0, delta, dF, alpha, 0.8)
                row.update(dict(
                    kappa=ob["kappa"], R1=ob["R1"], gamma1=ob["gamma1"],
                    accuracy=ob["accuracy"], Dplus2=ob["Dplus2"],
                    Dminus2=ob["Dminus2"], Dplus=ob["Dplus"],
                    Dminus=ob["Dminus"], gaussianAccuracy=ob["gaussianAccuracy"],
                    fgsmAccuracy=ob["fgsmAccuracy"],
                    lambdaAT0=at["lambdaAT0"], KAT=at["KAT"],
                    fracViolated=at["frac_violated"]))
            wcsv.writerow({k: row.get(k, "") for k in FIELDS})
            if (i + 1) % 100 == 0:
                print(f"[{i+1}/{len(rows)}]", flush=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
