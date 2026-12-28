"""Theory line at the experiment's (alpha, dF) grid for the experiment
comparison figure (revision P1-S9; D^2 definitions aligned on both sides).

Reads the experiment dF/alpha list and solves the zero-T tau-model at each
point (Delta = 0.55, m = 1, lambda = 0.8, tau = 0.02), recording status.
Output: ../data/zero_T_experiment_line.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from zero_T_tau import ZeroTTauSolver
from zero_T_core import observables

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
EXP = Path(__file__).resolve().parents[2] / "data/theory_results" / (
           "nn_triplet_gaussian_summary.csv")

FIELDS = ["alpha", "dF", "Delta", "tau", "status", "residual", "nIter",
          "branch", "M", "q", "chi", "e0", "accuracy", "Dplus2", "Dminus2",
          "kappa", "R1", "gamma1", "fgsmAccuracy"]


def solve_point(alpha, dF, Delta, lam, tau, n_samples, tol):
    s = ZeroTTauSolver(m=1.0, delta=Delta, alpha=alpha, dF=dF, lam=lam,
                       tau=tau, seed=0, n_samples=n_samples,
                       use_gh=True, n_gh=8)
    best = None
    for x0 in ([1.5, 2.5, 1 / lam], [0.8, 1.2, 1 / lam]):
        x, conv, it, res, obs = s.solve(x0=np.array(x0), max_iter=200,
                                        tol=tol)
        if best is None or (np.isfinite(res) and res < best[3]):
            best = (x, conv, it, res, obs)
        if conv and x[0] >= 0.005:
            break
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Delta", type=float, default=0.55)
    ap.add_argument("--lambda", dest="lam", type=float, default=0.8)
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--n-samples", type=int, default=8192)
    ap.add_argument("--tol", type=float, default=2e-4)
    ap.add_argument("--out", type=str,
                    default=str(DATA / "zero_T_experiment_line.csv"))
    args = ap.parse_args()

    rows = list(csv.DictReader(open(EXP)))
    alphas = sorted({float(r["alpha"]) for r in rows})
    dFs = sorted({float(r["dF"]) for r in rows})
    out_rows = []
    for alpha in alphas:
        for dF in dFs:
            x, conv, it, res, obs = solve_point(alpha, dF, args.Delta,
                                                args.lam, args.tau,
                                                args.n_samples, args.tol)
            M, q, chi = x
            branch = "undetermined"
            if np.all(np.isfinite([M, q, chi])):
                branch = "trivial" if (q > 10.0 or abs(M) < 0.005) \
                    else "nontrivial"
            row = dict(alpha=alpha, dF=dF, Delta=args.Delta, tau=args.tau,
                       status=obs.get("status",
                                      "converged" if conv else "failed"),
                       residual=res, nIter=it, branch=branch)
            if np.all(np.isfinite([M, q, chi])) and branch == "nontrivial":
                ob = observables(M, q, chi, 1.0, args.Delta, dF, alpha,
                                 args.lam)
                row.update(dict(M=M, q=q, chi=chi, e0=obs.get("e0", np.nan),
                                accuracy=ob["accuracy"],
                                Dplus2=ob["Dplus2"],
                                Dminus2=ob["Dminus2"],
                                kappa=ob["kappa"], R1=ob["R1"],
                                gamma1=ob["gamma1"],
                                fgsmAccuracy=ob["fgsmAccuracy"]))
            out_rows.append(row)
            print(f"a={alpha} dF={dF}: {row['status']} res={res:.2e}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(out_rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
