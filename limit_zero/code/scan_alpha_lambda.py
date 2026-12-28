"""Task 4.3 (revision P1-S9/S11): alpha / lambda dependence scan at zero
temperature (tau-model production path).

Sweeps alpha in [0.1, 5] and lambda in [0.01, 2] at fixed (dF, Delta),
records status/residual/branch and the raw hinge energy E_h per sample
(separate from the regularized total energy e0).

Output: ../data/zero_T_alpha_lambda_scan.csv (+ .meta.md)
"""

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from zero_T_tau import ZeroTTauSolver
from zero_T_core import observables

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
DATA.mkdir(parents=True, exist_ok=True)

FIELDS = ["alpha", "lambda", "dF", "Delta", "tau", "status", "residual",
          "resRecheck", "nIter", "nFail", "branch", "M", "q", "chi", "e0",
          "Eh", "lambdaChi", "accuracy", "Dplus2", "Dminus2"]


def solve_one(args):
    alpha, lam, dF, delta, tau, n_samples, tol = args
    s = ZeroTTauSolver(m=1.0, delta=delta, alpha=alpha, dF=dF, lam=lam,
                       tau=tau, seed=0, n_samples=n_samples)
    best = None
    for x0 in ([1.5, 2.5, 1 / max(lam, 1e-4)],
               [0.8, 1.2, 1 / max(lam, 1e-4)],
               [2.0, 4.5, 1 / max(lam, 1e-4)]):
        x, conv, it, res, obs = s.solve(x0=np.array(x0), max_iter=200, tol=tol)
        if best is None or (np.isfinite(res) and res < best[3]):
            best = (x, conv, it, res, obs)
        if conv and x[0] >= 0.005:
            break
    x, conv, it, res, obs = best
    M, q, chi = x
    branch = "undetermined"
    if np.all(np.isfinite([M, q, chi])):
        branch = "trivial" if (q > 10.0 or abs(M) < 0.005) else "nontrivial"
    e0 = obs.get("e0", np.nan)
    Eh = e0 - lam * q / 2.0 + (q - M * M) / (2.0 * chi) \
        if np.all(np.isfinite([M, q, chi])) and np.isfinite(e0) and chi > 0 \
        else np.nan
    row = dict(alpha=alpha, **{"lambda": lam}, dF=dF, Delta=delta, tau=tau,
               status=obs.get("status", "converged" if conv else "failed"),
               residual=res, resRecheck=obs.get("res_recheck", np.nan),
               nIter=it, nFail=obs.get("n_fail", 0), branch=branch)
    if np.all(np.isfinite([M, q, chi])) and branch == "nontrivial":
        ob = observables(M, q, chi, 1.0, delta, dF, alpha, lam)
        row.update(dict(M=M, q=q, chi=chi, e0=e0, Eh=Eh,
                        lambdaChi=lam * chi if chi > 0 else np.nan,
                        accuracy=ob["accuracy"], Dplus2=ob["Dplus2"],
                        Dminus2=ob["Dminus2"]))
    return row


def scan(alpha_grid, lam_grid, dF=2.0, delta=0.5, tau=0.02, n_samples=8192,
         tol=2e-4, procs=8, out=None):
    tasks = [(float(a), float(l), dF, delta, tau, n_samples, tol)
             for a in alpha_grid for l in lam_grid]
    t0 = time.time()
    rows = []
    out_file = None
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out_file = open(out, "w", newline="")
        writer = csv.DictWriter(out_file, fieldnames=FIELDS,
                                extrasaction="ignore")
        writer.writeheader()

    def emit(r):
        rows.append(r)
        if out_file is not None:
            writer.writerow({k: r.get(k, "") for k in FIELDS})
            out_file.flush()

    with ProcessPoolExecutor(max_workers=procs) as ex:
        for r in ex.map(solve_one, tasks):
            emit(r)
            print(f"[{len(rows)}/{len(tasks)}] a={r['alpha']} lam={r['lambda']} "
                  f"{r['status']} ({time.time()-t0:.0f}s)", flush=True)
    if out_file is not None:
        out_file.close()
        print("wrote", out)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, nargs="+",
                    default=list(np.round(np.geomspace(0.1, 5.0, 12), 4)))
    ap.add_argument("--lambda", dest="lams", type=float, nargs="+",
                    default=[2.0, 1.0, 0.8, 0.4, 0.1, 0.03, 0.01])
    ap.add_argument("--dF", type=float, default=2.0)
    ap.add_argument("--Delta", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--n-samples", type=int, default=8192)
    ap.add_argument("--tol", type=float, default=2e-4)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", type=str,
                    default=str(DATA / "zero_T_alpha_lambda_scan.csv"))
    args = ap.parse_args()
    scan(args.alpha, args.lams, dF=args.dF, delta=args.Delta, tau=args.tau,
         n_samples=args.n_samples, tol=args.tol, procs=args.procs,
         out=args.out)


if __name__ == "__main__":
    main()
