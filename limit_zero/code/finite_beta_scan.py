"""Finite-beta phase grid scanner (beta = 20) for the pure-temperature
difference figure (revision P1-S9).

Same tau model on BOTH sides of the temperature comparison:
    zero-T side : zero_T_saddle.py --tau <tau>
    finite side : this scanner at beta = 20, same tau.

Every row carries status/residual/branch like the zero-T scanner.
Output: ../data/beta20_phase_grid.csv
"""

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import finite_beta_solver as fb
from finite_beta_solver import finite_beta_observables

ROOT = Path(__file__).resolve().parent

CSV_FIELDS = [
    "alpha", "dF", "Delta", "tau", "beta", "status", "residual", "nIter",
    "branch", "M", "qd", "q", "chi", "e0", "kappa", "accuracy", "Dplus2",
    "Dminus2", "Dplus", "Dminus", "gaussianAccuracy", "fgsmAccuracy",
    "R1", "gamma1", "sigmaAttack", "epsilonAttack",
]


def solve_point(dF, delta, alpha, lam, m, tau, beta, init):
    s = fb.FiniteBetaSolver(m=m, delta=delta, alpha=alpha, dF=dF, lam=lam,
                            beta=beta, tau=tau, n_v=7, n_u=6)
    starts = []
    if init is not None and np.all(np.isfinite(init)):
        starts.append(np.asarray(init, float))
    starts += [np.array([1.5, 2.5, 1.0 / lam])]
    best = None
    for x0 in starts:
        x, conv, it, res, obs = s.solve(x0=x0, max_iter=300, tol=1e-8)
        if best is None or (np.isfinite(res) and res < best[3]):
            best = (x, conv, it, res, obs)
        if conv and x[0] >= 0.005:
            break
    return best


def solve_row(args):
    (alpha, delta, dF_list, lam, m, tau, beta, prev_delta) = args
    rows = []
    init = np.array([1.5, 2.5, 1.0 / lam])
    for k, dF in enumerate(dF_list):
        extra = prev_delta[k] if prev_delta is not None else None
        try:
            best = solve_point(dF, delta, alpha, lam, m, tau, beta, extra)
        except Exception as e:
            print(f"ERROR Delta={delta} dF={dF}: {e}", flush=True)
            rows.append(dict(alpha=alpha, dF=dF, Delta=delta, tau=tau,
                             beta=beta, status="exception", residual=np.nan,
                             nIter=0, branch="undetermined"))
            continue
        x, conv, it, res, obs = best
        # FINITE-T STATE CONTRACT (revision 14.3): x = (M, qd, q);
        # chi = beta*(qd - q) is derived, never stored in x.
        M, qd, q = x
        branch = "undetermined"
        if np.all(np.isfinite([M, qd, q])):
            branch = "trivial" if (q > 10.0 or abs(M) < 0.005) else "nontrivial"
        chi = beta * (qd - q) if np.all(np.isfinite([M, qd, q])) and qd >= q             else np.nan
        row = dict(alpha=alpha, dF=dF, Delta=delta, tau=tau, beta=beta,
                   status=obs.get("status", "converged" if conv else "failed"),
                   residual=res, nIter=it, branch=branch)
        if np.all(np.isfinite([M, qd, q])) and branch == "nontrivial"                 and qd >= q:
            row.update(dict(M=M, qd=qd, q=q, chi=chi,
                            e0=obs.get("e0", np.nan)))
            ob = finite_beta_observables(M, qd, q, m, delta, dF, alpha, lam,
                                         beta)
            row.update({k: ob[k] for k in
                        ["kappa", "accuracy", "Dplus2", "Dminus2", "Dplus",
                         "Dminus", "R1", "gamma1"]})
            # finite-beta attack observables use the qd test field; the
            # zero-T attack formulas are not applicable, so leave them blank
            row.update(dict(gaussianAccuracy=np.nan, fgsmAccuracy=np.nan,
                            sigmaAttack=np.nan, epsilonAttack=np.nan))
        if conv:
            # continuation warm start stays in the (M, qd, q) contract
            init = np.array([M, qd, q])
        rows.append(row)
    return rows


def scan_grid(alphas, dF_min, dF_max, dF_n, delta_min, delta_max, delta_n,
              lam=0.8, m=1.0, tau=0.25, beta=20.0, procs=8, out=None):
    dF_list = np.linspace(dF_min, dF_max, dF_n)
    delta_list = np.linspace(delta_min, delta_max, delta_n)
    tasks = [(alpha, float(delta), dF_list, lam, m, tau, beta, None)
             for alpha in alphas for delta in delta_list]
    t0 = time.time()
    out_file = None
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out_file = open(out, "w", newline="")
        writer = csv.DictWriter(out_file, fieldnames=CSV_FIELDS,
                                extrasaction="ignore")
        writer.writeheader()

    def emit(rrows):
        if out_file is not None:
            for row in rrows:
                writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})
            out_file.flush()

    with ProcessPoolExecutor(max_workers=procs) as ex:
        for i, rrows in enumerate(ex.map(solve_row, tasks)):
            emit(rrows)
            print(f"[{i+1}/{len(tasks)}] done, t={time.time()-t0:.0f}s",
                  flush=True)
    if out_file is not None:
        out_file.close()
        print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.3, 0.6, 0.9])
    ap.add_argument("--dF", type=float, nargs=3, default=[0.0, 4.0, 33])
    ap.add_argument("--Delta", type=float, nargs=3, default=[0.1, 2.5, 25])
    ap.add_argument("--lambda", dest="lam", type=float, default=0.8)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--beta", type=float, default=20.0)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", type=str,
                    default=str(ROOT.parent / "data" / "beta20_phase_grid.csv"))
    args = ap.parse_args()
    scan_grid(args.alpha, args.dF[0], args.dF[1], int(args.dF[2]),
              args.Delta[0], args.Delta[1], int(args.Delta[2]),
              lam=args.lam, m=args.m, tau=args.tau, beta=args.beta,
              procs=args.procs, out=args.out)


if __name__ == "__main__":
    main()
