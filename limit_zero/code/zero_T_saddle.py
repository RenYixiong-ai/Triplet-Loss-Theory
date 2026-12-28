"""Zero-T RS phase-grid scanner (Task 2 / 4.1 / 4.3 / 4.4), tau-model
production path (revision P1-S7/S8).

The production engine is the tau-regularized zero-T model
(zero_T_tau.ZeroTTauSolver); the AT replicon is computed on the SAME tau
model at the SAME saddle (at_replicon0_reg) - no mixing of exact-ReLU
saddles with tau Hessians.  The tau -> 0 consistency is checked separately
(m1_tau_convergence + exact-model cross-checks).

Every row carries: status, residual, independent res_recheck, nIter, n_fail
and the physical-state checks q >= M^2, chi > 0 (enforced by the solver).
Failed / invalid points are written with status != converged; downstream
plots must filter on status.

Usage:
    python zero_T_saddle.py --alpha 0.3 0.6 0.9 --dF 0 4 33 --Delta 0.1 2.5 25 \
        --tau 0.02 --out ../data/zero_T_phase_grid.csv --procs 12
"""

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from zero_T_core import at_replicon0_reg, observables
from zero_T_tau import ZeroTTauSolver

ROOT = Path(__file__).resolve().parent

CSV_FIELDS = [
    "alpha", "dF", "Delta", "tau", "status", "residual", "resRecheck",
    "nIter", "nFail", "branch", "M", "q", "chi", "e0", "kappa", "R1",
    "gamma1", "accuracy", "Dplus2", "Dminus2", "Dplus", "Dminus",
    "sigmaAttack", "gaussianAccuracy", "epsilonAttack", "fgsmAccuracy",
    "lambdaAT0", "KAT", "AT_status", "failMass", "nFallback",
]


def solve_point(dF, delta, alpha, lam, m, tau, init, extra_inits=None,
                n_samples=32768, max_iter=60, tol=2e-4, seed=0, use_gh=False,
                n_gh=8):
    """Solve one grid point; init = (M, q, chi) continuation guess."""
    solver = ZeroTTauSolver(m=m, delta=delta, alpha=alpha, dF=dF, lam=lam,
                            tau=tau, seed=seed, n_samples=n_samples,
                            use_gh=use_gh, n_gh=n_gh)
    best = None
    starts = []
    if init is not None and np.all(np.isfinite(init)):
        starts.append(np.asarray(init, dtype=float))
    for xi in (extra_inits or []):
        if xi is not None and np.all(np.isfinite(xi)):
            starts.append(np.asarray(xi, dtype=float))
    starts += [np.array([1.5, 2.5, 1.0 / lam])]
    for x0 in starts:
        x, conv, it, res, obs = solver.solve(x0=x0, max_iter=max_iter, tol=tol)
        if best is None or (np.isfinite(res) and res < best[3]):
            best = (x, conv, it, res, obs)
        if conv and x[0] >= 0.005:
            break
    x, conv, it, res, obs = best
    return dict(dF=dF, Delta=delta, alpha=alpha, x=x, conv=conv, it=it,
                res=res, obs=obs)


def solve_row(args):
    """Worker for one (alpha, Delta) row scanned over dF with continuation."""
    (alpha, delta, dF_list, lam, m, tau, n_samples, tol, prev_delta, use_gh,
     n_gh) = args
    rows = []
    init = np.array([1.5, 2.5, 1.0 / lam])
    for k, dF in enumerate(dF_list):
        extra = [prev_delta[k] if prev_delta is not None else None]
        try:
            r = solve_point(dF, delta, alpha, lam, m, tau, init,
                            extra_inits=extra, n_samples=n_samples, tol=tol,
                            use_gh=use_gh, n_gh=n_gh)
        except Exception as e:
            r = dict(dF=dF, Delta=delta, alpha=alpha,
                     x=np.array([np.nan, np.nan, np.nan]), conv=False,
                     it=0, res=np.nan, obs=dict(status="exception"))
            print(f"ERROR at Delta={delta} dF={dF}: {e}", flush=True)
        M, q, chi = r["x"]
        obs = r["obs"]
        status = obs.get("status", "converged" if r["conv"] else "failed")
        branch = "undetermined"
        if np.all(np.isfinite([M, q, chi])):
            branch = "trivial" if (q > 10.0 or abs(M) < 0.005) else "nontrivial"
        row = dict(alpha=alpha, dF=dF, Delta=delta, tau=tau, status=status,
                   residual=r["res"], resRecheck=obs.get("res_recheck", np.nan),
                   nIter=r["it"], nFail=obs.get("n_fail", 0),
                   failMass=obs.get("fail_mass", 0.0),
                   nFallback=obs.get("n_fallback", 0), branch=branch)
        if np.all(np.isfinite([M, q, chi])) and branch == "nontrivial":
            row.update(dict(M=M, q=q, chi=chi, e0=obs.get("e0", np.nan)))
            ob = observables(M, q, chi, m, delta, dF, alpha, lam)
            row.update({k: ob[k] for k in
                        ["kappa", "R1", "gamma1", "accuracy", "Dplus2",
                         "Dminus2", "Dplus", "Dminus", "gaussianAccuracy",
                         "fgsmAccuracy", "sigmaAttack", "epsilonAttack"]})
            # AT on the SAME tau model at the SAME saddle
            sol = ZeroTTauSolver(m=m, delta=delta, alpha=alpha, dF=dF,
                                 lam=lam, tau=tau, seed=0,
                                 n_samples=n_samples, use_gh=use_gh,
                                 n_gh=n_gh)
            at = at_replicon0_reg(M, q, chi, m, delta, alpha, dF,
                                  sol.v, sol.y, sol.w, tau=tau)
            row.update(dict(lambdaAT0=at["lambdaAT0"], KAT=at["KAT"],
                            AT_status=at.get("AT_status", "unknown"),
                            failMass=at.get("fail_mass", 0.0)))
        if r["conv"]:
            init = np.array([M, q, chi])
        rows.append(row)
    return rows


def scan_grid(alphas, dF_min, dF_max, dF_n, delta_min, delta_max, delta_n,
              lam=0.8, m=1.0, tau=0.02, n_samples=8192, tol=2e-4, procs=1,
              out=None, use_gh=False, n_gh=8):
    dF_list = np.linspace(dF_min, dF_max, dF_n)
    delta_list = np.linspace(delta_min, delta_max, delta_n)
    tasks = []
    for alpha in alphas:
        for delta in delta_list:
            tasks.append((alpha, float(delta), dF_list, lam, m, tau,
                          n_samples, tol, None, use_gh, n_gh))
    t0 = time.time()
    out_file = None
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out_file = open(out, "w", newline="")
        writer = csv.DictWriter(out_file, fieldnames=CSV_FIELDS,
                                extrasaction="ignore")
        writer.writeheader()

    seen_keys = set()

    def emit(rrows):
        if out_file is not None:
            for row in rrows:
                key = (row.get("alpha"), row.get("dF"), row.get("Delta"))
                if key in seen_keys:
                    raise RuntimeError(
                        f"duplicate grid key {key} (revision 14.8: no silent "
                        "overwrite; use a fresh output file)")
                seen_keys.add(key)
                writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})
            out_file.flush()

    if procs > 1:
        with ProcessPoolExecutor(max_workers=procs) as ex:
            for i, rrows in enumerate(ex.map(solve_row, tasks)):
                emit(rrows)
                print(f"[{i+1}/{len(tasks)}] done, t={time.time()-t0:.0f}s",
                      flush=True)
    else:
        prev_by_alpha = {a: None for a in alphas}
        for i, task in enumerate(tasks):
            alpha = task[0]
            task = task[:8] + (prev_by_alpha[alpha], task[9], task[10])
            rrows = solve_row(task)
            prev_by_alpha[alpha] = [
                np.array([r["M"], r["q"], r["chi"]])
                if np.all(np.isfinite([r.get("M", np.nan), r.get("q", np.nan),
                                       r.get("chi", np.nan)]))
                else None for r in rrows]
            emit(rrows)
            print(f"[{i+1}/{len(tasks)}] done, t={time.time()-t0:.0f}s",
                  flush=True)
    if out_file is not None:
        out_file.close()
        print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.3, 0.6, 0.9])
    ap.add_argument("--dF", type=float, nargs=3, default=[0.0, 4.0, 33])
    ap.add_argument("--Delta", type=float, nargs=3, default=[0.1, 2.5, 25])
    ap.add_argument("--lambda", dest="lam", type=float, default=0.8)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--n-samples", type=int, default=8192)
    ap.add_argument("--tol", type=float, default=2e-4)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--use-gh", action="store_true")
    ap.add_argument("--n-gh", type=int, default=8)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    scan_grid(args.alpha, args.dF[0], args.dF[1], int(args.dF[2]),
              args.Delta[0], args.Delta[1], int(args.Delta[2]),
              lam=args.lam, m=args.m, tau=args.tau,
              n_samples=args.n_samples, tol=args.tol,
              procs=args.procs, out=args.out, use_gh=args.use_gh,
              n_gh=args.n_gh)


if __name__ == "__main__":
    main()
