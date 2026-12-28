"""Task 4.4: optimal margin d_F* for robust accuracy at zero temperature.

Maximizes Acc_FGSM(d_F) = Phi((kappa - eps gamma1)/Delta) over d_F at fixed
(alpha, Delta, lambda, eps), producing the d_F* phase diagram and the
mechanism curves (kappa vs gamma1 competition).

Output: ../data/zero_T_optimal_dF.csv (+ .meta.md)
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from zero_T_core import ZeroTSolver, observables

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
DATA.mkdir(parents=True, exist_ok=True)


def line(alpha, Delta, lam, m, eps, dF_vals, n_samples=32768, tol=2e-4):
    s = None
    init = np.array([1.5, 2.5, 1 / lam])
    out = []
    for dF in dF_vals:
        s = ZeroTSolver(m=m, delta=Delta, alpha=alpha, dF=dF, lam=lam,
                        n_samples=n_samples, use_torch=True)
        best = None
        for x0 in (init, np.array([1.5, 2.5, 1 / lam])):
            x, conv, it, res, obs = s.solve(x0=x0, max_iter=200, tol=tol)
            if best is None or (np.all(np.isfinite(x)) and res < best[3]):
                best = (x, conv, it, res, obs)
            if conv and x[0] >= 0.005:
                break
        x, conv, it, res, obs = best
        row = dict(alpha=alpha, Delta=Delta, lambda_=lam, eps=eps, dF=dF,
                   status="converged" if conv else "failed", nIter=it)
        if np.all(np.isfinite(x)) and x[0] >= 0.005:
            M, q, chi = x
            ob = observables(M, q, chi, m, Delta, dF, alpha, lam)
            row.update(dict(M=M, q=q, chi=chi, kappa=ob["kappa"],
                            gamma1=ob["gamma1"], accuracy=ob["accuracy"]))
            init = np.array([M, q, chi])
        out.append(row)
    return out


def _acc_fgsm(kappa, gamma1, Delta, eps):
    from math import erf
    arg = (kappa - eps * gamma1) / Delta
    return 0.5 * (1 + erf(arg / np.sqrt(2)))


def run(combos, dF_min, dF_max, dF_n, m=1.0, lam=0.8, n_samples=32768,
        out=None):
    dF_vals = np.linspace(dF_min, dF_max, dF_n)
    rows = []
    t0 = time.time()
    for i, (alpha, Delta, eps) in enumerate(combos):
        r = line(alpha, Delta, lam, m, eps, dF_vals, n_samples=n_samples)
        for row in r:
            if "kappa" in row:
                row["fgsmAccuracy"] = _acc_fgsm(row["kappa"], row["gamma1"],
                                                Delta, eps)
        rows.extend(r)
        best = max([x for x in r if "fgsmAccuracy" in x],
                   key=lambda x: x["fgsmAccuracy"], default=None)
        print(f"[{i+1}/{len(combos)}] alpha={alpha} Delta={Delta} eps={eps} "
              f"t={time.time()-t0:.0f}s dF*="
              f"{best['dF'] if best else None}", flush=True)
    if out:
        out = Path(out)
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[
                "alpha", "Delta", "lambda_", "eps", "dF", "status", "nIter",
                "M", "q", "chi", "kappa", "gamma1", "accuracy",
                "fgsmAccuracy"])
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in w.fieldnames})
        print("wrote", out)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, nargs="+",
                    default=[0.3, 0.6, 0.9, 1.5])
    ap.add_argument("--Delta", type=float, nargs="+",
                    default=[0.25, 0.5, 0.8, 1.2])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--dF", type=float, nargs=3, default=[0.1, 5.0, 99])
    ap.add_argument("--lambda", dest="lam", type=float, default=0.8)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--n-samples", type=int, default=32768)
    ap.add_argument("--out", type=str,
                    default=str(DATA / "zero_T_optimal_dF.csv"))
    args = ap.parse_args()
    combos = [(a, dl, e) for a in args.alpha for dl in args.Delta
              for e in args.eps]
    run(combos, args.dF[0], args.dF[1], int(args.dF[2]), m=args.m,
        lam=args.lam, n_samples=args.n_samples, out=args.out)


if __name__ == "__main__":
    main()
