"""AT stability scan across temperatures (revision P1-S8).

For a fixed tau, compares the AT replicon at finite beta in {5, 20, 50}
against the zero-T tau-model limit at the SAME tau and the SAME saddle
(no mixing of exact-ReLU saddles with tau Hessians).  The zero-T lambda_AT^0
is the beta^2-normalized limit:  lambda_AT(beta)/beta^2 -> lambda_AT^0.

Output: ../data/at_beta_evolution.csv
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

import finite_beta_solver as fb
from finite_beta_solver import zero_to_finite
from zero_T_core import at_replicon0_reg
from zero_T_tau import ZeroTTauSolver

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
DATA.mkdir(parents=True, exist_ok=True)

FIELDS = ["dF", "Delta", "alpha", "tau", "beta", "status", "M", "q", "chi",
          "lambdaAT", "lambdaAT_scaled", "lambdaAT0", "KAT"]


def zeroT_point(dF, Delta, alpha, lam, tau, n_samples=32768):
    s = ZeroTTauSolver(m=1.0, delta=Delta, alpha=alpha, dF=dF, lam=lam,
                       tau=tau, seed=0, n_samples=n_samples)
    x, conv, it, res, obs = s.solve(x0=np.array([1.5, 2.5, 1.0 / lam]),
                                    max_iter=300, tol=1e-8)
    M, q, chi = x
    at = at_replicon0_reg(M, q, chi, 1.0, Delta, alpha, dF,
                          s.v, s.y, s.w, tau=tau)
    return dict(status=obs.get("status"), M=M, q=q, chi=chi,
                lambdaAT0=at["lambdaAT0"], KAT=at["KAT"])


def finiteT_point(dF, Delta, alpha, lam, tau, beta, warm):
    s = fb.FiniteBetaSolver(m=1.0, delta=Delta, alpha=alpha, dF=dF, lam=lam,
                            beta=beta, tau=tau, n_v=7, n_u=6)
    # warm is the zero-T (M, q, chi) state: convert per revision 14.3
    if warm is not None and np.all(np.isfinite(warm)):
        x0 = np.array(zero_to_finite(float(warm[0]), float(warm[1]),
                                     float(warm[2]), beta))
    else:
        x0 = np.array([1.5, 2.5, 1.0 / lam])
    x, conv, it, res, obs = s.solve(x0=x0, max_iter=300, tol=1e-10)
    M, qd, q = x
    chi = beta * (qd - q) if np.all(np.isfinite(x)) and qd >= q else np.nan
    return dict(status=obs.get("status", "converged" if conv else "failed"),
                M=M, qd=qd, q=q, chi=chi,
                lambdaAT=obs.get("lamAT", np.nan), KAT=obs.get("KAT", np.nan))


def run(points, lam=0.8, tau=0.25, betas=(5, 20, 50), out=None,
        n_samples=32768):
    rows = []
    for (dF, Delta, alpha) in points:
        t0 = time.time()
        zt = zeroT_point(dF, Delta, alpha, lam, tau, n_samples)
        rows.append(dict(dF=dF, Delta=Delta, alpha=alpha, tau=tau, beta=np.inf,
                         status=zt["status"], M=zt["M"], q=zt["q"],
                         chi=zt["chi"], lambdaAT=np.nan,
                         lambdaAT_scaled=np.nan, lambdaAT0=zt["lambdaAT0"],
                         KAT=zt["KAT"]))
        print(f"dF={dF} D={Delta} a={alpha}: zeroT lambdaAT0="
              f"{zt['lambdaAT0']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        warm = [zt["M"], zt["q"], zt["chi"]]
        for beta in betas:
            ft = finiteT_point(dF, Delta, alpha, lam, tau, beta, warm)
            scaled = ft["lambdaAT"] / beta ** 2 if np.isfinite(ft["lambdaAT"]) \
                else np.nan
            rows.append(dict(dF=dF, Delta=Delta, alpha=alpha, tau=tau,
                             beta=beta, status=ft["status"], M=ft["M"],
                             q=ft["q"], chi=ft["chi"],
                             lambdaAT=ft["lambdaAT"], lambdaAT_scaled=scaled,
                             lambdaAT0=np.nan, KAT=ft["KAT"]))
            print(f"  beta={beta}: lambdaAT/beta^2={scaled:.3f} "
                  f"status={ft['status']}", flush=True)
            if np.all(np.isfinite([ft["M"], ft["q"], ft["chi"]])):
                # next beta uses the SAME zero-T warm start converted for
                # the new beta inside finiteT_point (no cross-beta reuse of
                # (M, qd, q) tuples)
                warm = [ft["M"], ft["q"], ft["chi"]]
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(rows)
        print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", type=float, nargs=3, action="append",
                    dest="points",
                    default=[[2.0, 0.3, 1.0], [2.0, 0.5, 0.6],
                             [2.0, 0.8, 0.6], [2.0, 1.2, 0.6]])
    ap.add_argument("--lambda", dest="lam", type=float, default=0.8)
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--betas", type=float, nargs="+", default=[5.0, 20.0, 50.0])
    ap.add_argument("--n-samples", type=int, default=32768)
    ap.add_argument("--out", type=str,
                    default=str(DATA / "at_beta_evolution.csv"))
    args = ap.parse_args()
    run([tuple(p) for p in args.points], lam=args.lam, tau=args.tau,
        betas=args.betas, out=args.out, n_samples=args.n_samples)


if __name__ == "__main__":
    main()
