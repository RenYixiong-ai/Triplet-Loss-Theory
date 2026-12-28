"""Task 4.5 (revision P1-S11): SAT/UNSAT re-evaluation at zero temperature.

Criterion (derived): the raw hinge ground-state energy per sample
    E_h = E_v[ell*(zbar)]   (the constraint-violation energy)
must tend to 0 as lambda -> 0 in the SAT phase, while lambda*chi -> 1
(chi ~ 1/lambda).  In the UNSAT phase E_h stays > 0 and lambda*chi -> 0.

Every probe solve records status/residual/branch; classification requires
ALL probe lambdas converged (status == "converged", branch nontrivial).
If any probe fails the point is "undetermined" - no bisection is attempted
across undetermined points, and no threshold trick is used.

Output: ../data/zero_T_capacity.csv (+ .meta.md)
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from zero_T_tau import ZeroTTauSolver, envelope_tau
from zero_T_core import g_of

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
DATA.mkdir(parents=True, exist_ok=True)

LAM_PROBE = [1.0, 0.1, 0.01, 0.003]


def solve_probe(alpha, dF, Delta, lam, tau=0.02, n_samples=8192, tol=2e-4):
    s = ZeroTTauSolver(m=1.0, delta=Delta, alpha=alpha, dF=dF, lam=lam,
                       tau=tau, seed=0, n_samples=n_samples,
                       use_gh=True, n_gh=8)
    best = None
    for x0 in ([1.5, 2.5, 1 / max(lam, 1e-4)],
               [0.8, 1.2, 1 / max(lam, 1e-4)],
               [2.0, 4.5, 1 / max(lam, 1e-4)]):
        x, conv, it, res, obs = s.solve(x0=np.array(x0), max_iter=200, tol=tol)
        if best is None or (np.isfinite(res) and res < best[3]):
            best = (x, conv, it, res, obs)
        if conv and x[0] >= 0.005:
            break
    return best


def classify(alpha, dF, Delta, tau=0.02, n_samples=8192, tol=2e-4):
    """Probe lambdas, then classify SAT / UNSAT / undetermined.

    Revision 14.9: energies are computed DIRECTLY at the final z* of each
    converged probe (raw ReLU hinge, tau-softplus, proximal quadratic cost,
    envelope value, regularizer, saddle free energy); the SAT criterion uses
    the RAW hinge energy, and the monotonicity conditions enter the verdict.
    Branch identity is tracked across the lambda sequence.
    """
    rows = {}
    for lam in LAM_PROBE:
        x, conv, it, res, obs = solve_probe(alpha, dF, Delta, lam, tau,
                                            n_samples, tol)
        M, q, chi = x
        e0 = obs.get("e0", np.nan)
        if np.all(np.isfinite([M, q, chi])) and np.isfinite(e0) and chi > 0                 and conv:
            s = ZeroTTauSolver(m=1.0, delta=Delta, alpha=alpha, dF=dF,
                               lam=lam, tau=tau, seed=0, n_samples=n_samples,
                               use_gh=True, n_gh=8)
            c = Delta ** 2 * chi
            zbar = s.m * s.y[None, :] * M + Delta * np.sqrt(q) * s.v
            env = envelope_tau(zbar, dF, c, tau, single_start=False)
            ok = env["status"] == 0
            if np.all(ok):
                gz = g_of(env["zstar"], dF)
                raw_hinge = float(np.sum(s.w * np.maximum(gz, 0.0)))
                softplus = float(np.sum(s.w * (
                    tau * np.logaddexp(0.0, gz / tau))))
                proximal = float(np.sum(s.w * np.sum(env["u"] ** 2, axis=1)
                                        / (2.0 * c)))
                envelope_v = float(np.sum(s.w * env["ell"]))
                reg = lam * q / 2.0
                free = e0
            else:
                raw_hinge = softplus = proximal = envelope_v = reg = free = np.nan
        else:
            raw_hinge = softplus = proximal = envelope_v = reg = free = np.nan
        rows[lam] = dict(conv=conv, status=obs.get("status"), res=res,
                         M=M, q=q, chi=chi, e0=e0, Eh=raw_hinge,
                         softplus=softplus, proximal=proximal,
                         envelope=envelope_v, regTerm=reg, freeEnergy=free,
                         lambdaChi=lam * chi if chi > 0 else np.nan)
    ok = all(r["conv"] and np.isfinite(r["Eh"]) and np.isfinite(r["lambdaChi"])
             for r in rows.values())
    if not ok:
        return "undetermined", rows
    lams = LAM_PROBE
    lchi = [rows[l]["lambdaChi"] for l in lams]
    Eh = [rows[l]["Eh"] for l in lams]
    # branch tracking: M/q must not jump by more than 50% between probes
    Ms = [rows[l]["M"] for l in lams]
    qs = [rows[l]["q"] for l in lams]
    branch_ok = all(abs(Ms[i] - Ms[i + 1]) < 0.5 * max(abs(Ms[i]), 1e-6)
                    and abs(qs[i] - qs[i + 1]) < 0.5 * max(abs(qs[i]), 1e-6)
                    for i in range(len(lams) - 1))
    # monotonicity conditions actually enter the verdict (revision 14.9):
    # lambda*chi must be non-increasing in lambda, and the raw hinge energy
    # non-decreasing in lambda, across ALL consecutive probes
    monotone_lchi = all(lchi[i] >= lchi[i + 1] - 5e-3
                        for i in range(len(lchi) - 1))
    monotone_Eh = all(Eh[i] <= Eh[i + 1] + 5e-3 for i in range(len(Eh) - 1))
    if not (branch_ok and monotone_lchi and monotone_Eh):
        return "undetermined", rows
    if lchi[-1] > 0.8 and Eh[-1] < 5e-3 and Eh[-1] <= Eh[0] + 1e-6:
        return "SAT", rows
    if lchi[-1] < 0.25 and Eh[-1] > 5e-3:
        return "UNSAT", rows
    return "undetermined", rows


def run(alpha_grid, dF_grid, Delta_grid, tau=0.02, n_samples=8192,
        tol=2e-4, out=None):
    rows = []
    t0 = time.time()
    out = Path(out) if out is not None else None
    for dF in dF_grid:
        for Delta in Delta_grid:
            for alpha in alpha_grid:
                verdict, pr = classify(alpha, dF, Delta, tau, n_samples, tol)
                row = dict(dF=dF, Delta=Delta, alpha=alpha, verdict=verdict,
                           tau=tau, n_samples=n_samples)
                for lam in LAM_PROBE:
                    r = pr[lam]
                    row.update({
                        f"lam{lam}_status": r["status"],
                        f"lam{lam}_res": r["res"],
                        f"lam{lam}_M": r["M"], f"lam{lam}_q": r["q"],
                        f"lam{lam}_chi": r["chi"],
                        f"lam{lam}_Eh": r["Eh"],
                        f"lam{lam}_softplus": r["softplus"],
                        f"lam{lam}_proximal": r["proximal"],
                        f"lam{lam}_envelope": r["envelope"],
                        f"lam{lam}_regTerm": r["regTerm"],
                        f"lam{lam}_freeEnergy": r["freeEnergy"],
                        f"lam{lam}_lambdaChi": r["lambdaChi"]})
                rows.append(row)
                print(f"dF={dF} D={Delta} a={alpha}: {verdict} "
                      f"(lamChi={[round(pr[l]['lambdaChi'],3) if np.isfinite(pr[l]['lambdaChi']) else None for l in LAM_PROBE]}, "
                      f"Eh={[round(pr[l]['Eh'],4) if np.isfinite(pr[l]['Eh']) else None for l in LAM_PROBE]}) "
                      f"t={time.time()-t0:.0f}s", flush=True)
                if out is not None:
                    # incremental emit: every finished row is durable, so a
                    # killed scan never loses completed work
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with open(out, "w", newline="") as f:
                        allkeys = sorted({k for rr in rows for k in rr})
                        wr = csv.DictWriter(f, fieldnames=allkeys)
                        wr.writeheader()
                        wr.writerows(rows)
    if out is not None:
        print("wrote", out)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, nargs="+",
                    default=[0.1, 0.3, 0.6, 1.0, 2.0, 5.0])
    ap.add_argument("--dF", type=float, nargs="+", default=[2.0])
    ap.add_argument("--Delta", type=float, nargs="+", default=[0.3, 0.5, 0.8])
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--n-samples", type=int, default=8192)
    ap.add_argument("--tol", type=float, default=2e-4)
    ap.add_argument("--out", type=str,
                    default=str(DATA / "zero_T_capacity.csv"))
    args = ap.parse_args()
    run(args.alpha, args.dF, args.Delta, tau=args.tau,
        n_samples=args.n_samples, tol=args.tol, out=args.out)


if __name__ == "__main__":
    main()
