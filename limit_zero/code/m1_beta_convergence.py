"""Milestone M1 (revision P1-S7 + revision 15): two-step limit consistency.

Step a (beta -> infinity at FIXED tau = TAU_A):
    finite-beta RS solutions at beta in {20, 50, 100, 200} compared against
    the tau-envelope zero-T saddle AT THE SAME tau (a valid reference).

Step b (tau -> 0, independent):
    tau-envelope zero-T saddles at tau in {0.25, 0.1, 0.05, 0.02, 0.01}
    compared against an exact-ReLU zero-T saddle (heavy-validated envelope,
    warm-started from the tau=0.01 solution).

Revision 15 (single-state row contract): EVERY row field
(M, q, chi, e0, kappa, accuracy, Dplus2, Dminus2, residual, resRecheck,
nFail, status) is generated from ONE final state:

  * zero-T rows  : scipy root on the SAME deterministic map (GH-8 for the
                   tau model, seeded MC for the exact model); the residual
                   and resRecheck are BOTH ||F(x)-x|| / (1+||x||) recomputed
                   by a fresh map call at the root; e0/nFail come from that
                   same map call; kappa/Acc/D+- use zero-T formulas with q.
  * finite-beta  : the finite-beta map is recomputed at the returned state
                   and residual = resRecheck = ||F(x)-x||/(1+||x||) from
                   THAT call; test-field observables (kappa/Acc/D+-) use the
                   SELF-overlap q_d = q + chi/beta via finite_beta_observables
                   (the zero-T row uses q; the two are distinct by contract);
                   e0 stays NaN (the zero-T energy is not defined at finite
                   beta and the finite-beta solver exposes no energy).

Every row records: status, residual, resRecheck, nIter, n_fail, branch
identity, and >= 3 observables.  No hard-coded conv flags.

Output: ../data/m1_beta_convergence.csv, ../data/m1_tau_convergence.csv
"""

import csv
import time
from pathlib import Path

import numpy as np
from scipy.optimize import root

import finite_beta_solver as fb
from zero_T_core import ZeroTSolver, observables
from zero_T_tau import ZeroTTauSolver

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
DATA.mkdir(parents=True, exist_ok=True)
OUT_BETA = DATA / "m1_beta_convergence.csv"
OUT_TAU = DATA / "m1_tau_convergence.csv"

LINES = [
    dict(name="lineA", dF=2.0, delta=0.3, alpha=1.0),   # small-Delta regime
    dict(name="lineB", dF=2.0, delta=0.8, alpha=0.6),   # larger Delta
]
BETAS = [20.0, 50.0, 100.0, 200.0]
TAUS = [0.25, 0.1, 0.05, 0.02, 0.01]
TAU_A = 0.25
LAM = 0.8
M0 = 1.0

FIELDS = ["line", "method", "tau", "beta", "status", "residual",
          "resRecheck", "nIter", "nFail", "branch", "M", "q", "chi", "e0",
          "accuracy", "Dplus2", "Dminus2", "kappa"]


def res_of(F, x):
    """Single residual normalization used everywhere (matches the production
    solvers): ||F(x) - x|| / (1 + ||x||)."""
    return float(np.linalg.norm(F - x) / (1.0 + np.linalg.norm(x)))


def branch_of(M, q):
    """trivial / nontrivial / undetermined branch label."""
    if not (np.isfinite(M) and np.isfinite(q)):
        return "undetermined"
    if q > 10.0 or abs(M) < 0.005:
        return "trivial"
    return "nontrivial"


def solve_tau(line, tau, n_samples=8192, seed=0, warm=None, tol=2e-4):
    """Zero-T tau-model fixed point: production GH-8 solver (final-state
    protocol) + scipy-root refinement on the SAME deterministic map.  The
    returned obs carries status / n_fail / e0 / res_recheck, all from one
    final-state map call; residual = resRecheck = res_of."""
    solver_kw = dict(m=M0, delta=line["delta"], alpha=line["alpha"],
                     dF=line["dF"], lam=LAM, tau=tau, seed=seed,
                     n_samples=n_samples, use_gh=True, n_gh=8)
    best = None
    starts = []
    if warm is not None and np.all(np.isfinite(warm)):
        starts.append(np.asarray(warm, float))
    starts += [np.array([1.5, 2.5, 1.0 / LAM]),
               np.array([2.0, 4.5, 0.6 / LAM])]
    for x0 in starts:
        s = ZeroTTauSolver(**solver_kw)
        x, conv, it, res, obs = s.solve(x0=x0, max_iter=200, tol=tol)
        if best is None or (np.isfinite(res) and res < best[3]):
            best = (x, conv, it, res, obs)
        if conv and branch_of(x[0], x[1]) == "nontrivial":
            break
    # scipy-root refinement on the SAME GH-8 map (deterministic)
    s = ZeroTTauSolver(**solver_kw)
    x0r = np.asarray(best[0], float) if best is not None \
        and np.all(np.isfinite(best[0])) else np.array([1.5, 2.5, 1.0 / LAM])

    def G(xv):
        F, obsr = s.saddle_map(np.asarray(xv, float))
        return F - np.asarray(xv, float)

    sol = root(G, x0r, method="hybr", options={"maxfev": 100, "xtol": 1e-12})
    if sol.success:
        F, obsr = s.saddle_map(sol.x)
        res_root = res_of(F, sol.x)
        if np.isfinite(res_root) and obsr.get("n_fail", 1) == 0 \
                and res_root <= max(tol, 1e-8) \
                and (best is None or not best[1] or res_root < best[3]):
            best = (sol.x, res_root <= tol, 0, res_root,
                    dict(obsr, status="converged", res_recheck=res_root))
    return best


def solve_exact(line, n_samples=4096, seed=0, warm=None, tol=1e-6):
    """Exact-ReLU zero-T saddle: production solver (short budget) + scipy
    root on the SAME seeded-MC map; all fields from the final-state call."""
    best = None
    starts = []
    if warm is not None and np.all(np.isfinite(warm)):
        starts.append(np.asarray(warm, float))
    starts += [np.array([1.5, 2.5, 1.0 / LAM])]
    for x0 in starts:
        s = ZeroTSolver(m=M0, delta=line["delta"], alpha=line["alpha"],
                        dF=line["dF"], lam=LAM, seed=seed, n_samples=n_samples)
        x, conv, it, res, obs = s.solve(x0=x0, max_iter=40, tol=tol)
        if best is None or (np.isfinite(res) and res < best[3]):
            best = (x, conv, it, res, obs)
        if conv and branch_of(x[0], x[1]) == "nontrivial":
            break
    # scipy-root refinement on the SAME seeded-MC map (deterministic)
    s = ZeroTSolver(m=M0, delta=line["delta"], alpha=line["alpha"],
                    dF=line["dF"], lam=LAM, seed=seed, n_samples=n_samples)
    x0r = np.asarray(best[0], float) if best is not None \
        and np.all(np.isfinite(best[0])) else np.array([1.5, 2.5, 1.0 / LAM])

    def G(xv):
        F, obsr = s.saddle_map(np.asarray(xv, float))
        return F - np.asarray(xv, float)

    sol = root(G, x0r, method="hybr", options={"maxfev": 100, "xtol": 1e-12})
    if sol.success:
        F, obsr = s.saddle_map(sol.x)
        res_root = res_of(F, sol.x)
        if np.isfinite(res_root) and obsr.get("n_fail", 1) == 0 \
                and res_root <= max(tol, 1e-8) \
                and (best is None or not best[1] or res_root < best[3]):
            best = (sol.x, res_root <= tol, 0, res_root,
                    dict(obsr, status="converged", res_recheck=res_root))
    return best


def row_zeroT(line, method, tau, x, conv, it, res, obs):
    """Zero-T row: every derived field from the single final state x.
    Non-converged rows keep M/q/chi (the final iterate) but blank the
    derived observables (NaN) — no value from a non-saddle state."""
    M, q, chi = x
    status = obs.get("status", "converged" if conv else "failed")
    if status == "converged" and np.all(np.isfinite(x)):
        ob = observables(M, q, chi, M0, line["delta"], line["dF"],
                         line["alpha"], LAM)
        e0 = obs.get("e0", np.nan)
    else:
        ob = dict(accuracy=np.nan, Dplus2=np.nan, Dminus2=np.nan,
                  kappa=np.nan)
        e0 = np.nan
    return dict(line=line["name"], method=method, tau=tau, beta=np.inf,
                status=status,
                residual=res, resRecheck=obs.get("res_recheck", np.nan),
                nIter=it, nFail=obs.get("n_fail", 0),
                branch=branch_of(M, q), M=M, q=q, chi=chi,
                e0=e0,
                accuracy=ob["accuracy"], Dplus2=ob["Dplus2"],
                Dminus2=ob["Dminus2"], kappa=ob["kappa"])


def row_finite(line, tau, beta, x, conv, it, res):
    """Finite-beta row: residual/resRecheck recomputed at the SAME final
    state by a fresh map call; test-field observables use the self-overlap
    q_d (finite_beta_observables), NOT the zero-T q."""
    M, qd, q = x
    chi = beta * (qd - q) if np.isfinite(qd - q) and qd >= q else np.nan
    s = fb.FiniteBetaSolver(m=M0, delta=line["delta"], alpha=line["alpha"],
                            dF=line["dF"], lam=LAM, beta=beta, tau=tau,
                            n_v=7, n_u=6)
    F2, st2 = s.saddle_map(np.asarray(x, float))
    if np.all(np.isfinite(F2)):
        res2 = res_of(F2, x)
        status = "converged" if res2 <= 2e-4 else "failed"
    else:
        res2 = np.inf
        status = "failed"
    ob = fb.finite_beta_observables(M, qd, q, M0, line["delta"], line["dF"],
                                    line["alpha"], LAM, beta)
    return dict(line=line["name"], method="finite_beta", tau=tau, beta=beta,
                status=status, residual=res2, resRecheck=res2,
                nIter=it, nFail=0, branch=branch_of(M, q),
                M=M, q=q, chi=chi, e0=np.nan,
                accuracy=ob["accuracy"], Dplus2=ob["Dplus2"],
                Dminus2=ob["Dminus2"], kappa=ob["kappa"])


def main():
    # ---------------- step a: beta -> infinity at fixed tau ----------------
    beta_rows = []
    for line in LINES:
        x0t, convt, itt, rest, obst = solve_tau(line, TAU_A)
        Mzt, qzt, chizt = x0t
        print(f"[{line['name']}] zero-T tau={TAU_A} reference: {x0t} "
              f"conv={convt} status={obst.get('status')} res={rest:.2e}")
        beta_rows.append(row_zeroT(line, "zeroT_tau", TAU_A, x0t, convt,
                                   itt, rest, obst))
        for beta in BETAS:
            t0 = time.time()
            s = fb.FiniteBetaSolver(m=M0, delta=line["delta"],
                                    alpha=line["alpha"], dF=line["dF"],
                                    lam=LAM, beta=beta, tau=TAU_A,
                                    n_v=7, n_u=6)
            # finite-beta variables are (M, qd, q): warm start with qd > q
            x0fb = np.array([Mzt, qzt + chizt / beta, qzt])
            x, conv, it, res, obs = s.solve(x0=x0fb, max_iter=400, tol=1e-11)
            beta_rows.append(row_finite(line, TAU_A, beta, x, conv, it, res))
            # converted (M, q, chi) for the comparison printout only
            xc = np.array([x[0], x[2], beta * (x[1] - x[2])]) \
                if np.all(np.isfinite(x)) else x
            print(f"  beta={beta}: (M,q,chi)={np.round(xc,4)} conv={conv} "
                  f"res={beta_rows[-1]['residual']:.2e} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    with open(OUT_BETA, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(beta_rows)
    print(f"wrote {OUT_BETA}")

    # ---------------- step b: tau -> 0 --------------------------------------
    tau_rows = []
    for line in LINES:
        warm = None
        for tau in TAUS:
            t0 = time.time()
            x, conv, it, res, obs = solve_tau(line, tau, warm=warm)
            tau_rows.append(row_zeroT(line, "zeroT_tau", tau, x, conv, it,
                                      res, obs))
            print(f"[{line['name']}] tau={tau}: {x} conv={conv} "
                  f"status={obs.get('status')} res={res:.2e} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            if np.all(np.isfinite(x)):
                warm = x
        # exact-ReLU reference: production solve + root on the SAME map
        t0 = time.time()
        if warm is not None and np.all(np.isfinite(warm)):
            xe, conve, ite, rese, obse = solve_exact(line, warm=warm)
        else:
            xe, conve, ite, rese, obse = (np.full(3, np.nan), False, 0,
                                          np.inf, dict(status="no_warm_start"))
        tau_rows.append(row_zeroT(line, "zeroT_exact", 0.0, xe, conve, ite,
                                  rese, obse))
        print(f"[{line['name']}] exact: {xe} conv={conve} "
              f"status={obse.get('status')} res={rese:.2e} "
              f"({time.time()-t0:.0f}s)", flush=True)

    with open(OUT_TAU, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(tau_rows)
    print(f"wrote {OUT_TAU}")


if __name__ == "__main__":
    main()
