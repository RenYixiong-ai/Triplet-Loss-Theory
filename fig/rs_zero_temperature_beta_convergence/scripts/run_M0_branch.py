"""Explicit M = 0 (paramagnetic) branch survey.

M = 0 is an exact invariant subspace of both maps (the v-integrand of
sum_i y_i H_i is odd under the joint reflection v -> -v, so the conjugate field
Mhat vanishes identically there).  The general restarts of the main scan reach
this branch only when it lies inside their basin of attraction, so it is solved
here deliberately: the 2-D (self-overlap, inter-replica overlap) problem is
solved at M = 0 with a root find on the SAME deterministic map, and the
residual is recomputed by a fresh full 3-D map call at the returned state.

This is a branch survey, not a thermodynamic statement: the zero-temperature
energy density e0 is reported for the M = 0 branch and for the nontrivial
branch (from data/zeroT_runs.csv) so that the two stationary points can be
compared on the energy rather than on the hit rate.

Usage (from the task directory):
    python scripts/run_M0_branch.py
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime

import numpy as np

import zt_common as Z

FIELDS = ["point_id", "kind", "beta", "branch", "M", "Qself", "qinter", "chi",
          "accuracy", "kappa", "e0", "res_final", "status", "iterations",
          "start_qself", "start_qinter", "wall_s"]


def _record(pid, kind, beta, M, qself, qinter, chi, res, extra, start):
    """Explicit state arguments: at zero T Q = q, so both overlaps carry the
    SAME value there and chi is the separate susceptibility parameter."""
    rec = dict(point_id=pid, kind=kind, beta=beta, branch="M=0",
               M=M, Qself=qself, qinter=qinter, chi=chi,
               accuracy=np.nan, kappa=np.nan, e0=np.nan, res_final=res,
               status="converged" if res <= Z.RES_TOL else "unconverged",
               iterations=extra.get("iterations", 0),
               start_qself=start[0], start_qinter=start[1], wall_s=extra.get("wall", np.nan))
    rec.update(extra.get("obs", {}))
    return rec


def solve_M0_finite(job):
    from scipy.optimize import root as scipy_root
    from rs_core import Params, RSCore
    import time

    t0 = time.time()
    beta = job["beta"]
    core = RSCore(Params(m=job["m"], beta=beta, lam=job["lam"], tau=job["tau"],
                         alpha=job["alpha"], dF=job["dF"], delta=job["delta"],
                         n_v=job["n_v"], n_u=job["n_u"]))
    start = np.array([job["qself0"], job["qinter0"]], dtype=float)

    def G(y):
        F, _ = core.rs_map(np.array([0.0, y[0], y[1]]))
        if F is None or not np.all(np.isfinite(F)):
            return np.array([1e6, 1e6])
        return F[1:] - y

    y = start.copy()
    for _ in range(400):                       # damped Picard safeguard
        F, _ = core.rs_map(np.array([0.0, y[0], y[1]]))
        if F is None or not np.all(np.isfinite(F)):
            break
        y = y + 0.5 * (F[1:] - y)
        if np.linalg.norm(F[1:] - y) < 1e-13:
            break
    sol = scipy_root(G, y, method="hybr", options={"maxfev": 400, "xtol": 1e-14})
    if sol.success and np.all(np.isfinite(sol.x)):
        y = np.asarray(sol.x, float)
    x3 = np.array([0.0, y[0], y[1]])
    res, _ = Z.recheck_finite(core, x3)
    obs = {}
    if res <= Z.RES_TOL:
        from rs_core import rs_observables
        ob = rs_observables(0.0, float(y[0]), job["m"], job["delta"])
        obs = dict(accuracy=ob["accuracy"], kappa=ob["kappa"])
    return _record(job["point_id"], "finite", beta, 0.0, float(y[0]), float(y[1]),
                   beta * (float(y[0]) - float(y[1])), res,
                   dict(wall=time.time() - t0, obs=obs), start)


def solve_M0_zeroT(job):
    from scipy.optimize import root as scipy_root
    from zero_T_tau import ZeroTTauSolver
    from zero_T_core import observables
    import time

    t0 = time.time()
    solver = ZeroTTauSolver(m=job["m"], delta=job["delta"], alpha=job["alpha"],
                            dF=job["dF"], lam=job["lam"], tau=job["tau"],
                            use_gh=True, n_gh=job["n_gh"])
    start = np.array([job["q0"], job["chi0"]], dtype=float)

    def G(y):
        F, _ = solver.saddle_map(np.array([0.0, y[0], y[1]]))
        if F is None or not np.all(np.isfinite(F)):
            return np.array([1e6, 1e6])
        return F[1:] - y

    y = start.copy()
    for _ in range(200):
        F, _ = solver.saddle_map(np.array([0.0, y[0], y[1]]))
        if F is None or not np.all(np.isfinite(F)):
            break
        y = y + 0.5 * (F[1:] - y)
    sol = scipy_root(G, y, method="hybr", options={"maxfev": 400, "xtol": 1e-14})
    if sol.success and np.all(np.isfinite(sol.x)) and sol.x[0] > 0 and sol.x[1] > 0:
        y = np.asarray(sol.x, float)
    x3 = np.array([0.0, y[0], y[1]])
    res, _F, obs_m = Z.recheck_zeroT(solver, x3)
    obs = {}
    if res <= Z.RES_TOL:
        ob = observables(0.0, float(y[0]), float(y[1]), job["m"], job["delta"],
                         job["dF"], job["alpha"], job["lam"])
        obs = dict(accuracy=ob["accuracy"], kappa=ob["kappa"],
                   e0=float(obs_m.get("e0", np.nan)))
    return _record(job["point_id"], "zeroT", float("inf"), 0.0, float(y[0]),
                   float(y[0]), float(y[1]), res,
                   dict(wall=time.time() - t0, obs=obs), start)


def main():
    ap = argparse.ArgumentParser(description="M = 0 branch survey")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--tag", default="M0_branch")
    args = ap.parse_args()
    cfg = Z.load_config(args.config)
    betas = [float(b) for b in cfg["betas"]]
    n_v = int(cfg["production_quadrature"]["n_v"])
    n_u = int(cfg["production_quadrature"]["n_u"])
    n_gh = int(cfg["production_zeroT"]["n_gh"])

    rows = []
    for pt in cfg["points"]:
        # seed the finite-beta starts from the zero-T M = 0 solution
        zt = solve_M0_zeroT(dict(point_id=pt["id"], delta=float(pt["delta"]),
                                 dF=float(pt["dF"]), alpha=float(cfg["fixed"]["alpha"]),
                                 m=float(cfg["fixed"]["m"]), lam=float(cfg["fixed"]["lam"]),
                                 tau=float(cfg["fixed"]["tau"]), n_gh=n_gh,
                                 q0=0.5555, chi0=1.4774))
        rows.append(zt)
        for beta in betas:
            rows.append(solve_M0_finite(dict(
                point_id=pt["id"], delta=float(pt["delta"]), dF=float(pt["dF"]),
                alpha=float(cfg["fixed"]["alpha"]), m=float(cfg["fixed"]["m"]),
                lam=float(cfg["fixed"]["lam"]), tau=float(cfg["fixed"]["tau"]),
                beta=beta, n_v=n_v, n_u=n_u,
                qself0=zt["Qself"] + zt["chi"] / beta, qinter0=zt["qinter"])))
    csv = Z.write_csv(Z.DATA / (args.tag + ".csv"), rows, FIELDS)
    meta = dict(script="scripts/run_M0_branch.py", command=" ".join(sys.argv),
                created=datetime.now().isoformat(timespec="seconds"),
                purpose="explicit M=0 branch survey; M=0 is an exact invariant "
                        "subspace of both maps and is not always reached by the "
                        "general restarts",
                quadrature=dict(n_v=n_v, n_u=n_u, n_gh=n_gh),
                n_rows=len(rows))
    Z.dump_json(meta, Z.DATA / (args.tag + ".meta.json"))
    Z.write_meta_md(Z.DATA / (args.tag + ".csv.meta.md"), meta,
                    title=f"Metadata for data/{args.tag}.csv")
    for r in rows:
        print(f"  {r['point_id']:5s} {r['kind']:6s} beta={r['beta']:<6g} "
              f"M={r['M']:.6f} qs={r['Qself']:.8f} qi={r['qinter']:.8f} "
              f"chi={r['chi']:.8f} e0={r['e0']:.6f} res={r['res_final']:.1e}")
    print("[M0] wrote", csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
