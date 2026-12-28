"""e2_polish.py -- polish a provided near-solution to the zero-T saddle.

The four unresolved points (Delta=0.6 dF=1.0/1.1, Delta=0.5 dF=2.0, Delta=0.7
dF=1.5) sit where the damped fixed-point sweep crosses the chi-denominator
singularity and stalls.  This script starts from a GOOD initial state (a legacy
near-solution, a beta=20 continuation, or a solved neighbour) and polishes it
with (i) the documented damped/Anderson sweep, then (ii) a damped Newton on
G(x)=F(x)-x with a finite-difference Jacobian, and finally (iii) scipy's
hybr root finder as a last resort.  Acceptance is unchanged: a FRESH map call
at the final state must have residual <= 1e-10 and be physical.

Usage:
  python scripts/e2_polish.py --tag 2026-11-18_polish_D0p6dF1p0 \
      --alpha 0.3 --Delta 0.6 --dF 1.0 --x0 0.374740836368 0.248832237885 0.990553228557
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

import e2_io as IO

sys.path.insert(0, IO.COMMON)
from zt_core import ZeroTSolver, zeroT_observables   # noqa: E402
from zt_quad import make_nodes                         # noqa: E402

FIELDS = ["alpha", "Delta", "dF", "M", "q", "chi", "kappa", "Acc", "mu", "nu",
          "Dm2", "Dp2", "residual", "converged", "status", "solver_mode",
          "n_eval", "wall_s"]


def build(alpha, delta, dF, cfg):
    v, w = make_nodes("sobol", 32768, 20260921)
    inner = cfg["solver"]["inner"]
    return ZeroTSolver(m=1.0, delta=delta, alpha=alpha, dF=dF, lam=0.8, tau=0.25,
                       v=v, w=w, env_impl="fast", env_seed=int(inner["env_seed"]),
                       env_kw=dict(n_random=int(inner["n_random"]),
                                   max_newton=int(inner["max_newton"]),
                                   res_tol=float(inner["res_tol"]),
                                   curv_tol=float(inner["curv_tol"])))


def residual(solver, x):
    F, diag = solver.saddle_map(x)
    if not np.all(np.isfinite(F)):
        return math.inf, diag, None
    return float(np.linalg.norm(F - x) / (1.0 + np.linalg.norm(x))), diag, F


def polish(alpha, delta, dF, x0, cfg):
    t0 = time.time()
    solver = build(alpha, delta, dF, cfg)

    # 1) damped/Anderson sweep
    rec = solver.solve(x0=np.array(x0, float), max_iter=60, tol=1e-10,
                       damping=1.0, anderson=8, anderson_from=0.05, eta_floor=0.5)
    x = np.array(rec["x"], float)
    mode = "fp"
    if rec["converged"]:
        return finish(solver, x, mode, t0, cfg)

    # 2) damped Newton on G = F - x
    for _ in range(15):
        r0, diag, F0 = residual(solver, x)
        if not np.isfinite(r0):
            break
        G0 = F0 - x
        ng = float(np.linalg.norm(G0))
        if ng <= 1e-10 * (1.0 + np.linalg.norm(x)):
            break
        eps = 1e-6 * np.maximum(1.0, np.abs(x))
        J = np.zeros((3, 3)); ok = True
        for j in range(3):
            xj = x.copy(); xj[j] += eps[j]
            rj, _, Fj = residual(solver, xj)
            if not np.isfinite(rj):
                ok = False; break
            J[:, j] = ((Fj - xj) - G0) / eps[j]
        if not ok:
            break
        try:
            dx = np.linalg.solve(J, -G0)
        except np.linalg.LinAlgError:
            break
        improved = False
        for step in (1.0, 0.5, 0.25, 0.125):
            xc = x + step * dx
            rc, dc, Fc = residual(solver, xc)
            if (np.isfinite(rc) and xc[1] > xc[0] ** 2 - 1e-12 and xc[2] > 0
                    and np.linalg.norm(Fc - xc) < ng):
                x = xc; improved = True; break
        if not improved:
            break
        if residual(solver, x)[0] <= 1e-10:
            break
    mode = "fp+newton"
    if residual(solver, x)[0] <= 1e-10:
        return finish(solver, x, mode, t0, cfg)

    # 3) scipy hybr root on G(x) = F(x) - x
    try:
        from scipy.optimize import root as _root
        def G(z):
            F, d = residual(solver, np.asarray(z, float))
            return F - np.asarray(z, float)
        sol = _root(G, x, method="hybr", options={"maxfev": 80})
        if sol.success:
            x = np.asarray(sol.x, float)
            mode = "scipy-hybr"
    except Exception:
        pass

    return finish(solver, x, mode, t0, cfg)


def finish(solver, x, mode, t0, cfg):
    res, diag, _ = residual(solver, x)
    M, q, chi = (float(t) for t in x)
    physical = bool(np.isfinite(res) and chi > 0 and q >= M * M - 1e-10 and q > 0)
    ok = bool(np.isfinite(res) and res <= 1e-10 and physical
              and (diag or {}).get("n_fail", 0) == 0)
    o = zeroT_observables(M, q, m=1.0, delta=cfg["Delta"])
    return dict(alpha=cfg["alpha"], Delta=cfg["Delta"], dF=cfg["dF"],
                M=M, q=q, chi=chi, kappa=o["kappa"], Acc=o["Acc"], mu=o["mu"],
                nu=o["nu"], Dm2=o["Dm2"], Dp2=o["Dp2"], residual=float(res),
                converged=int(ok), status=(diag or {}).get("status", "unknown"),
                solver_mode=mode, n_eval=solver.n_eval, wall_s=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--Delta", type=float, required=True)
    ap.add_argument("--dF", type=float, required=True)
    ap.add_argument("--x0", nargs=3, type=float, required=True)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = IO.load_config(args.config)
    cfg["alpha"], cfg["Delta"], cfg["dF"] = args.alpha, args.Delta, args.dF
    out_csv = IO.data_path(args.tag + ".csv")
    if os.path.exists(out_csv) and not args.force:
        raise SystemExit("refusing to overwrite " + out_csv)
    row = polish(args.alpha, args.Delta, args.dF, tuple(args.x0), cfg)
    IO.write_csv(out_csv, FIELDS, [row],
                 dict(task="E2 polish", script="e2_polish.py", created=IO.now_iso(),
                      command=" ".join(sys.argv), x0=list(args.x0),
                      environment=IO.env_info()))
    print("[polish] D=%.2f dF=%.2f -> %s res=%.3e mode=%s acc=%.5f"
          % (args.Delta, args.dF, row["status"], row["residual"],
             row["solver_mode"], row["Acc"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
