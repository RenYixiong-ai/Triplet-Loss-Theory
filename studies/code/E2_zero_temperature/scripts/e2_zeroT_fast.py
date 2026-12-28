"""e2_zeroT_fast.py -- Newton-polished zero-T solves for the hard points.

Motivation
----------
The production fixed-point sweep converges in 15-20 map evaluations when the
start is good, but on the transition/high-alpha points it can hit the 200-iteration
cap (each evaluation at Sobol 32768 costs ~7 s -> >20 min).  The same map is smooth
in x for a frozen node set (the project measured |dF|/delta constant to 1e-10),
so a damped Newton method on G(x) = F(x) - x with a finite-difference Jacobian
converges in a handful of iterations once the fixed-point sweep has entered the
basin.

Protocol
--------
  1. fixed-point warm-up: the documented damped/Anderson sweep, up to --fp-iters
     iterations (default 40), starting from the best available start;
  2. Newton: damped Newton on G with FD Jacobian (eps = 1e-6 max(1,|x|)),
     backtracking line search on ||G||, up to --newton-iters (default 12);
  3. acceptance: residual recomputed by a FRESH map call at the final state
     must be <= 1e-10, state physical (q > M^2, chi > 0), and n_fail == 0.

This keeps the production node set and acceptance gate; only the outer
iteration scheme changes.  Each row records solver_mode="fp+newton" and the
number of map evaluations, so the costing is auditable.

Usage
-----
  python scripts/e2_zeroT_fast.py --tag 2026-11-18_fast_test \
      --points "1.2 0.5 0.3; 1.2 1.0 0.3"
  python scripts/e2_zeroT_fast.py --chain --alpha 0.3 --Delta 0.5 \
      --dF 0.5 1.0 1.5 2.0 --tag 2026-11-18_fast_D0p5 --order ascending
  python scripts/e2_zeroT_fast.py --grid fig7 --shard 0 12 --tag 2026-11-18_fig7fast
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time

import numpy as np

import e2_io as IO
import e2_zeroT_scan as Z

sys.path.insert(0, IO.COMMON)
from zt_core import ZeroTSolver, zeroT_observables     # noqa: E402
from zt_quad import make_nodes                         # noqa: E402

FIELDS = Z.FIELDS + ["solver_mode", "n_eval"]


def make_solver(alpha, delta, dF, quad, cfg):
    v, w = make_nodes(quad["kind"], int(quad["n"]), int(quad["seed"]))
    inner = cfg["solver"]["inner"]
    return ZeroTSolver(m=float(cfg["fixed"]["m"]), delta=delta, alpha=alpha,
                       dF=dF, lam=float(cfg["fixed"]["lambda"]),
                       tau=float(cfg["fixed"]["tau"]), v=v, w=w,
                       env_impl="fast", env_seed=int(inner["env_seed"]),
                       env_kw=dict(n_random=int(inner["n_random"]),
                                   max_newton=int(inner["max_newton"]),
                                   res_tol=float(inner["res_tol"]),
                                   curv_tol=float(inner["curv_tol"])))


def residual_of(solver, x):
    F, diag = solver.saddle_map(x)
    if not np.all(np.isfinite(F)):
        return math.inf, diag, None
    r = F - x
    return float(np.linalg.norm(r) / (1.0 + np.linalg.norm(x))), diag, F


def solve_fast(alpha, delta, dF, x0, quad, cfg, fp_iters, newton_iters, tol):
    """Warm-up sweep + damped Newton; returns (rec, diag, mode)."""
    solver = make_solver(alpha, delta, dF, quad, cfg)
    x = np.array(x0, dtype=float)
    # ---- 1) fixed-point warm-up (documented damping/Anderson schedule) ----
    rec0 = solver.solve(x0=x, max_iter=fp_iters, tol=tol, damping=1.0,
                        anderson=8, anderson_from=0.05, eta_floor=0.5)
    x = np.array(rec0["x"], dtype=float)
    best = dict(rec=rec0, res=rec0["residual"], x=x.copy())
    if rec0["converged"]:
        return rec0, solver.last_env or {}, "fp"
    # ---- 2) damped Newton on G(x) = F(x) - x ----
    for it in range(newton_iters):
        r0, diag, F0 = residual_of(solver, x)
        if not np.isfinite(r0):
            break
        G0 = F0 - x
        ng = float(np.linalg.norm(G0))
        if ng <= tol * (1.0 + np.linalg.norm(x)):
            break
        # FD Jacobian of G
        J = np.zeros((3, 3))
        eps = 1e-6 * np.maximum(1.0, np.abs(x))
        ok = True
        for j in range(3):
            xj = x.copy()
            xj[j] += eps[j]
            rj, _, Fj = residual_of(solver, xj)
            if not np.isfinite(rj):
                ok = False
                break
            J[:, j] = ((Fj - xj) - G0) / eps[j]
        if not ok:
            break
        try:
            dx = np.linalg.solve(J, -G0)
        except np.linalg.LinAlgError:
            break
        # backtracking on ||G|| (and on physical admissibility)
        step = 1.0
        improved = False
        for _ in range(8):
            xc = x + step * dx
            rc, dc, Fc = residual_of(solver, xc)
            if (np.isfinite(rc) and xc[1] > xc[0] ** 2 - 1e-12 and xc[2] > 0.0
                    and np.linalg.norm(Fc - xc) < ng):
                x = xc
                improved = True
                break
            step *= 0.5
        if not improved:
            break
        rc, dc, Fc = residual_of(solver, x)
        if rc <= tol:
            break
    # ---- 3) acceptance: fresh map call at the final state ----
    res, diag, F = residual_of(solver, x)
    M, q, chi = (float(t) for t in x)
    physical = bool(np.isfinite(res) and chi > 0.0 and q >= M * M - 1e-10 and q > 0.0)
    ok = bool(np.isfinite(res) and res <= tol and physical
              and (diag or {}).get("n_fail", 0) == 0)
    obs = dict(status=(diag or {}).get("status", "unknown"), n_eval=solver.n_eval,
               n_fail=(diag or {}).get("n_fail", 0),
               physical=physical, converged=ok)
    rec = dict(x=(M, q, chi), converged=ok, status=obs["status"], residual=float(res),
               n_iter=int(rec0.get("n_iter", 0)) + newton_iters, obs=obs)
    return rec, diag, "fp+newton"


def record_row(alpha, delta, dF, quad, cfg, rec, x0, label, mode, t0):
    obs = rec.get("obs") or {}
    M, q, chi = rec["x"]
    o = zeroT_observables(M, q, m=float(cfg["fixed"]["m"]), delta=delta)
    branch = ("undetermined" if not np.all(np.isfinite([M, q, chi])) or chi <= 0
              else ("trivial" if abs(M) < 1e-4 else "nontrivial"))
    return dict(stage="fast", alpha=alpha, Delta=delta, dF=dF,
                quad_kind=quad["kind"], quad_n=quad["n"], quad_seed=quad["seed"],
                init_id=0, init_label=label, x0_M=x0[0], x0_q=x0[1],
                x0_chi=x0[2], M=M, q=q, chi=chi, kappa=o["kappa"],
                Acc=o["Acc"], mu=o["mu"], nu=o["nu"], Dm2=o["Dm2"], Dp2=o["Dp2"],
                residual=rec["residual"], converged=int(rec["converged"]),
                status=obs.get("status", "unknown"), n_iter=rec.get("n_iter", np.nan),
                wall_s=time.time() - t0, branch=branch,
                solver_mode=mode, n_eval=obs.get("n_eval", np.nan))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--points", default=None,
                    help="';'-separated tuples 'Delta dF alpha'")
    ap.add_argument("--chain", action="store_true",
                    help="continuation mode: --alpha/--Delta/--dF list, ascending")
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--Delta", type=float, default=None)
    ap.add_argument("--dF", nargs="+", type=float, default=None)
    ap.add_argument("--grid", default=None, help="named grid from config")
    ap.add_argument("--certify", action="store_true",
                    help="run the configured certification points x independent node sets")
    ap.add_argument("--order", default="ascending", choices=["ascending", "descending"])
    ap.add_argument("--shard", nargs=2, type=int, default=None, metavar=("K", "N"))
    ap.add_argument("--max-starts", type=int, default=3,
                    help="max number of initial states tried per point")
    ap.add_argument("--fp-iters", type=int, default=40)
    ap.add_argument("--newton-iters", type=int, default=12)
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = IO.load_config(args.config)
    Z._REF, _ = Z.load_reference(cfg)
    prod = dict(cfg["quadrature"]["production"])

    # --- job list ---
    jobs = []   # (alpha, Delta, dF, quad)
    if args.certify:
        for (a, d, f) in cfg["grids"]["certify"]["points"]:
            for q in cfg["quadrature"]["certification"]:
                jobs.append([a, d, f, dict(q)])
    elif args.points:
        for a, d, f in Z.parse_points(args.points):
            jobs.append([a, d, f, prod])
    elif args.grid:
        g = cfg["grids"][args.grid]
        for D in g["Delta"]:
            for f in g["dF"]:
                jobs.append([float(g["alpha"]), float(D), float(f), prod])
    elif args.chain:
        dfs = sorted(args.dF, reverse=(args.order == "descending"))
        for f in dfs:
            jobs.append([args.alpha, args.Delta, float(f), prod])
    else:
        raise SystemExit("need --points / --grid / --chain")
    if args.shard:
        k, n = args.shard
        jobs = [j for i, j in enumerate(jobs) if i % n == k]
    print("[e2-fast] jobs=%d" % len(jobs), flush=True)

    tag_out = args.tag + ("_shard%dof%d" % tuple(args.shard) if args.shard else "")
    out_csv = IO.data_path(tag_out + ".csv")
    if os.path.exists(out_csv) and not args.force:
        raise SystemExit("refusing to overwrite " + out_csv)

    rows, prev, t_all = [], None, time.time()
    for alpha, delta, dF, quad in jobs:
        t0 = time.time()
        starts = []
        if args.chain and prev is not None:
            starts.append(("dF_continuation", prev))
        starts.extend(Z.initial_states(alpha, delta, dF, Z._REF))
        seen, uniq = set(), []
        for lbl, x in starts:
            k = tuple(round(float(t), 10) for t in x)
            if k in seen:
                continue
            seen.add(k)
            uniq.append((lbl, x))
        chosen = None
        for lbl, x0 in uniq[:args.max_starts]:
            try:
                rec, diag, mode = solve_fast(alpha, delta, dF, x0, quad, cfg,
                                             args.fp_iters, args.newton_iters,
                                             args.tol)
            except Exception as exc:
                rec, diag, mode = dict(x=(np.nan,) * 3, converged=False,
                                       status="EXC:%s" % str(exc)[:80],
                                       residual=np.inf, n_iter=0, obs={}), {}, "exc"
            row = record_row(alpha, delta, dF, quad, cfg, rec, x0, lbl, mode, t0)
            rows.append(row)
            if rec["converged"]:
                chosen = (x0, rec)
                break
        if chosen is not None:
            prev = tuple(float(v) for v in chosen[1]["x"])
        print("[e2-fast] D=%.2f dF=%.2f a=%.2f -> %s res=%.2e modes=%s (%.0fs)"
              % (delta, dF, alpha, rows[-1]["status"], rows[-1]["residual"],
                 rows[-1]["solver_mode"], rows[-1]["wall_s"]), flush=True)

    meta = dict(task="E2_zero_temperature",
                script="code/E2_zero_temperature/scripts/e2_zeroT_fast.py",
                created=IO.now_iso(), tag=tag_out, command=" ".join(sys.argv),
                shard=args.shard, grid=args.grid, chain=bool(args.chain),
                fp_iters=args.fp_iters, newton_iters=args.newton_iters,
                tol=args.tol, quadrature=prod, solver=cfg["solver"],
                environment=IO.env_info(), n_jobs=len(jobs), n_rows=len(rows),
                n_converged=int(sum(int(r["converged"]) for r in rows)),
                wall_s=time.time() - t_all)
    IO.write_csv(out_csv, FIELDS, rows, meta)
    IO.write_json(os.path.join(IO.run_dir(args.tag), tag_out + ".meta.json"), meta)
    print("[e2-fast] wrote %s rows=%d conv=%d wall=%.0fs"
          % (IO.rel(out_csv), len(rows), meta["n_converged"], meta["wall_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
