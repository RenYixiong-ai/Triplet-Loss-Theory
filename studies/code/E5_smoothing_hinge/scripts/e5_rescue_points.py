"""e5_rescue_points.py -- targeted rescue for near-miss (point, tau) rows.

Some stages end with converged=0 but a finite state whose residual is already
small (e.g. 3.5e-5); the shard budget stopped before the final 1e-10 gate.
This script re-solves exactly those rows with a full budget (production solve
200 iterations + root polish 120 fev + re-solve 200) starting from the recorded
near-miss state, and appends the results to:

    data/processed/E5_smoothing_hinge/2026-11-19_rescue.csv

Usage:
  python scripts/e5_rescue_points.py \
      --points "0.6 0.1 0.02; 0.6 1.0 0.25" \
      --source-tag 2026-11-19_main   # reads the merged scan for the seed
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

import e5_io as IO
import e5_tau_scan as E5

sys.path.insert(0, IO.COMMON)
from zt_core import ZeroTSolver, zeroT_observables  # noqa: E402
from zt_quad import make_nodes                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", required=True,
                    help="';'-separated triples 'Delta dF tau' (tau=0 -> exact)")
    ap.add_argument("--source-tag", default="2026-11-19_main")
    ap.add_argument("--out-csv", default="2026-11-19_rescue.csv")
    ap.add_argument("--config", default="tau_scan_v1.json")
    args = ap.parse_args()

    cfg = IO.load_config(args.config)
    alpha = float(cfg["fixed"]["alpha"])
    prod = dict(cfg["quadrature"]["production"])
    out = IO.data_path(args.out_csv)

    seeds = {}
    src = IO.data_path(args.source_tag + ".csv")
    if os.path.exists(src):
        _, rows = IO.read_csv(src)
        # keep the SMALLEST-tau converged row per (Delta,dF) as the exact seed
        best_tau = {}
        for r in rows:
            if r.get("converged") != "1":
                continue
            k = (r.get("Delta"), r.get("dF"))
            t = float(r.get("tau") or 0)
            if k not in best_tau or t < best_tau[k][0]:
                x = (E5._f_or_nan(r.get("M")), E5._f_or_nan(r.get("q")),
                     E5._f_or_nan(r.get("chi")))
                if all(np.isfinite(v) for v in x):
                    best_tau[k] = (t, x)
        seeds = {k: v[1] for k, v in best_tau.items()}

    header = E5.FIELDS
    n_done = 0
    for chunk in args.points.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        D, f, tau = [float(t) for t in chunk.split()]
        is_exact = abs(tau) < 1e-12
        seed_key = ("%g" % D, "%g" % f)
        x0 = seeds.get(seed_key)
        print("[e5-rescue] (%.2f, %.2f, %.3f) exact=%s seed=%s" % (D, f, tau,
                                                                   is_exact,
                                                                   x0 is not None),
              flush=True)
        t0 = time.time()
        env_impl = "exact" if is_exact else "fast"
        solver = E5.make_solver(alpha, D, f, 0.0 if is_exact else tau, prod, cfg,
                                env_impl)
        inits = E5.initial_states(alpha, D, f, seed=x0)[:1]
        best = None
        for lbl, xx0 in inits:
            # polish FIRST: the recorded near-miss state is already close to the
            # fixed point, so a superlinear polish from it beats a long
            # fixed-point grind (measured: the plain iteration contracts only
            # ~10%/iteration at small tau).
            rec = None
            pz = E5.root_polish(solver, xx0, tol=1e-8, maxfev=120)
            if pz is not None and pz[2] > 0.0:
                rec = solver.solve(x0=pz, tol=1e-10, max_iter=200,
                                   damping=1.0, anderson=8,
                                   anderson_from=0.05, eta_floor=0.5)
            if rec is None or not rec["converged"]:
                rec = solver.solve(x0=xx0, tol=1e-10, max_iter=200,
                                   damping=1.0, anderson=8,
                                   anderson_from=0.05, eta_floor=0.5)
                if not rec["converged"] and np.all(np.isfinite(rec["x"])):
                    pz = E5.root_polish(solver, rec["x"], tol=1e-8, maxfev=120)
                    if pz is not None and pz[2] > 0.0:
                        rec = solver.solve(x0=pz, tol=1e-10, max_iter=200,
                                           damping=1.0, anderson=8,
                                           anderson_from=0.05, eta_floor=0.5)
            o = zeroT_observables(rec["x"][0], rec["x"][1], m=1.0, delta=D)
            row = dict(stage="rescue", alpha=alpha, Delta=D, dF=f, tau=tau,
                       quad_kind=prod["kind"], quad_n=prod["n"],
                       quad_seed=prod["seed"], init_id=0, init_label="rescue_seed",
                       x0_M=xx0[0], x0_q=xx0[1], x0_chi=xx0[2],
                       M=rec["x"][0], q=rec["x"][1], chi=rec["x"][2],
                       kappa=o["kappa"], Acc=o["Acc"], mu=o["mu"], nu=o["nu"],
                       Dm2=o["Dm2"], Dp2=o["Dp2"], e0=np.nan,
                       P_g_pos=np.nan, mean_sig=np.nan, P_absg_le_tau=np.nan,
                       dF0_bound_ratio=np.nan,
                       n_fail=rec["obs"].get("n_fail", np.nan),
                       fail_mass=rec["obs"].get("fail_mass", np.nan),
                       n_fallback=rec["obs"].get("n_fallback", np.nan),
                       flag_frac_sat=np.nan, flag_frac_int=np.nan,
                       flag_frac_bnd=np.nan, kkt_max=np.nan, n_cand_mean=np.nan,
                       anchor_ok="", anchor_dM=np.nan, anchor_dq=np.nan,
                       anchor_dAcc=np.nan,
                       residual=rec["residual"], converged=int(rec["converged"]),
                       status=rec["obs"].get("status", "unknown"),
                       n_iter=rec.get("n_iter", np.nan),
                       wall_s=time.time() - t0,
                       branch="trivial" if abs(rec["x"][0]) < 1e-4 else "nontrivial")
            print("  -> conv=%s res=%.2e x=(%.8f,%.8f,%.8f) Acc=%.8f"
                  % (rec["converged"], rec["residual"], rec["x"][0],
                     rec["x"][1], rec["x"][2], o["Acc"]), flush=True)
            IO.append_csv(out, header, [row])
            if rec["converged"]:
                break
        n_done += 1
    print("[e5-rescue] wrote/appended", IO.rel(out), "rows for", n_done, "points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
