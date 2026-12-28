"""e3_m0_stability.py -- W1: linear stability of the M=0 branch (R1-M2 a1).

For each (alpha, dF) sweeps Delta and computes
  * the M=0 solution (q*, chi*) by pinning M=0 and solving the 2-D subsystem;
  * the alignment stability  lambda_align = dF_M/dM|_{M=0} from the envelope
    Hessian (see e3_lib.lambda_align_at_m0), with a finite-difference cross-check;
  * the zero-T energy e0 of the M=0 branch.

The threshold lambda_align = 1 (equivalently d^2 e0/dM^2 = 0) is the line above
which alignment appears spontaneously.

Usage:
  python scripts/e3_m0_stability.py --mode sweep --tag 2026-12-02_m0_stability --shard 0 N
  python scripts/e3_m0_stability.py --mode point --points "0.3 0.6 2.0" --tag smoke
  python scripts/e3_m0_stability.py --mode merge --tag 2026-12-02_m0_stability

Point syntax: "alpha Delta dF" (alpha first, matching the config grids).
"""
from __future__ import annotations

import argparse
import glob
import math
import sys
import time

import numpy as np

import e3_io as IO
import e3_lib as L

sys.path.insert(0, IO.COMMON)
from zt_quad import make_nodes, map_integrals  # noqa: E402

FIELDS = ["alpha", "Delta", "dF", "lambda_", "tau",
          "q", "chi", "e0", "termM_at_0", "lambda_align", "lambda_align_fd",
          "residual", "converged", "status", "n_iter", "wall_s"]


def run_point(alpha, delta, dF, lam, tau, quad, inner, outer, fd_eps=1e-4):
    t0 = time.time()
    v, w = make_nodes(quad["kind"], int(quad["n"]), int(quad["seed"]))
    env_kw = dict(n_random=int(inner["n_random"]),
                  max_newton=int(inner["max_newton"]),
                  res_tol=float(inner["res_tol"]),
                  curv_tol=float(inner["curv_tol"]))
    sol = L.solve_m0(alpha, delta, dF, lam, tau, v, w,
                     max_iter=int(outer["max_iter"]), tol=float(outer["tol"]),
                     damping=float(outer.get("damping", 0.7)),
                     env_seed=int(inner["env_seed"]), env_kw=env_kw)
    q, chi = sol["q"], sol["chi"]
    obs = sol.get("obs") or {}
    e0 = obs.get("e0", np.nan)
    termM0 = obs.get("termM", np.nan)
    lam_align = np.nan
    lam_align_fd = np.nan
    if sol["converged"]:
        la, env = L.lambda_align_at_m0(alpha, delta, dF, lam, tau, q, chi, v, w,
                                       env_seed=int(inner["env_seed"]), env_kw=env_kw)
        lam_align = float(la) if np.isfinite(la) else np.nan
        # finite-difference cross-check: termM(M=eps) / eps at the SAME (q,chi)
        try:
            tm, _, _, info = map_integrals(v, w, fd_eps, q, chi, dF, delta,
                                           m=1.0, tau=tau, seed=int(inner["env_seed"]),
                                           env="fast", **env_kw)
            if np.isfinite(tm):
                lam_align_fd = float(-alpha * 1.0 * chi * tm / fd_eps)
        except Exception:
            lam_align_fd = np.nan
    return dict(alpha=alpha, Delta=delta, dF=dF, lambda_=lam, tau=tau,
                q=q, chi=chi, e0=e0, termM_at_0=termM0,
                lambda_align=lam_align, lambda_align_fd=lam_align_fd,
                residual=sol["residual"], converged=int(sol["converged"]),
                status=sol.get("status", "unknown"), n_iter=sol.get("n_iter", np.nan),
                wall_s=time.time() - t0)


def jobs_from_grid(cfg, grid):
    g = cfg["grids"][grid]
    lam = float(cfg["fixed"]["lambda"])
    tau = float(cfg["fixed"]["tau"])
    out = []
    for a in g["alpha"]:
        for d in g["dF"]:
            D = g["Delta_min"]
            while D <= g["Delta_max"] + 1e-9:
                out.append((float(a), float(D), float(d), lam, tau))
                D = round(D + g["Delta_step"], 6)
    return out


def parse_points(spec):
    out = []
    for chunk in spec.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        vals = [float(t) for t in chunk.replace(",", " ").split()]
        if len(vals) != 3:
            raise SystemExit("each point needs 'alpha Delta dF': " + chunk)
        out.append((vals[0], vals[1], vals[2]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["sweep", "point", "merge"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--points", default=None)
    ap.add_argument("--grid", default="m0_stability")
    ap.add_argument("--config", default="phase_diagram_v1.json")
    ap.add_argument("--shard", nargs=2, type=int, default=None, metavar=("K", "N"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = IO.load_config(args.config)
    if args.mode == "merge":
        files = sorted(glob.glob(IO.data_path(args.tag + "_shard*of*.csv")))
        if not files:
            raise SystemExit("no shard files for " + args.tag)
        hdr, rows, metas = None, [], []
        for f in files:
            m, rr = IO.read_csv(f)
            metas.append(m)
            if hdr is None and rr:
                hdr = list(rr[0].keys())
            rows.extend(rr)
        IO.write_csv(IO.data_path(args.tag + ".csv"), hdr, rows,
                     dict(task="E3_phase_diagram", script="e3_m0_stability.py --mode merge",
                          created=IO.now_iso(), tag=args.tag,
                          merged_from=[IO.rel(f) for f in files], n_rows=len(rows)))
        print("[e3-m0] merged %d files -> %s rows=%d" % (len(files), IO.rel(IO.data_path(args.tag + ".csv")), len(rows)))
        return 0

    lam = float(cfg["fixed"]["lambda"])
    tau = float(cfg["fixed"]["tau"])
    if args.mode == "sweep":
        jobs = jobs_from_grid(cfg, args.grid)
    else:
        jobs = [(a, d, f, lam, tau) for (a, d, f) in parse_points(args.points)]

    if args.shard:
        k, n = args.shard
        jobs = [j for i, j in enumerate(jobs) if i % n == k]
        print("[e3-m0] shard %d/%d -> %d jobs" % (k, n, len(jobs)), flush=True)

    tag_out = args.tag
    if args.shard:
        tag_out = "%s_shard%dof%d" % (args.tag, args.shard[0], args.shard[1])
    out_csv = IO.data_path(tag_out + ".csv")
    if not args.force and __import__("os").path.exists(out_csv):
        raise SystemExit("refusing to overwrite " + out_csv)

    quad = cfg["quadrature"]["production"]
    inner = cfg["solver"]["inner"]
    outer = cfg["solver"]
    rows = []
    for i, (a, d, f, lam_, tau_) in enumerate(jobs):
        rr = run_point(a, d, f, lam_, tau_, quad, inner, outer)
        rows.append(rr)
        print("[e3-m0] %d/%d alpha=%.2f Delta=%.3f dF=%.2f -> conv=%d res=%.2e la=%.4f (%.0fs)"
              % (i + 1, len(jobs), a, d, f, rr["converged"], rr["residual"],
                 rr["lambda_align"] or np.nan, rr["wall_s"]), flush=True)

    meta = dict(task="E3_phase_diagram", script="e3_m0_stability.py",
                created=IO.now_iso(), tag=tag_out, command=" ".join(sys.argv),
                shard=args.shard, fixed=cfg["fixed"], quadrature=quad, solver=cfg["solver"],
                n_jobs=len(jobs), n_rows=len(rows),
                n_converged=int(sum(r["converged"] for r in rows)),
                environment=IO.env_info(), git_commit=IO.git_commit())
    IO.write_csv(out_csv, FIELDS, rows, meta)
    IO.write_json(IO.data_path(tag_out + ".meta.json"), meta)
    print("[e3-m0] wrote %s rows=%d conv=%d" % (IO.rel(out_csv), len(rows), meta["n_converged"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
