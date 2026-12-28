"""Trace the finite-T AT line by continuation in Delta for each (alpha, dF).

Why: per-cell sign maps fragment because the primary-order solve can hop between
different RS fixed points from cell to cell.  Here the RS branch is continued in
Delta from the low-noise stable end (warm start only, small steps); along a
continuous branch lambda_AT(Delta) is a smooth function, so the stable region is
the set {Delta < Delta_AT(alpha,dF)} with a single crossing, located by bisection.

Output: data/processed/E1_quadrature_convergence/<tag>/at_line.csv
Fields: alpha,dF,order,status,delta_AT,lam_at,lam_below,lam_above,slope,
        n_solve,max_residual,seconds
status in {crossed, no_crossing_in_window, unstable_at_window_start, failed}.

Usage:
  python e1_trace_at_line.py --orders 9,4 --workers 48 --tag ...
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[2] / "common"))
import ft_core  # noqa: E402

DATA = ROOT / "data" / "processed" / "E1_quadrature_convergence"
FIELDS = ["alpha", "dF", "order", "status", "delta_AT", "lam_at", "lam_below",
          "lam_above", "slope", "n_solve", "max_residual", "seconds"]


class _TO(Exception):
    pass


def _alarm(signum, frame):
    raise _TO()


def _solve(core, x0, cap=120.0):
    try:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(int(cap))
        o = core.solve(x0=x0, tol=1e-10, max_iter=400, multistart=False)
    except _TO:
        o = {"status": "timeout", "M": float("nan"), "lamAT": float("nan"),
             "residual": float("nan"), "q": float("nan"), "Q": float("nan")}
    finally:
        signal.alarm(0)
    return o


def _fallback(core, around, cap=120.0):
    """Small multistart, keep the converged point closest to `around`."""
    best = None
    for x0 in (around, (0.3, 0.8, 0.1), (1.0, 1.5, 0.3), (0.5, 1.2, 0.2)):
        o = _solve(core, x0, cap)
        if o["status"] != "converged" or not math.isfinite(o.get("lamAT", math.nan)):
            continue
        x = np.array([o["M"], o["q"], o["Q"]], float)
        d = float(np.linalg.norm(x - np.asarray(around, float)))
        if best is None or d < best[0]:
            best = (d, o, x)
    return best


def trace_line(job):
    alpha, dFv, nv, nu, d0, d1, step, cap = job
    order = f"GH{nv}x{nu}"
    t0 = time.time()
    n_solve = 0
    res_max = 0.0
    deltas = [round(d0 + k * step, 6) for k in range(int(round((d1 - d0) / step)) + 1)]
    if deltas[-1] < d1 - 1e-12:
        deltas.append(d1)
    x0 = (0.5, 1.2, 0.2)
    solved = {}
    for D in deltas:
        p = ft_core.Params(m=1.0, beta=20.0, lam=0.8, tau=0.25,
                           alpha=alpha, dF=dFv, delta=D, n_v=nv, n_u=nu)
        core = ft_core.RSCore(p)
        o = _solve(core, x0, cap)
        n_solve += 1
        if o["status"] != "converged" or not math.isfinite(o["lamAT"]):
            fb = _fallback(core, x0, cap)
            n_solve += 4
            if fb is None:
                solved[D] = math.nan
                continue
            _, o, x = fb
        x0 = (o["M"], o["q"], o["Q"])
        solved[D] = float(o["lamAT"])
        if math.isfinite(o.get("residual", math.nan)):
            res_max = max(res_max, float(o["residual"]))
    # find first crossing
    status, dAT, lam_at = "no_crossing_in_window", math.nan, math.nan
    lam_below, lam_above, slope = math.nan, math.nan, math.nan
    Ds = [D for D in deltas if math.isfinite(solved.get(D, math.nan))]
    if not Ds:
        status = "failed"
    elif solved[Ds[0]] < 0:
        status = "unstable_at_window_start"
    else:
        for a, b in zip(Ds[:-1], Ds[1:]):
            if solved[a] > 0 and solved[b] <= 0:
                # bisection
                lo, hi = a, b
                xl = x0
                for _ in range(9):
                    mid = 0.5 * (lo + hi)
                    p = ft_core.Params(m=1.0, beta=20.0, lam=0.8, tau=0.25,
                                       alpha=alpha, dF=dFv, delta=mid, n_v=nv, n_u=nu)
                    core = ft_core.RSCore(p)
                    o = _solve(core, xl, cap)
                    n_solve += 1
                    if o["status"] != "converged" or not math.isfinite(o["lamAT"]):
                        fb = _fallback(core, xl, cap)
                        n_solve += 4
                        if fb is None:
                            break
                        _, o, x = fb
                    xl = (o["M"], o["q"], o["Q"])
                    if o["lamAT"] > 0:
                        lo = mid
                    else:
                        hi = mid
                dAT = 0.5 * (lo + hi)
                status = "crossed"
                lam_at = solved[b]
                lam_below, lam_above = solved[a], solved[b]
                if math.isfinite(lam_below) and math.isfinite(lam_above):
                    slope = (lam_above - lam_below) / (b - a)
                break
    return dict(alpha=alpha, dF=dFv, order=order, status=status,
                delta_AT=dAT, lam_at=lam_at, lam_below=lam_below,
                lam_above=lam_above, slope=slope, n_solve=n_solve,
                max_residual=res_max, seconds=round(time.time() - t0, 1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", default="9,4")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--d0", type=float, default=0.10)
    ap.add_argument("--d1", type=float, default=1.50)
    ap.add_argument("--dstep", type=float, default=0.05)
    ap.add_argument("--df-step", type=float, default=0.10)
    ap.add_argument("--alphas", default="0.3,0.6,0.9,1.2,1.5,1.8")
    ap.add_argument("--cap", type=float, default=120.0)
    ap.add_argument("--write", type=int, default=1)
    args = ap.parse_args(argv)
    nv, nu = [int(x) for x in args.orders.split(",")]
    alphas = [float(x) for x in args.alphas.split(",")]
    dFs = [round(0.0 + k * args.df_step, 6)
           for k in range(int(round(4.5 / args.df_step)) + 1)]
    jobs = [(a, f, nv, nu, args.d0, args.d1, args.dstep, args.cap)
            for a in alphas for f in dFs]
    t0 = time.time()
    rows = []
    print(f"[trace] {len(jobs)} lines order=GH{nv}x{nu} dF-step={args.df_step}", flush=True)
    if args.workers <= 1:
        for j in jobs:
            rows.append(trace_line(j))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for k, r in enumerate(ex.map(trace_line, jobs), 1):
                rows.append(r)
                if k % 10 == 0:
                    print(f"[trace] {k}/{len(jobs)} ({time.time()-t0:.0f}s) "
                          f"last={r['alpha']},{r['dF']} {r['status']} "
                          f"Delta_AT={r['delta_AT']:.3f}", flush=True)
    rows.sort(key=lambda r: (r["alpha"], r["dF"]))
    tag = args.tag or f"at_line_GH{nv}x{nu}_df{args.df_step:g}"
    if args.write:
        outdir = DATA / tag
        outdir.mkdir(parents=True, exist_ok=True)
        with (outdir / "at_line.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in FIELDS})
        counts = {}
        for r in rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        meta = dict(tag=tag, order=f"GH{nv}x{nu}", model=dict(m=1.0, beta=20.0,
                    lam=0.8, tau=0.25), alphas=alphas, dF=dFs,
                    delta_window=[args.d0, args.d1], delta_step=args.dstep,
                    workers=args.workers, n_lines=len(rows),
                    status_counts=counts, wall_s=round(time.time() - t0, 1),
                    host=os.uname().nodename, python=sys.version.split()[0],
                    numpy=np.__version__, scipy=__import__("scipy").__version__,
                    protocol="Delta-ascending warm-start continuation at fixed "
                             "(alpha,dF); lambda_AT(Delta) zero located by bisection; "
                             "no per-cell multistart except local fallback")
        (outdir / "run.json").write_text(json.dumps(meta, indent=1))
        print(f"[trace] wrote {outdir/'at_line.csv'} counts={counts} "
              f"wall={meta['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
