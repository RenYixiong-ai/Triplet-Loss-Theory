"""Branch-resolved AT classification map (coarse grid).

Per cell, run a small deterministic multistart at fixed (alpha, dF, Delta), dedupe
the converged RS fixed points, and evaluate lambda_AT on each.  Classification:
  robustly_stable    : all fixed points have lambda_AT > 0
  branch_dependent   : both signs occur across fixed points (the honest "undecided")
  robustly_unstable  : all fixed points have lambda_AT < 0
  not_converged      : no converged fixed point
This is the figure-level fix for the fragmented per-cell maps: the coexistence
region becomes its own category instead of speckling the stable/unstable areas.

Output: data/processed/E1_quadrature_convergence/<tag>/branch_map.csv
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
FIELDS = ["alpha", "dF", "Delta", "order", "n_fp", "n_pos", "n_neg",
          "lam_min", "lam_max", "classification", "max_residual", "seconds"]
STARTS = [(0.5, 1.2, 0.2), (0.3, 0.8, 0.10), (1.0, 1.5, 0.30),
          (0.05, 0.0625, 1e-8), (0.2, 0.5, 0.05)]
TOL = 1e-9
MAX_ITER = 400
CAP = 45.0
DEDUP = 2e-3


class _TO(Exception):
    pass


def _alarm(signum, frame):
    raise _TO()


def _solve(core, x0):
    try:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(int(CAP))
        o = core.solve(x0=x0, tol=TOL, max_iter=MAX_ITER, multistart=False)
    except _TO:
        o = {"status": "timeout"}
    finally:
        signal.alarm(0)
    return o


def classify_cell(job):
    alpha, dFv, D, nv, nu = job
    t0 = time.time()
    p = ft_core.Params(m=1.0, beta=20.0, lam=0.8, tau=0.25,
                       alpha=alpha, dF=dFv, delta=D, n_v=nv, n_u=nu)
    core = ft_core.RSCore(p)
    fps = []
    res_max = 0.0
    for s0 in STARTS:
        o = _solve(core, s0)
        if o.get("status") != "converged":
            continue
        if not math.isfinite(o.get("lamAT", math.nan)):
            continue
        x = np.array([o["M"], o["q"], o["Q"]], float)
        if not np.all(np.isfinite(x)):
            continue
        res_max = max(res_max, float(o.get("residual", 0.0)))
        if any(np.linalg.norm(x - y) < DEDUP for y in fps):
            continue
        fps.append(x)
    n_fp = len(fps)
    if n_fp == 0:
        cls = "not_converged"
        lam_min = lam_max = math.nan
        n_pos = n_neg = 0
    else:
        lams = []
        for x in fps:
            st = core._energy_stats(float(x[0]), float(x[1]), float(x[2]))
            if st is None:
                continue
            A = float(st["A"])
            lams.append(A * A - alpha * D ** 4 * float(st["KAT"]))
        n_pos = sum(1 for v in lams if v > 0)
        n_neg = sum(1 for v in lams if v < 0)
        lam_min, lam_max = min(lams), max(lams)
        if n_pos > 0 and n_neg > 0:
            cls = "branch_dependent"
        elif n_neg == 0:
            cls = "robustly_stable"
        else:
            cls = "robustly_unstable"
    return dict(alpha=alpha, dF=dFv, Delta=D, order=f"GH{nv}x{nu}", n_fp=n_fp,
                n_pos=n_pos, n_neg=n_neg, lam_min=lam_min, lam_max=lam_max,
                classification=cls, max_residual=res_max,
                seconds=round(time.time() - t0, 1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", default="9,4")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--df-step", type=float, default=0.5)
    ap.add_argument("--alphas", default="0.3,0.6,0.9,1.2,1.5,1.8")
    ap.add_argument("--deltas", default="0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.35,1.5")
    args = ap.parse_args(argv)
    nv, nu = [int(x) for x in args.orders.split(",")]
    alphas = [float(x) for x in args.alphas.split(",")]
    deltas = [float(x) for x in args.deltas.split(",")]
    dFs = [round(k * args.df_step, 6) for k in range(int(round(4.5 / args.df_step)) + 1)]
    jobs = [(a, f, D, nv, nu) for a in alphas for f in dFs for D in deltas]
    t0 = time.time()
    print(f"[branch] {len(jobs)} cells GH{nv}x{nu}", flush=True)
    rows = []
    if args.workers <= 1:
        for j in jobs:
            rows.append(classify_cell(j))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for k, r in enumerate(ex.map(classify_cell, jobs), 1):
                rows.append(r)
                if k % 50 == 0:
                    print(f"[branch] {k}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r["alpha"], r["Delta"], r["dF"]))
    tag = args.tag or f"branch_map_GH{nv}x{nu}"
    outdir = DATA / tag
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "branch_map.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in FIELDS})
    counts = {}
    for r in rows:
        counts[r["classification"]] = counts.get(r["classification"], 0) + 1
    meta = dict(tag=tag, order=f"GH{nv}x{nu}", model=dict(m=1.0, beta=20.0,
                lam=0.8, tau=0.25), alphas=alphas, dFs=dFs, deltas=deltas,
                workers=args.workers, n_cells=len(rows), counts=counts,
                starts=STARTS, tol=TOL, max_iter=MAX_ITER, cap_s=CAP,
                dedup=DEDUP, wall_s=round(time.time() - t0, 1),
                host=os.uname().nodename, python=sys.version.split()[0],
                numpy=np.__version__, scipy=__import__("scipy").__version__)
    (outdir / "run.json").write_text(json.dumps(meta, indent=1))
    print(f"[branch] wrote {outdir/'branch_map.csv'} counts={counts} wall={meta['wall_s']}s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
