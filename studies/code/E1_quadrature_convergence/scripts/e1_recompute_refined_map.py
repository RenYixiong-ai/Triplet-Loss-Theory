"""Lead-side fast recomputation of the unstable-region AT map at a higher GH order.

Strategy: dF-ascending continuation per (alpha, Delta) line at a fixed higher
order (default (12,6)), with a hard per-point wall-clock cap.  This is much
cheaper than the cold-multistart+root protocol and is enough to ask whether the
fragmented production map survives at a higher order.

Output: data/processed/E1_quadrature_convergence/<tag>/{refined_map.csv,run.json}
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
FIELDS = ["alpha", "dF", "Delta", "order", "status", "M", "q", "Q", "chi",
          "A", "KAT", "lamAT", "A2", "term2", "needed", "residual",
          "n_iter", "seconds", "branch", "classification", "note"]


class _TO(Exception):
    pass


def _alarm(signum, frame):
    raise _TO()


def solve_line(job):
    alpha, Delta, dFs, nv, nu, tol, max_iter, cap = job
    out = []
    x0 = np.array([0.5, 1.2, 0.2])
    for dFv in dFs:
        p = ft_core.Params(m=1.0, beta=20.0, lam=0.8, tau=0.25,
                           alpha=alpha, dF=dFv, delta=Delta, n_v=nv, n_u=nu)
        core = ft_core.RSCore(p)
        t0 = time.time()
        try:
            if cap:
                signal.signal(signal.SIGALRM, _alarm)
                signal.alarm(cap)
            o = core.solve(x0=tuple(x0), tol=tol, max_iter=max_iter,
                           multistart=False)
        except _TO:
            o = dict(status="timeout", M=float("nan"), q=float("nan"),
                     Q=float("nan"), A=float("nan"), KAT=float("nan"),
                     lamAT=float("nan"), residual=float("nan"),
                     iterations=0, branch="")
        finally:
            if cap:
                signal.alarm(0)
        sec = time.time() - t0
        row = dict(alpha=alpha, dF=dFv, Delta=Delta,
                   order=f"GH{nv}x{nu}", status=o["status"],
                   M=o["M"], q=o["q"], Q=o["Q"], A=o["A"], KAT=o["KAT"],
                   lamAT=o["lamAT"], residual=o["residual"],
                   n_iter=o.get("iterations", 0), seconds=round(sec, 2),
                   branch=o.get("branch", ""), note="continuation_dF")
        if o["status"] == "converged" and np.all(np.isfinite([o["M"], o["q"], o["Q"]])):
            x0 = np.array([o["M"], o["q"], o["Q"]])
            A = float(o["A"])
            A2 = A ** 2
            term2 = alpha * Delta ** 4 * float(o["KAT"])
            need = abs(float(o["lamAT"])) / max(abs(A2), abs(term2), 1e-300)
            row.update(A2=A2, term2=term2, needed=need,
                       chi=Delta ** 2 * (o["q"] - o["Q"]))
            if need < 0.1:
                cls = "undecided_band"
            else:
                cls = "stable" if float(o["lamAT"]) > 0 else "unstable"
            row["classification"] = cls
        else:
            x0 = np.array([0.5, 1.2, 0.2])
            row["classification"] = "saddle_not_converged"
        out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="2026-12-02_finiteT_refined_map_12x6_lead")
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--order", default="12,6")
    ap.add_argument("--point-cap", type=int, default=150)
    args = ap.parse_args(argv)
    nv, nu = [int(x) for x in args.order.split(",")]

    alphas = [0.6, 0.9, 1.2, 1.5, 1.8]
    Ds = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5]
    dFs = [round(0.5 * k, 1) for k in range(10)]
    jobs = [(a, D, dFs, nv, nu, 1e-8, 200, args.point_cap)
            for a in alphas for D in Ds]
    t0 = time.time()
    rows = []
    if args.workers <= 1:
        for j in jobs:
            rows += solve_line(j)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for k, out in enumerate(ex.map(solve_line, jobs), 1):
                rows += out
                print(f"[line {k}/{len(jobs)}] {out[0]['alpha']} D={out[0]['Delta']} "
                      f"({time.time()-t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r["alpha"], r["Delta"], r["dF"]))
    tag = args.tag
    outdir = DATA / tag
    if outdir.exists() and (outdir / "refined_map.csv").exists():
        raise SystemExit(f"refuse to overwrite {outdir}")
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "refined_map.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    counts = {}
    for r in rows:
        counts[r["classification"]] = counts.get(r["classification"], 0) + 1
    meta = dict(tag=tag, order=f"GH{nv}x{nu}", beta=20.0, tau=0.25,
                alphas=alphas, Deltras=Ds, dFs=dFs, workers=args.workers,
                point_cap_s=args.point_cap, n_points=len(rows),
                classification_counts=counts, wall_s=round(time.time() - t0, 1),
                host=os.uname().nodename, python=sys.version.split()[0],
                numpy=np.__version__, scipy=__import__("scipy").__version__,
                protocol="dF-ascending warm continuation, no cold multistart; "
                         "needed=|lam|/max(A^2, term2); need<0.1 -> undecided_band",
                start=time.strftime("%Y-%m-%dT%H:%M:%S"))
    (outdir / "run.json").write_text(json.dumps(meta, indent=1))
    print(f"[done] {outdir/'refined_map.csv'}  counts={counts}  {meta['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
