"""E1: trace the zero-temperature AT line by Delta-continuation for each (alpha, dF).

R1-M5(d) follow-up (2026-12-22): the per-cell zero-T map is coarse in Delta and
fragmented because cold multistart can pick different RS fixed points at
neighbouring cells.  Here, for every (alpha, dF) the zero-T saddle is continued
in Delta from the low-noise end (warm start only), so lambda_AT0(Delta) is a
single continuous branch; the zero crossing is located by bisection and reported
as Delta_AT0(dF).

Output (data/processed/E1_quadrature_convergence/<tag>/):
    zt_at_line.csv          one row per (alpha, dF): crossing / no-crossing / failed
    zt_at_line_profile.csv  lambda_AT0(Delta) along every traced line (diagnostics)

Node set: frozen scrambled Sobol 1024 (seed 0), the production quadrature of the
zero-T map.  Saddle tolerance 1e-7, per-solve wall-clock cap.

Usage:
    python scripts/e1_zt_trace_at_line.py --workers 64 --tag 2026-12-22_zt_at_line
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

_HERE = Path(__file__).resolve()
_SCRIPTS = _HERE.parent
_COMMON = _SCRIPTS.parents[1] / "common"          # studies/code/common
for p in (_COMMON, _SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import e1_zt_at as core                     # noqa: E402
from zt_core import ZeroTSolver             # noqa: E402

ROOT = _HERE.parents[3]                     # studies/
DATA_ROOT = ROOT / "data" / "processed" / "E1_quadrature_convergence"

NAN = float("nan")
MODEL = dict(m=1.0, lam=0.8, tau=0.25)
NODE = dict(kind="sobol", n=1024, seed=0)
ENV_KW = dict(n_random=20)
TOL = 1e-7
MAX_ITER = 400
D0, D1, DSTEP = 0.30, 1.00, 0.05
LINE_FIELDS = ["alpha", "dF", "status", "delta_AT0", "lam_lo", "lam_hi",
               "slope", "n_solve", "max_residual", "seconds"]
PROFILE_FIELDS = ["alpha", "dF", "Delta", "status", "lamAT0", "M", "q", "chi",
                  "residual", "n_iter"]


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def _solve(delta, alpha, dF, x0, v, w, cap=240.0):
    """One zero-T saddle solve at fixed (alpha,dF,Delta); warm x0 then fallbacks."""
    s = ZeroTSolver(m=MODEL["m"], delta=delta, alpha=alpha, dF=dF,
                    lam=MODEL["lam"], tau=MODEL["tau"], v=v, w=w,
                    env_seed=0, env_kw=ENV_KW)
    try:
        if cap:
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(int(cap))
        r = s.solve(x0=np.array(x0, dtype=float), max_iter=MAX_ITER, tol=TOL,
                    damping=1.0)
    except _Timeout:
        r = dict(converged=False, residual=math.inf, x=(NAN, NAN, NAN),
                 n_iter=0, status="timeout")
    finally:
        if cap:
            signal.alarm(0)
    if r["converged"]:
        return r
    # damping 0.5 retry
    try:
        if cap:
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(int(cap))
        r2 = s.solve(x0=np.array(x0, dtype=float), max_iter=MAX_ITER, tol=TOL,
                     damping=0.5)
    except _Timeout:
        r2 = dict(converged=False, residual=math.inf, x=(NAN, NAN, NAN),
                  n_iter=0, status="timeout")
    finally:
        if cap:
            signal.alarm(0)
    if r2["converged"] and (not r["converged"] or r2["residual"] < r["residual"]):
        r = r2
    if r["converged"]:
        return r
    # cold multistart fallback
    for st in ((1.5, 2.5, 1.0 / MODEL["lam"]), (0.5, 1.2, 0.2), (1.2, 1.6, 0.4)):
        try:
            if cap:
                signal.signal(signal.SIGALRM, _alarm)
                signal.alarm(int(cap))
            rr = s.solve(x0=np.array(st, dtype=float), max_iter=MAX_ITER, tol=TOL,
                         damping=1.0)
        except _Timeout:
            rr = dict(converged=False, residual=math.inf, x=(NAN, NAN, NAN),
                      n_iter=0, status="timeout")
        finally:
            if cap:
                signal.alarm(0)
        if rr["converged"] and (not r["converged"] or rr["residual"] < r["residual"]):
            r = rr
        if r["converged"]:
            break
    return r


def _lam0(M, q, chi, delta, alpha, dF, v, w):
    at = core.at_replicon0(M, q, chi, delta, alpha, dF, MODEL["tau"], v, w, seed=0)
    return at


def trace_line(job):
    alpha, dF = job
    v, w = core.make_nodes(NODE["kind"], NODE["n"], NODE["seed"])
    deltas = [round(D0 + DSTEP * k, 6)
              for k in range(int(round((D1 - D0) / DSTEP)) + 1)]
    x0 = (0.5, 1.2, 0.2)
    profile = []
    n_solve = 0
    res_max = 0.0
    status = "no_crossing_in_window"
    delta_AT0 = NAN
    lam_lo = lam_hi = slope = NAN
    prev_D = NAN
    prev_lam = NAN
    prev_x = None
    t0 = time.time()

    for D in deltas:
        r = _solve(D, alpha, dF, x0, v, w)
        n_solve += 1
        if not r["converged"] or not np.all(np.isfinite(r["x"])):
            profile.append(dict(alpha=alpha, dF=dF, Delta=D,
                                status="saddle_not_converged", lamAT0=NAN,
                                M=NAN, q=NAN, chi=NAN,
                                residual=float(r["residual"]), n_iter=int(r["n_iter"])))
            if D >= 1.0:
                status = ("crossed" if np.isfinite(delta_AT0)
                          else "no_crossing_before_nonconvergence")
                break
            x0 = (0.5, 1.2, 0.2)
            continue
        M, q, chi = r["x"]
        res_max = max(res_max, float(r["residual"]))
        at = _lam0(M, q, chi, D, alpha, dF, v, w)
        lam = float(at["lamAT0"]) if at["status"] == "ok" else NAN
        profile.append(dict(alpha=alpha, dF=dF, Delta=D, status=at["status"],
                            lamAT0=lam, M=float(M), q=float(q), chi=float(chi),
                            residual=float(r["residual"]), n_iter=int(r["n_iter"])))
        # branch continuity bookkeeping
        cur_x = (float(M), float(q), float(chi))
        if (np.isfinite(prev_lam) and np.isfinite(lam)
                and np.sign(lam) != np.sign(prev_lam) and prev_x is not None):
            lo, hi = prev_D, D
            llo, lhi = prev_lam, lam
            xl = np.array(prev_x, dtype=float)
            for _ in range(11):
                mid = 0.5 * (lo + hi)
                rr = _solve(mid, alpha, dF, xl, v, w)
                n_solve += 1
                if not rr["converged"] or not np.all(np.isfinite(rr["x"])):
                    break
                Mm, qm, chim = rr["x"]
                atm = _lam0(Mm, qm, chim, mid, alpha, dF, v, w)
                lamm = float(atm["lamAT0"]) if atm["status"] == "ok" else NAN
                res_max = max(res_max, float(rr["residual"]))
                if not np.isfinite(lamm):
                    break
                xl = np.array([Mm, qm, chim], dtype=float)
                if lamm > 0:
                    lo, llo = mid, lamm
                else:
                    hi, lhi = mid, lamm
            delta_AT0 = 0.5 * (lo + hi)
            lam_lo, lam_hi = llo, lhi
            slope = (lhi - llo) / (hi - lo) if hi > lo else NAN
            status = "crossed"
            break
        prev_D, prev_lam, prev_x = D, lam, cur_x
        if not np.isfinite(lam) and D >= 1.0:
            status = "no_crossing_before_nonconvergence"
            break
        x0 = cur_x

    return (dict(alpha=alpha, dF=dF, status=status, delta_AT0=delta_AT0,
                 lam_lo=lam_lo, lam_hi=lam_hi, slope=slope, n_solve=n_solve,
                 max_residual=res_max, seconds=round(time.time() - t0, 1)),
            profile)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--tag", default="2026-12-22_zt_at_line")
    ap.add_argument("--dF-step", type=float, default=0.25)
    ap.add_argument("--alphas", default="0.3,0.6,0.9,1.2,1.5,1.8")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    alphas = [float(x) for x in args.alphas.split(",")]
    dFs = [round(k * args.dF_step, 6)
           for k in range(int(round(4.5 / args.dF_step)) + 1)]
    jobs = [(a, f) for a in alphas for f in dFs]
    if args.limit:
        jobs = jobs[:args.limit]

    outdir = DATA_ROOT / args.tag
    if outdir.exists() and (outdir / "zt_at_line.csv").exists():
        raise SystemExit(f"refusing to overwrite {outdir}")
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[zt-line] {len(jobs)} lines, workers={args.workers}, tag={args.tag}",
          flush=True)
    t0 = time.time()
    summaries, profiles = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, (sm, prof) in enumerate(ex.map(trace_line, jobs), 1):
            summaries.append(sm)
            profiles.extend(prof)
            if k % 10 == 0 or k == len(jobs):
                print(f"[zt-line] {k}/{len(jobs)} ({time.time()-t0:.0f}s) "
                      f"last a={sm['alpha']},dF={sm['dF']} {sm['status']} "
                      f"dAT0={sm['delta_AT0']:.3f}", flush=True)
    summaries.sort(key=lambda r: (r["alpha"], r["dF"]))
    profiles.sort(key=lambda r: (r["alpha"], r["dF"], r["Delta"]))

    with (outdir / "zt_at_line.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LINE_FIELDS)
        w.writeheader()
        for r in summaries:
            w.writerow({k: r[k] for k in LINE_FIELDS})
    with (outdir / "zt_at_line_profile.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PROFILE_FIELDS)
        w.writeheader()
        for r in profiles:
            w.writerow({k: r.get(k, "") for k in PROFILE_FIELDS})

    counts = {}
    for r in summaries:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    meta = dict(package="E1_quadrature_convergence", check_id="R1-M5(d)",
                tag=args.tag, model=MODEL, node=NODE, env_kw=ENV_KW,
                tol=TOL, max_iter=MAX_ITER, delta_window=[D0, D1], dstep=DSTEP,
                alphas=alphas, dF=dFs, workers=args.workers, n_lines=len(jobs),
                status_counts=counts, wall_s=round(time.time() - t0, 1),
                host=os.uname().nodename, python=sys.version.split()[0],
                numpy=np.__version__, scipy=__import__("scipy").__version__,
                started=time.strftime("%Y-%m-%dT%H:%M:%S"),
                note=("warm-start Delta-continuation at fixed (alpha,dF); "
                      "lambda_AT0 zero located by bisection; frozen Sobol 1024."))
    (outdir / "run.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(f"[zt-line] wrote {outdir} counts={counts} wall={meta['wall_s']}s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
