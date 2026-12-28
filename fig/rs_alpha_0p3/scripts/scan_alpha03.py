"""Grid scan of the RS saddle over (dF, Delta) at fixed alpha = 0.3.

Continuation is along dF (ascending) for each Delta, so each row tracks the
learned branch from the low-margin easy regime through the transition to the
paramagnetic regime.  Sweeping Delta instead caused the fixed-point iteration to
snap between coexisting branches and produced discontinuous jumps in the phase
diagram.

Solver: scripts/rs_core.py (Laplace-matched Gauss-Hermite; local copy).  Output
uses the manuscript convention Q = self-overlap, q = inter-replica overlap.

Writes data/rs_alpha_0p3_scan_final.npz / .csv and logs/scan_alpha03.log.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
os.environ.setdefault("TMPDIR", os.path.join(ROOT, "tmp"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "tmp", "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(ROOT, "tmp", "cache"))

from rs_core import Params, scan_lines  # noqa: E402

DATA = os.path.join(ROOT, "data")
LOGS = os.path.join(ROOT, "logs")

FIXED = dict(m=1.0, beta=20.0, lam=0.8, tau=0.25, alpha=0.3)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-v", type=int, default=9)
    ap.add_argument("--n-u", type=int, default=4)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tol", type=float, default=1e-11)
    ap.add_argument("--max-iter", type=int, default=500)
    ap.add_argument("--dF-min", type=float, default=0.0)
    ap.add_argument("--dF-max", type=float, default=4.5)
    ap.add_argument("--dF-n", type=int, default=46)
    ap.add_argument("--Delta-min", type=float, default=0.1)
    ap.add_argument("--Delta-max", type=float, default=1.5)
    ap.add_argument("--Delta-n", type=int, default=29)
    ap.add_argument("--tag", default="rs_alpha_0p3_scan_final")
    args = ap.parse_args()

    os.makedirs(DATA, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)

    dF = np.round(np.linspace(args.dF_min, args.dF_max, args.dF_n), 8)
    Delta = np.round(np.linspace(args.Delta_min, args.Delta_max, args.Delta_n), 8)

    # one line per Delta, sweeping dF ascending (continuation along dF)
    lines = [
        [Params(**FIXED, dF=float(f), delta=float(d), n_v=args.n_v, n_u=args.n_u)
         for f in dF]
        for d in Delta
    ]

    ntot = sum(len(ln) for ln in lines)
    print(f"[scan_alpha03] dF {dF.size} x Delta {Delta.size} = {ntot} points, "
          f"n_v={args.n_v} n_u={args.n_u} workers={args.workers} (dF continuation)", flush=True)

    t0 = time.time()
    out = scan_lines(lines, tol=args.tol, max_iter=args.max_iter,
                     n_v=args.n_v, n_u=args.n_u, workers=args.workers)
    wall = time.time() - t0

    nD, ndF = Delta.size, dF.size
    fields = ["M", "Q", "q", "A", "Acc", "Dm2", "Dp2", "residual",
              "converged", "nontrivial", "n_iter", "lamAT", "KAT"]
    grid = {f: np.full((nD, ndF), np.nan) for f in fields}
    grid["status"] = np.empty((nD, ndF), dtype=object)
    for i, (ln, res) in enumerate(zip(lines, out)):   # i = Delta index
        for j, (p, r) in enumerate(zip(ln, res)):     # j = dF index
            if r is None or r.get("status") != "converged":
                grid["converged"][i, j] = 0.0
                grid["status"][i, j] = (r or {}).get("status", "failed")
                continue
            grid["M"][i, j] = r["M"]
            grid["Q"][i, j] = r["q"]          # self-overlap
            grid["q"][i, j] = r["Q"]          # inter-replica
            grid["A"][i, j] = r["A"]
            grid["Acc"][i, j] = r["accuracy"]
            grid["Dm2"][i, j] = r["Dminus2"]  # D_-^2
            grid["Dp2"][i, j] = r["Dplus2"]   # D_+^2
            grid["residual"][i, j] = r["residual"]
            grid["converged"][i, j] = 1.0
            grid["nontrivial"][i, j] = 1.0 if abs(r["M"]) > 1e-2 else 0.0
            grid["n_iter"][i, j] = r.get("iterations", 0)
            grid["lamAT"][i, j] = r.get("lamAT", np.nan)
            grid["KAT"][i, j] = r.get("KAT", np.nan)
            grid["status"][i, j] = "converged"

    nconv = int(np.nansum(grid["converged"]))
    nnan = int(np.isnan(grid["Acc"]).sum())

    cfg = dict(FIXED, n_v=args.n_v, n_u=args.n_u, tol=args.tol,
               max_iter=args.max_iter, workers=args.workers,
               continuation="dF ascending (one row per Delta)",
               dF_grid=list(map(float, dF)), Delta_grid=list(map(float, Delta)),
               cross_sections=[0.3, 0.6, 0.9])

    npz = os.path.join(DATA, args.tag + ".npz")
    np.savez_compressed(npz, dF=dF, Delta=Delta,
                        **{f: grid[f].astype(float) for f in fields if f != "status"},
                        status=grid["status"], cfg=json.dumps(cfg))

    hdr = "Delta,dF,M,Q,q,A,Acc,Dm2,Dp2,residual,converged,nontrivial,n_iter,lamAT,KAT,status"
    rows = [hdr]
    for j in range(nD):
        for i in range(ndF):
            rows.append(",".join([
                f"{Delta[j]:.8g}", f"{dF[i]:.8g}",
                f"{grid['M'][j,i]:.9g}", f"{grid['Q'][j,i]:.9g}", f"{grid['q'][j,i]:.9g}",
                f"{grid['A'][j,i]:.9g}", f"{grid['Acc'][j,i]:.9g}",
                f"{grid['Dm2'][j,i]:.9g}", f"{grid['Dp2'][j,i]:.9g}",
                f"{grid['residual'][j,i]:.3e}", f"{int(grid['converged'][j,i])}",
                f"{int(grid['nontrivial'][j,i])}", f"{int(grid['n_iter'][j,i])}",
                f"{grid['lamAT'][j,i]:.9g}", f"{grid['KAT'][j,i]:.9g}",
                str(grid['status'][j,i])]))
    csv = os.path.join(DATA, args.tag + ".csv")
    with open(csv, "w") as fh:
        fh.write(chr(10).join(rows) + chr(10))

    log_lines = [
        f"# scan_alpha03.py  {datetime.now().isoformat(timespec='seconds')}",
        f"command: {' '.join(sys.argv)}",
        f"fixed: {FIXED}",
        f"grid: dF {args.dF_min}:{args.dF_max}:{args.dF_n}  Delta {args.Delta_min}:{args.Delta_max}:{args.Delta_n}",
        f"quadrature: matched Gauss-Hermite n_v={args.n_v}, n_u={args.n_u}  tol={args.tol}",
        f"continuation: dF ascending (one row per Delta)",
        f"wall: {wall:.1f}s  points: {ntot}  converged: {nconv}  NaN Acc: {nnan}",
        f"lamAT range: {np.nanmin(grid['lamAT']):.6g} .. {np.nanmax(grid['lamAT']):.6g}  (n lamAT<0: {int(np.nansum(grid['lamAT'] < 0))})",
    ]
    with open(os.path.join(LOGS, "scan_alpha03.log"), "w") as fh:
        fh.write(chr(10).join(log_lines) + chr(10))

    print(f"[scan_alpha03] wrote {npz} and {csv} in {wall:.1f}s", flush=True)
    print(f"[scan_alpha03] converged {nconv}/{ntot}, NaN {nnan}, "
          f"lamAT n<0 = {int(np.nansum(grid['lamAT'] < 0))}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
