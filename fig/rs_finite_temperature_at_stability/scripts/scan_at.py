"""Finite-temperature AT stability scan over (alpha, dF, Delta).

Solves the RS saddle point and computes the Almeida-Thouless replicon
eigenvalue lambda_AT = A^2 - alpha Delta^4 K_AT at every grid point for the
five constraint densities alpha = 0.3, 0.6, 0.9, 1.2, 1.5.

Continuation is along dF (ascending) for each (alpha, Delta) line, so every row
tracks the learned M >= 0 branch from the low-margin easy regime into the
transition / paramagnetic regime.  This is the same, traceable branch rule used
for the alpha = 0.3 production figure (fig/rs_alpha_0p3).

Solver: scripts/rs_core.py (Laplace-matched Gauss-Hermite; local copy, see its
provenance header).  Output data files use the manuscript convention
Q = self-overlap, q = inter-replica overlap.

Writes data/<tag>.npz / .csv and logs/scan_at.log under this directory.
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

FIXED = dict(m=1.0, beta=20.0, lam=0.8, tau=0.25)
ALPHAS = [0.3, 0.6, 0.9, 1.2, 1.5]


def parse_list(spec: str) -> list[float]:
    return [float(t) for t in spec.split(",") if t.strip() != ""]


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
    ap.add_argument("--alphas", default="0.3,0.6,0.9,1.2,1.5")
    ap.add_argument("--tag", default="rs_finite_temperature_at_stability_scan")
    args = ap.parse_args()

    os.makedirs(DATA, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)

    alphas = parse_list(args.alphas)
    dF = np.round(np.linspace(args.dF_min, args.dF_max, args.dF_n), 8)
    Delta = np.round(np.linspace(args.Delta_min, args.Delta_max, args.Delta_n), 8)

    # one line per (alpha, Delta), sweeping dF ascending (continuation along dF)
    lines = []
    for a in alphas:
        for d in Delta:
            lines.append(
                [Params(**FIXED, alpha=float(a), dF=float(f), delta=float(d),
                        n_v=args.n_v, n_u=args.n_u) for f in dF]
            )

    ntot = sum(len(ln) for ln in lines)
    print(f"[scan_at] alpha {alphas}  dF {dF.size} x Delta {Delta.size} = {ntot} points, "
          f"n_v={args.n_v} n_u={args.n_u} workers={args.workers} (dF continuation)",
          flush=True)

    t0 = time.time()
    out = scan_lines(lines, tol=args.tol, max_iter=args.max_iter,
                     n_v=args.n_v, n_u=args.n_u, workers=args.workers)
    wall = time.time() - t0

    nA, nD, ndF = len(alphas), Delta.size, dF.size
    fields = ["M", "Q", "q", "A", "residual", "converged", "nontrivial",
              "n_iter", "lamAT", "KAT", "Mh", "qh", "Qh"]
    grid = {f: np.full((nA, nD, ndF), np.nan) for f in fields}
    grid["status"] = np.empty((nA, nD, ndF), dtype=object)
    grid["branch"] = np.empty((nA, nD, ndF), dtype=object)
    grid["flipped"] = np.zeros((nA, nD, ndF), dtype=float)
    grid["seconds"] = np.zeros((nA, nD, ndF), dtype=float)

    k = 0
    for ia, a in enumerate(alphas):
        for jd, d in enumerate(Delta):
            res = out[k]
            k += 1
            for jf, (p, r) in enumerate(zip(lines[k - 1], res)):
                if r is None or r.get("status") != "converged":
                    grid["converged"][ia, jd, jf] = 0.0
                    grid["status"][ia, jd, jf] = (r or {}).get("status", "failed")
                    grid["branch"][ia, jd, jf] = (r or {}).get("branch", "")
                    continue
                grid["M"][ia, jd, jf] = r["M"]
                grid["Q"][ia, jd, jf] = r["q"]            # self-overlap (main.tex Q)
                grid["q"][ia, jd, jf] = r["Q"]            # inter-replica (main.tex q)
                grid["A"][ia, jd, jf] = r["A"]
                grid["Mh"][ia, jd, jf] = r.get("Mh", np.nan)
                grid["qh"][ia, jd, jf] = r.get("qh", np.nan)
                grid["Qh"][ia, jd, jf] = r.get("Qh", np.nan)
                grid["residual"][ia, jd, jf] = r["residual"]
                grid["converged"][ia, jd, jf] = 1.0
                grid["nontrivial"][ia, jd, jf] = 1.0 if abs(r["M"]) > 1e-2 else 0.0
                grid["n_iter"][ia, jd, jf] = r.get("iterations", 0)
                grid["lamAT"][ia, jd, jf] = r.get("lamAT", np.nan)
                grid["KAT"][ia, jd, jf] = r.get("KAT", np.nan)
                grid["status"][ia, jd, jf] = "converged"
                grid["branch"][ia, jd, jf] = r.get("branch", "")
                grid["flipped"][ia, jd, jf] = 1.0 if r.get("flipped") else 0.0
                grid["seconds"][ia, jd, jf] = r.get("seconds", np.nan)

    nconv = int(np.nansum(grid["converged"]))
    cfg = dict(FIXED, alphas=list(map(float, alphas)), n_v=args.n_v, n_u=args.n_u,
               tol=args.tol, max_iter=args.max_iter, workers=args.workers,
               continuation="dF ascending (one line per (alpha, Delta))",
               branch_rule="M >= 0 directed; multistart fallback only when trivial/failed",
               dF_grid=list(map(float, dF)), Delta_grid=list(map(float, Delta)))

    npz = os.path.join(DATA, args.tag + ".npz")
    np.savez_compressed(npz, alphas=np.asarray(alphas, float), dF=dF, Delta=Delta,
                        **{f: grid[f].astype(float) for f in fields if f != "status"},
                        status=grid["status"], branch=grid["branch"],
                        cfg=json.dumps(cfg))

    def fint(v):
        return "nan" if not np.isfinite(v) else f"{int(v)}"

    # per-point CSV (manuscript convention Q=self, q=inter)
    hdr = ("alpha,Delta,dF,M,Q,q,A,Mh,qh,Qh,residual,converged,nontrivial,"
           "n_iter,lamAT,KAT,status,branch,flipped,seconds")
    rows = [hdr]
    for ia, a in enumerate(alphas):
        for jd in range(nD):
            for jf in range(ndF):
                rows.append(",".join([
                    f"{a:.8g}", f"{Delta[jd]:.8g}", f"{dF[jf]:.8g}",
                    f"{grid['M'][ia,jd,jf]:.9g}", f"{grid['Q'][ia,jd,jf]:.9g}",
                    f"{grid['q'][ia,jd,jf]:.9g}", f"{grid['A'][ia,jd,jf]:.9g}",
                    f"{grid['Mh'][ia,jd,jf]:.9g}", f"{grid['qh'][ia,jd,jf]:.9g}",
                    f"{grid['Qh'][ia,jd,jf]:.9g}",
                    f"{grid['residual'][ia,jd,jf]:.3e}",
                    fint(grid['converged'][ia,jd,jf]),
                    fint(grid['nontrivial'][ia,jd,jf]),
                    fint(grid['n_iter'][ia,jd,jf]),
                    f"{grid['lamAT'][ia,jd,jf]:.9g}", f"{grid['KAT'][ia,jd,jf]:.9g}",
                    str(grid['status'][ia,jd,jf]), str(grid['branch'][ia,jd,jf]),
                    fint(grid['flipped'][ia,jd,jf]), f"{grid['seconds'][ia,jd,jf]:.4g}"]))
    with open(os.path.join(DATA, args.tag + ".csv"), "w") as fh:
        fh.write(chr(10).join(rows) + chr(10))

    log_lines = [
        f"# scan_at.py  {datetime.now().isoformat(timespec='seconds')}",
        f"command: {' '.join(sys.argv)}",
        f"fixed: {FIXED}  alphas: {alphas}",
        f"grid: dF {args.dF_min}:{args.dF_max}:{args.dF_n}  Delta {args.Delta_min}:{args.Delta_max}:{args.Delta_n}",
        f"quadrature: matched Gauss-Hermite n_v={args.n_v}, n_u={args.n_u}  tol={args.tol}",
        f"continuation: dF ascending (one line per (alpha, Delta))",
        f"wall: {wall:.1f}s  points: {ntot}  converged: {nconv}",
    ]
    for ia, a in enumerate(alphas):
        lam = grid["lamAT"][ia]
        cv = grid["converged"][ia] > 0.5
        lamc = lam[cv]
        log_lines.append(
            f"alpha={a:g}: converged {int(cv.sum())}/{cv.size}  "
            f"lamAT {np.nanmin(lamc):.6g}..{np.nanmax(lamc):.6g}  "
            f"n(lamAT<0)={int(np.nansum(lamc < 0))}  "
            f"res max={np.nanmax(grid['residual'][ia][cv]):.3e}")
    with open(os.path.join(LOGS, "scan_at.log"), "w") as fh:
        fh.write(chr(10).join(log_lines) + chr(10))

    print(f"[scan_at] wrote {npz} and .csv in {wall:.1f}s", flush=True)
    for ia, a in enumerate(alphas):
        cv = grid["converged"][ia] > 0.5
        lamc = grid["lamAT"][ia][cv]
        print(f"[scan_at] alpha={a:g} converged {int(cv.sum())}/{cv.size} "
              f"n(lamAT<0)={int(np.nansum(lamc < 0))} "
              f"lamAT range [{np.nanmin(lamc):.3g},{np.nanmax(lamc):.3g}]", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
