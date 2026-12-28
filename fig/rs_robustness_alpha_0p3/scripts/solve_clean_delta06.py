"""Solve the unattacked (clean) RS training saddle section at Delta = 0.6.

Fixed: alpha=0.3, Delta=0.6, beta=20, tau=0.25, m=1, lambda=0.8.
Sweeps d_F in [0, 4.5] (91 points, step 0.05) with warm-start continuation and
reports the M >= 0 branch, the AT replicon eigenvalue, and the clean quantities
kappa_beta = m M / sqrt(Q), R_1 (absolute first weight moment) and gamma_1.

Solver: scripts/rs_core.py (Laplace-matched Gauss-Hermite; local copy, see its
header for the source SHA-256 and the Q <-> q notation mapping).  In the output
we use the manuscript (main.tex Sec. 3.1) convention: Q = self-overlap,
q = inter-replica overlap.

Writes data/robustness_clean_delta0p6.npz / .csv and logs/solve_clean.log.
"""
from __future__ import annotations

import json
import math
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
CFG_PATH = os.path.join(ROOT, "config", "robustness.json")

FIXED = dict(m=1.0, beta=20.0, lam=0.8, tau=0.25, alpha=0.3, delta=0.6)


def first_abs_moment(M, Qself):
    """R_1 = E|w| for w ~ N(M, Q-M^2); limit R_1 -> |M| as Q -> M^2."""
    vw = Qself - M * M
    if vw < 1e-300:
        return abs(M)
    s = math.sqrt(vw)
    return math.sqrt(2.0 / math.pi) * s * math.exp(-M * M / (2.0 * vw))         + M * math.erf(M / (math.sqrt(2.0) * s))


def main():
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(CFG_PATH) as fh:
        cfg = json.load(fh)

    dF = np.round(np.linspace(cfg["dF_min"], cfg["dF_max"], cfg["dF_n"]), 8)
    nv = cfg["quad_nv"]
    nu = cfg["quad_nu"]
    tol = cfg["tol"]
    max_iter = cfg["max_iter"]

    # one line of 91 dF points (continuation along dF, ascending)
    lines = [[Params(**FIXED, dF=float(f), n_v=nv, n_u=nu) for f in dF]]

    print(f"[solve_clean] dF {dF.size} points, Delta=0.6, n_v={nv} n_u={nu}", flush=True)
    t0 = time.time()
    out = scan_lines(lines, tol=tol, max_iter=max_iter, n_v=nv, n_u=nu, workers=1)
    wall = time.time() - t0

    res = out[0]
    n = len(dF)
    M = np.full(n, np.nan)
    Q = np.full(n, np.nan)   # self-overlap (main.tex)
    q = np.full(n, np.nan)   # inter-replica (main.tex)
    A = np.full(n, np.nan)
    resi = np.full(n, np.nan)
    lamAT = np.full(n, np.nan)
    KAT = np.full(n, np.nan)
    n_iter = np.zeros(n, dtype=int)
    converged = np.zeros(n, dtype=bool)
    flipped = np.zeros(n, dtype=bool)
    branch = np.empty(n, dtype=object)
    for i, r in enumerate(res):
        branch[i] = r.get("status", "failed")
        if r.get("status") != "converged":
            continue
        M[i] = r["M"]
        Q[i] = r["q"]          # rs_core self-overlap -> main.tex Q
        q[i] = r["Q"]          # rs_core inter-replica -> main.tex q
        A[i] = r["A"]
        resi[i] = r["residual"]
        lamAT[i] = r.get("lamAT", np.nan)
        KAT[i] = r.get("KAT", np.nan)
        n_iter[i] = r.get("iterations", 0)
        converged[i] = True
        flipped[i] = bool(r.get("flipped", False))

    # clean quantities
    kappa = np.full(n, np.nan)
    R1 = np.full(n, np.nan)
    gamma1 = np.full(n, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(n):
            if not converged[i] or Q[i] <= 0:
                continue
            kappa[i] = FIXED["m"] * M[i] / math.sqrt(Q[i])
            R1[i] = first_abs_moment(M[i], Q[i])
            gamma1[i] = R1[i] / math.sqrt(Q[i])

    nconv = int(converged.sum())
    nnan = int(np.isnan(M).sum())

    cfg_out = dict(FIXED, n_v=nv, n_u=nu, tol=tol, max_iter=max_iter,
                   dF_grid=list(map(float, dF)),
                   source_rs_core_sha256=cfg.get("source_hash"))

    npz = os.path.join(DATA, "robustness_clean_delta0p6.npz")
    np.savez_compressed(npz, dF=dF, M=M, Q=Q, q=q, A=A, residual=resi,
                        lamAT=lamAT, KAT=KAT, kappa=kappa, R1=R1, gamma1=gamma1,
                        converged=converged, n_iter=n_iter, flipped=flipped,
                        branch=branch, cfg=json.dumps(cfg_out))

    hdr = "dF,M,Q,q,A,kappa,R1,gamma1,residual,lamAT,KAT,converged,n_iter,flipped,status"
    rows = [hdr]
    for i in range(n):
        rows.append(",".join([
            f"{dF[i]:.8g}", f"{M[i]:.9g}", f"{Q[i]:.9g}", f"{q[i]:.9g}",
            f"{A[i]:.9g}", f"{kappa[i]:.9g}", f"{R1[i]:.9g}", f"{gamma1[i]:.9g}",
            f"{resi[i]:.3e}", f"{lamAT[i]:.9g}", f"{KAT[i]:.9g}",
            f"{int(converged[i])}", f"{int(n_iter[i])}", f"{int(flipped[i])}",
            str(branch[i])]))
    csv = os.path.join(DATA, "robustness_clean_delta0p6.csv")
    with open(csv, "w") as fh:
        fh.write(chr(10).join(rows) + chr(10))

    log_lines = [
        f"# solve_clean_delta06.py  {datetime.now().isoformat(timespec='seconds')}",
        f"command: {' '.join(sys.argv)}",
        f"fixed: {FIXED}",
        f"grid: dF {cfg['dF_min']}:{cfg['dF_max']}:{cfg['dF_n']}  Delta=0.6",
        f"quadrature: matched Gauss-Hermite n_v={nv}, n_u={nu}  tol={tol}",
        f"wall: {wall:.1f}s  points: {n}  converged: {nconv}  NaN M: {nnan}",
        f"kappa range: {np.nanmin(kappa):.6g} .. {np.nanmax(kappa):.6g}",
        f"R1 range: {np.nanmin(R1):.6g} .. {np.nanmax(R1):.6g}",
        f"lamAT range: {np.nanmin(lamAT):.6g} .. {np.nanmax(lamAT):.6g}  (n<0: {int(np.nansum(lamAT < 0))})",
    ]
    with open(os.path.join(LOGS, "solve_clean.log"), "w") as fh:
        fh.write(chr(10).join(log_lines) + chr(10))

    print(f"[solve_clean] wrote {npz} and {csv} in {wall:.1f}s", flush=True)
    print(f"[solve_clean] converged {nconv}/{n}, NaN {nnan}", flush=True)
    print(f"[solve_clean] kappa {np.nanmin(kappa):.4g}..{np.nanmax(kappa):.4g}, "
          f"lamAT {np.nanmin(lamAT):.4g}..{np.nanmax(lamAT):.4g} (n<0={int(np.nansum(lamAT<0))})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
