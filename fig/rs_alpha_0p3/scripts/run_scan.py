"""Grid scan of the RS saddle point over (dF, Delta) at fixed alpha.

Usage:
    python3 run_scan.py [config.json]

Continuation strategy: for each dF column we sweep Delta from low to high,
seeding each point with the previous Delta's solution.  This tracks the
nontrivial (M >= 0) branch from the easy low-noise regime through the
transition to the trivial (M = 0) phase.  Columns are parallelized.

Writes data/<tag>.npz and data/<tag>.csv into this directory's data/ folder.
All paths are resolved relative to this script, not the CWD.
"""

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from rs_solver import (gh_grid_3d, solve_point, observables,  # noqa: E402
                       solve_Mq0_brentq)

NL = chr(10)

_G = {}


def _init_worker(nv, nu):
    vn, vw = gh_grid_3d(nv)
    un, uw = gh_grid_3d(nu)
    _G["vn"] = vn
    _G["vw"] = vw
    _G["un"] = un
    _G["uw"] = uw


def _solve_column(args):
    """Solve one dF column with continuation in Delta (ascending)."""
    (dF, Delta_arr, params) = args
    m = params["m"]
    alpha = params["alpha"]
    beta = params["beta"]
    lam = params["lambda"]
    tau = params["tau"]
    damp = params["damp"]
    max_iter = params["max_iter"]
    tol = params["tol"]

    vn, vw, un, uw = _G["vn"], _G["vw"], _G["un"], _G["uw"]

    n = len(Delta_arr)
    M = np.zeros(n)
    Q = np.zeros(n)
    q = np.zeros(n)
    Acc = np.zeros(n)
    Dm2 = np.zeros(n)
    Dp2 = np.zeros(n)
    res = np.zeros(n)
    conv = np.zeros(n, dtype=bool)
    A = np.zeros(n)
    niter = np.zeros(n, dtype=int)

    prev = None
    for i, Delta in enumerate(Delta_arr):
        if prev is None:
            # low-noise start: single generic nontrivial init
            M0, Q0, q0 = (0.3, 0.8, 0.4)
        else:
            M0, Q0, q0 = prev
        sol = solve_point(m, Delta, alpha, beta, lam, tau, dF,
                          vn, vw, un, uw, M0, Q0, q0,
                          max_iter=max_iter, tol=tol, damp=damp,
                          method="picard")

        # fallback: root-find the M = q = 0 paramagnetic saddle directly
        if not sol["converged"]:
            sol = solve_Mq0_brentq(m, Delta, alpha, beta, lam, tau, dF,
                                   vn, vw, un, uw)

        obs = observables(m, Delta, sol["M"], sol["Q"])
        M[i] = sol["M"]
        Q[i] = sol["Q"]
        q[i] = sol["q"]
        A[i] = sol["A"]
        res[i] = sol["residual"]
        conv[i] = bool(sol["converged"])
        niter[i] = sol["n_iter"]
        if conv[i]:
            Acc[i] = obs["Acc"]
            Dm2[i] = obs["Dm2"]
            Dp2[i] = obs["Dp2"]
        else:
            # failed: leave observables undefined (masked in plot)
            Acc[i] = np.nan
            Dm2[i] = np.nan
            Dp2[i] = np.nan

        prev = (sol["M"], sol["Q"], sol["q"])

    nontriv = (np.abs(M) > 1e-2) & conv & (Q >= q - 1e-12)
    print(f"  [dF={dF:.3f}] done: nontrivial={int(nontriv.sum())}/{n} "
          f"maxiter={int(niter.max())}", flush=True)
    return {
        "dF": dF, "Delta": Delta_arr, "M": M, "Q": Q, "q": q, "A": A,
        "Acc": Acc, "Dm2": Dm2, "Dp2": Dp2, "residual": res,
        "converged": conv, "nontrivial": nontriv, "n_iter": niter,
    }


def main():
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        ROOT, "config", "config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)

    dF_arr = np.linspace(cfg["dF_min"], cfg["dF_max"], cfg["dF_n"])
    Delta_arr = np.linspace(cfg["Delta_min"], cfg["Delta_max"], cfg["Delta_n"])

    params = {k: cfg[k] for k in
              ("m", "alpha", "beta", "lambda", "tau", "damp", "max_iter", "tol")}

    tag = cfg.get("tag", "rs_alpha_0p3_scan")
    out_npz = os.path.join(ROOT, "data", tag + ".npz")
    out_csv = os.path.join(ROOT, "data", tag + ".csv")

    n_workers = cfg["n_workers"]
    tasks = [(dF, Delta_arr, params) for dF in dF_arr]

    t0 = time.time()
    if n_workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        with ctx.Pool(n_workers, initializer=_init_worker,
                      initargs=(cfg["quad_nv"], cfg["quad_nu"])) as pool:
            cols = pool.map(_solve_column, tasks, chunksize=1)
    else:
        _init_worker(cfg["quad_nv"], cfg["quad_nu"])
        cols = [_solve_column(t) for t in tasks]

    dt = time.time() - t0
    print(f"scan finished in {dt:.1f}s ({len(cols)} dF columns)", flush=True)

    nD = len(Delta_arr)
    ndF = len(dF_arr)
    fields = ["M", "Q", "q", "A", "Acc", "Dm2", "Dp2", "residual",
              "converged", "nontrivial", "n_iter"]
    grid = {}
    for f in fields:
        grid[f] = np.zeros((nD, ndF))
    for c in cols:
        j = int(np.argmin(np.abs(dF_arr - c["dF"])))
        for f in fields:
            grid[f][:, j] = c[f]

    np.savez_compressed(out_npz, dF=dF_arr, Delta=Delta_arr,
                        **grid, cfg=str(cfg))
    print(f"saved {out_npz}")

    lines = ["Delta,dF,M,Q,q,A,Acc,Dm2,Dp2,residual,converged,nontrivial,n_iter"]
    for i, Delta in enumerate(Delta_arr):
        for j, dF in enumerate(dF_arr):
            lines.append(
                f"{Delta:.6g},{dF:.6g},{grid['M'][i,j]:.8g},"
                f"{grid['Q'][i,j]:.8g},{grid['q'][i,j]:.8g},"
                f"{grid['A'][i,j]:.8g},{grid['Acc'][i,j]:.8g},"
                f"{grid['Dm2'][i,j]:.8g},{grid['Dp2'][i,j]:.8g},"
                f"{grid['residual'][i,j]:.3e},"
                f"{int(grid['converged'][i,j])},"
                f"{int(grid['nontrivial'][i,j])},"
                f"{int(grid['n_iter'][i,j])}"
            )
    with open(out_csv, "w") as fo:
        fo.write(NL.join(lines) + NL)
    print(f"saved {out_csv}")

    n_nt = int(grid["nontrivial"].astype(bool).sum())
    n_fail = int((grid["converged"].astype(bool) == False).sum())
    print(f"nontrivial points: {n_nt}/{nD*ndF}, "
          f"failed: {n_fail}, max residual: {grid['residual'].max():.3e}")


if __name__ == "__main__":
    main()
