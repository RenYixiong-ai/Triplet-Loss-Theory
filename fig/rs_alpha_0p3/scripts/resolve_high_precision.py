"""High-precision re-solve of the numerically unstable region (dF > 1, Delta > 0.8).

The (8,6) production quadrature is too coarse there for the sharply peaked
(beta = 20) Boltzmann factor, producing spurious large-Q fixed points.  This
script re-solves that region with a higher Gauss-Hermite order (n_v = 10,
n_u = 10) and a physical branch-selection rule:

  * the learned (M > 0) RS saddle is kept when the fixed-point map converges
    with positive RS stiffness A = 2 Qhat - qhat + beta lam > 0 and a physical
    self-overlap Q <= 2.5;
  * when the learned saddle is RS-unstable (A <= 0, i.e. the de Almeida-Thouless
    boundary is crossed) the M = q = 0 paramagnetic saddle is found by brentq;
  * a point with no accepted solution is left NaN (never interpolated).

The freshly re-evaluated normalized 3D residual at (n_v, n_u) = (12, 12) is
recorded in the "xres" field purely as an order-sensitivity diagnostic; it is
NOT used to reject solutions (the observable Acc = Phi(m M / (Delta sqrt(Q)))
is far more order-stable than the individual order parameters M, Q).

Usage:
    python3 resolve_high_precision.py
"""

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True

from rs_solver import (gh_grid_3d, rs_map, solve_point,  # noqa: E402
                       solve_Mq0_brentq, observables)

_G = {}


def _init_worker(nv, nu, nv2, nu2):
    _G["vn"], _G["vw"] = gh_grid_3d(nv)
    _G["un"], _G["uw"] = gh_grid_3d(nu)
    _G["vn2"], _G["vw2"] = gh_grid_3d(nv2)
    _G["un2"], _G["uw2"] = gh_grid_3d(nu2)


def cross_residual(Delta, dF, M, Q, q):
    out = rs_map(1.0, Delta, 0.3, 20.0, 0.8, 0.25, dF, M, Q, q,
                 _G["vn2"], _G["vw2"], _G["un2"], _G["uw2"])
    fs = np.array([out["M"], out["Q"], out["q"]])
    s = np.array([M, Q, q])
    return float(np.linalg.norm(fs - s) / (1.0 + np.linalg.norm(s)))


def solve_column(args):
    (dF, Delta_arr, params) = args
    m = params["m"]; alpha = params["alpha"]; beta = params["beta"]
    lam = params["lam"]; tau = params["tau"]; damp = params["damp"]

    vn, vw, un, uw = _G["vn"], _G["vw"], _G["un"], _G["uw"]

    n = len(Delta_arr)
    M = np.full(n, np.nan)
    Q = np.full(n, np.nan)
    q = np.full(n, np.nan)
    A = np.full(n, np.nan)
    Acc = np.full(n, np.nan)
    Dm2 = np.full(n, np.nan)
    Dp2 = np.full(n, np.nan)
    xres = np.full(n, np.nan)
    flag = np.full(n, -1, dtype=int)   # 0 = fixed point, 1 = brentq, -1 = fail

    prev = None
    for i, Delta in enumerate(Delta_arr):
        best = None
        # attempt 1: fixed-point iteration (continuation in Delta)
        init = prev if prev is not None else (0.3, 0.5, 0.2)
        sol = solve_point(m, Delta, alpha, beta, lam, tau, dF,
                          vn, vw, un, uw, init[0], init[1], init[2],
                          max_iter=800, tol=1e-10, damp=damp, method="picard",
                          break_on_A_leq0=True)
        if sol.get("converged") and sol.get("A", 0.0) > 0.0 and 0.0 <= sol["Q"] <= 2.5:
            best = (sol["M"], sol["Q"], sol["q"], sol["A"], 0)

        # attempt 2: M = q = 0 paramagnetic root
        if best is None:
            solb = solve_Mq0_brentq(m, Delta, alpha, beta, lam, tau, dF,
                                    vn, vw, un, uw)
            if solb.get("converged") and solb.get("A", 0.0) > 0.0 and 0.0 <= solb["Q"] <= 2.5:
                best = (0.0, solb["Q"], 0.0, solb["A"], 1)

        if best is not None:
            Mv, Qv, qv, Av, fv = best
            M[i], Q[i], q[i], A[i] = Mv, Qv, qv, Av
            flag[i] = fv
            xres[i] = cross_residual(Delta, dF, Mv, Qv, qv)
            obs = observables(m, Delta, Mv, Qv)
            Acc[i], Dm2[i], Dp2[i] = obs["Acc"], obs["Dm2"], obs["Dp2"]
            prev = (Mv, Qv, qv)
        else:
            prev = None

    print(f"  [dF={dF:.3f}] done: fixed-point={int((flag == 0).sum())}, "
          f"brentq={int((flag == 1).sum())}, fail={int((flag == -1).sum())}",
          flush=True)
    return {"dF": dF, "Delta": Delta_arr, "M": M, "Q": Q, "q": q, "A": A,
            "Acc": Acc, "Dm2": Dm2, "Dp2": Dp2, "xres": xres, "flag": flag}


def main():
    d = np.load(os.path.join(ROOT, "data", "rs_alpha_0p3_scan_combined.npz"))
    Delta = d["Delta"]
    dF = d["dF"]

    i_sel = Delta > 0.8
    j_sel = dF > 1.0
    Delta_sub = Delta[i_sel]
    dF_sub = dF[j_sel]

    params = dict(m=1.0, alpha=0.3, beta=20.0, lam=0.8, tau=0.25, damp=0.3)
    tasks = [(float(df), Delta_sub, params) for df in dF_sub]

    nv, nu = 10, 10          # solve order
    nv2, nu2 = 12, 12        # diagnostic cross-validation order

    t0 = time.time()
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    with ctx.Pool(12, initializer=_init_worker,
                  initargs=(nv, nu, nv2, nu2)) as pool:
        cols = pool.map(solve_column, tasks, chunksize=1)
    dt = time.time() - t0
    print(f"re-solve finished in {dt:.1f}s ({len(cols)} dF columns)")

    nD = len(Delta_sub); ndF = len(dF_sub)
    fields = ["M", "Q", "q", "A", "Acc", "Dm2", "Dp2", "xres", "flag"]
    sub = {f: np.zeros((nD, ndF)) for f in fields}
    for c in cols:
        j = int(np.argmin(np.abs(dF_sub - c["dF"])))
        for f in fields:
            sub[f][:, j] = c[f]

    out = os.path.join(ROOT, "data", "rs_alpha_0p3_scan_hiprec.npz")
    np.savez_compressed(out, Delta=Delta_sub, dF=dF_sub, **sub,
                        nv=nv, nu=nu, nv2=nv2, nu2=nu2)
    print(f"saved {out}")
    print(f"region {nD} x {ndF} = {nD*ndF} points; "
          f"fixed-point {int((sub['flag'] == 0).sum())}, "
          f"brentq {int((sub['flag'] == 1).sum())}, "
          f"fail {int((sub['flag'] == -1).sum())}")
    print(f"Q range: {np.nanmin(sub['Q']):.4f} - {np.nanmax(sub['Q']):.4f}")
    print(f"(12,12) xres: max {np.nanmax(sub['xres']):.3f} over accepted points")


if __name__ == "__main__":
    main()
