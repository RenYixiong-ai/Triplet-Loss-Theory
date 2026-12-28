"""Resolve the failed grid points of the alpha = 0.3 RS scan.

For every grid point whose saved run failed (converged == False, observable
NaN), run at least 15 diverse attempts to locate a saddle point of the same
finite-temperature RS map:

  1.  a root find in the M = q = 0 symmetry-invariant subspace,
      Q * A(Q) = 1 (brentq over Q), which avoids the poles of the
      fixed-point map (this is the branch of interest);
  2.  full 3D damped-Picard fixed-point attempts from several initial states
      and damping factors;
  3.  full 3D Anderson-accelerated attempts from several initial states.

An attempt is accepted only if the *freshly re-evaluated* normalized 3D map
residual  ||F(s) - s|| / (1 + ||s||)  is <= 1e-10.  Results are written to
data/rs_alpha_0p3_resolved.npz (and a per-attempt CSV) plus
logs/resolve_failed.log.  All paths resolve relative to this script.

Usage:
    python3 resolve_failed.py [--limit N]
"""

import os
import sys
import time

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
os.environ.setdefault("TMPDIR", os.path.join(ROOT, "tmp"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "tmp", "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(ROOT, "tmp", "cache"))

from rs_solver import gh_grid_3d, rs_map, solve_point  # noqa: E402

NL = chr(10)

_G = {}


def _init_worker(nv, nu):
    _G["vn"], _G["vw"] = gh_grid_3d(nv)
    _G["un"], _G["uw"] = gh_grid_3d(nu)


def fresh_residual(Delta, dF, M, Q, q):
    out = rs_map(1.0, Delta, 0.3, 20.0, 0.8, 0.25, dF, M, Q, q,
                 _G["vn"], _G["vw"], _G["un"], _G["uw"])
    fs = np.array([out["M"], out["Q"], out["q"]])
    s = np.array([M, Q, q])
    return float(np.linalg.norm(fs - s) / (1.0 + np.linalg.norm(s)))


def attempt_brentq(Delta, dF, nu=6):
    """Root-find in the M = q = 0 symmetric subspace: Q * A(Q) = 1."""
    v = np.zeros((1, 3))
    vw = np.ones(1)
    u, uw = gh_grid_3d(nu)

    def result(Q):
        return rs_map(1.0, Delta, 0.3, 20.0, 0.8, 0.25, dF, 0.0, Q, 0.0,
                      v, vw, u, uw)

    def equation(Q):
        return Q * result(Q)["A"] - 1.0

    grid = np.geomspace(0.001, 4.0, 80)
    roots = []
    fa = equation(grid[0])
    for a, b in zip(grid[:-1], grid[1:]):
        fb = equation(b)
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb < 0:
            try:
                Q = float(brentq(equation, a, b, xtol=1e-14))
            except (ValueError, RuntimeError):
                fa = fb
                continue
            res = fresh_residual(Delta, dF, 0.0, Q, 0.0)
            roots.append((res, Q, result(Q)["A"]))
        fa = fb

    if roots:
        res, Q, A = min(roots, key=lambda x: x[0])
        return True, 0.0, Q, 0.0, res, A
    return False, 0.0, np.nan, 0.0, np.inf, np.nan


def attempt_full3d(Delta, dF, method, M0, Q0, q0, damp):
    sol = solve_point(1.0, Delta, 0.3, 20.0, 0.8, 0.25, dF,
                      _G["vn"], _G["vw"], _G["un"], _G["uw"],
                      M0, Q0, q0, max_iter=200, tol=1e-12,
                      damp=damp, method=method, snap_trivial=True)
    M, Q, q = sol["M"], sol["Q"], sol["q"]
    if sol["converged"]:
        res = fresh_residual(Delta, dF, M, Q, q)
        return True, M, Q, q, res, sol.get("A", np.nan)
    return False, M, Q, q, np.inf, sol.get("A", np.nan)


# The 16 attempts: (kind, M0, Q0, q0, damp, method)
ATTEMPTS = [
    ("brentq", None, None, None, None, None),
    ("3d", 0.3, 0.5, 0.20, 0.3, "picard"),
    ("3d", 0.05, 0.3, 0.01, 0.3, "picard"),
    ("3d", 0.0, 0.3, 0.0, 0.3, "picard"),
    ("3d", 0.01, 0.2, 0.001, 0.3, "picard"),
    ("3d", 0.5, 1.0, 0.5, 0.3, "picard"),
    ("3d", 0.3, 0.5, 0.20, 0.5, "picard"),
    ("3d", 0.05, 0.3, 0.01, 0.5, "picard"),
    ("3d", 0.0, 0.3, 0.0, 0.5, "picard"),
    ("3d", 0.01, 0.2, 0.001, 0.5, "picard"),
    ("3d", 0.5, 1.0, 0.5, 0.5, "picard"),
    ("3d", 0.3, 0.5, 0.20, 0.3, "anderson"),
    ("3d", 0.05, 0.3, 0.01, 0.3, "anderson"),
    ("3d", 0.0, 0.3, 0.0, 0.3, "anderson"),
    ("3d", 0.5, 1.0, 0.5, 0.3, "anderson"),
    ("3d", 0.0, 0.15, 0.0, 0.3, "picard"),
]


def run_one(args):
    """Run all 16 attempts at one failed grid point."""
    (Delta, dF) = args
    found = []
    details = []
    for idx, spec in enumerate(ATTEMPTS):
        kind = spec[0]
        if kind == "brentq":
            ok, M, Q, q, res, A = attempt_brentq(Delta, dF)
            label = "brentq(M=q=0)"
        else:
            _, M0, Q0, q0, damp, method = spec
            ok, M, Q, q, res, A = attempt_full3d(Delta, dF, method, M0, Q0, q0, damp)
            label = f"{method}(M0={M0},Q0={Q0},q0={q0},damp={damp})"
        details.append((idx + 1, label, ok, M, Q, q, res))
        if ok and res <= 1e-10:
            found.append((res, M, Q, q, A, idx + 1, label))

    best = min(found, key=lambda x: x[0]) if found else None
    return {"Delta": Delta, "dF": dF, "n_attempts": len(ATTEMPTS),
            "n_success": len(found), "best": best, "details": details}


def main():
    limit = None
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])

    d = np.load(os.path.join(ROOT, "data", "rs_alpha_0p3_scan.npz"))
    Delta = d["Delta"]
    dF = d["dF"]
    conv = d["converged"].astype(bool)

    failed = np.argwhere(~conv)
    if limit is not None:
        failed = failed[:limit]
    tasks = [(float(Delta[i]), float(dF[j])) for (i, j) in failed]

    n_workers = 12
    _init_worker(8, 6)

    t0 = time.time()
    if n_workers > 1 and len(tasks) > 1:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        with ctx.Pool(n_workers, initializer=_init_worker,
                      initargs=(8, 6)) as pool:
            rows = pool.map(run_one, tasks, chunksize=1)
    else:
        rows = [run_one(t) for t in tasks]
    dt = time.time() - t0

    # assemble
    n = len(rows)
    M = np.full(n, np.nan)
    Q = np.full(n, np.nan)
    q = np.full(n, np.nan)
    A = np.full(n, np.nan)
    resid = np.full(n, np.nan)
    n_succ = np.zeros(n, dtype=int)
    n_att = np.zeros(n, dtype=int)
    Deltas = np.zeros(n)
    dFs = np.zeros(n)
    best_label = [""] * n

    for k, r in enumerate(rows):
        Deltas[k] = r["Delta"]
        dFs[k] = r["dF"]
        n_att[k] = r["n_attempts"]
        n_succ[k] = r["n_success"]
        if r["best"] is not None:
            res, Mv, Qv, qv, Av, idx, label = r["best"]
            resid[k] = res
            M[k] = Mv
            Q[k] = Qv
            q[k] = qv
            A[k] = Av
            best_label[k] = label

    out_npz = os.path.join(ROOT, "data", "rs_alpha_0p3_resolved.npz")
    np.savez_compressed(out_npz, Delta=Deltas, dF=dFs, M=M, Q=Q, q=q, A=A,
                        residual=resid, n_attempts=n_att, n_success=n_succ)
    print(f"saved {out_npz}")

    # per-attempt CSV / log
    lines = []
    lines.append(f"# resolve_failed.py: {n} failed points, "
                 f"{len(ATTEMPTS)} attempts each, wall {dt:.1f}s")
    lines.append("Delta,dF,attempt_index,attempt,success,M,Q,q,residual")
    for k, r in enumerate(rows):
        for (idx, label, ok, Mv, Qv, qv, resv) in r["details"]:
            lines.append(f"{r['Delta']:.6g},{r['dF']:.6g},{idx},{label},"
                         f"{int(ok and resv <= 1e-10)},{Mv:.9g},{Qv:.9g},"
                         f"{qv:.9g},{resv:.3e}")
    log_path = os.path.join(ROOT, "logs", "resolve_failed.log")
    with open(log_path, "w") as fo:
        fo.write(NL.join(lines) + NL)
    print(f"saved {log_path}")

    n_found = int(np.isfinite(resid).sum())
    print(f"resolved: {n_found}/{n} failed points "
          f"(best residual <= 1e-10); max best residual "
          f"{np.nanmin(resid) if n_found else np.nan:.3e}")


if __name__ == "__main__":
    main()
