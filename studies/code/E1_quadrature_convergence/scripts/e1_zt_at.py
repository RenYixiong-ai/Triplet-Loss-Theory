"""E1 core: zero-temperature AT replicon at the manuscript's tau.

Purpose
-------
R1-M5 asks for the AT condition at zero temperature (the relevant one for the
comparison with trained models).  The repository has the derivation
(limit_zero/theory/zero_T_derivation.md 3.3) and a slow MC-node evaluation
(limit_zero/code, 65536 random nodes, 88-1403 s/point).  This module provides a
fast, batched evaluator built only on the read-only common solvers
(code/common/zt_core.py + zt_quad.py):

    lambda_AT0 = 1/chi^2 - alpha * Delta^4 * K_AT0
    K_AT0      = E_v[ tr( G^2 ) ],   G = -H_tau (I + c H_tau)^{-1},
    H_tau      = lam * Hess g + lam(1-lam)/tau * (grad g)(grad g)^T,
    lam        = sigmoid(g(z*)/tau),  c = Delta^2 chi,
    z*         = argmin_u [ phi_tau(g(zbar+u)) + |u|^2/(2c) ],
    zbar       = m y M + Delta sqrt(q) v.

This is exactly the object evaluated by limit_zero/code/zero_T_core.py
`at_replicon0_reg` (same-tau saddle, same-tau Hessian); the only difference is
the envelope/integration implementation (`envelope_fast` from code/common and a
frozen node set), which is declared in every output row.

Conventions (manuscript): M = alignment, Q = self-overlap, q = inter-replica
overlap; at zero temperature Q -> q and chi = beta (Q - q).  `solve_point`
returns (M, q, chi) in the zero-T limit.

No file outside this work package is written.  `code/common` is imported
read-only.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
_COMMON = _HERE.parents[2] / "common"          # studies/code/common
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

from zt_core import g_of, grad_g, hess_g              # noqa: E402
from zt_quad import envelope_fast, nodes_gh, nodes_mc, nodes_sobol  # noqa: E402
from zt_core import ZeroTSolver, zeroT_observables    # noqa: E402

Y3 = np.array([1.0, -1.0, 1.0])
NAN = float("nan")


# ---------------------------------------------------------------------------
# node sets
# ---------------------------------------------------------------------------
def make_nodes(kind: str, n: int, seed: int = 0):
    """Frozen 3-D Gaussian node set.  `n` = per-dimension order for GH, or the
    total number of points for sobol/mc."""
    kind = kind.lower()
    if kind == "gh":
        v, w = nodes_gh(int(n))
    elif kind == "sobol":
        v, w = nodes_sobol(int(n), int(seed))
    elif kind == "mc":
        v, w = nodes_mc(int(n), int(seed))
    else:
        raise ValueError(f"unknown node kind {kind!r}")
    return np.ascontiguousarray(v, dtype=float), np.ascontiguousarray(w, dtype=float)


# ---------------------------------------------------------------------------
# envelope at a given state
# ---------------------------------------------------------------------------
def envelope_at(M, q, chi, delta, dF, tau, v, seed=0, **env_kw):
    c = delta ** 2 * max(chi, 1e-14)
    zbar = Y3[None, :] * M + delta * math.sqrt(max(q, 1e-14)) * v
    return envelope_fast(zbar, dF, c, tau, seed=seed, **env_kw)


# ---------------------------------------------------------------------------
# zero-T AT replicon
# ---------------------------------------------------------------------------
def at_replicon0(M, q, chi, delta, alpha, dF, tau, v, w, seed=0, **env_kw):
    """lambda_AT^0 and K_AT^0 at (M, q, chi) in the same-tau envelope model.

    Returns a dict with lamAT0, KAT, status in {"ok", "integration_failed",
    "nonfinite"} plus the failure diagnostics (never silently drops nodes)."""
    out = dict(lamAT0=NAN, KAT=NAN, status="nonfinite", n_fail=0,
               fail_mass=0.0, frac_divergent=0.0, env_seed=int(seed))
    if not (np.all(np.isfinite([M, q, chi])) and q > 1e-14 and chi > 1e-12):
        out["status"] = "invalid_state"
        return out
    env = envelope_at(M, q, chi, delta, dF, tau, v, seed=seed, **env_kw)
    n_fail = int(env["n_fail"])
    out["n_fail"] = n_fail
    out["fail_mass"] = float(np.sum(w[env["status"] != 0])) if n_fail else 0.0
    if n_fail:
        out["status"] = "integration_failed"
        return out

    c = delta ** 2 * chi
    z = env["zstar"]
    g = g_of(z, dF)
    lam = 1.0 / (1.0 + np.exp(-g / tau))
    gr = grad_g(z)
    hg = hess_g(z)
    htau = lam[:, None, None] * hg \
        + (lam * (1.0 - lam) / tau)[:, None, None] * gr[:, :, None] * gr[:, None, :]
    eye = np.eye(3)[None]
    mat = eye + c * htau
    try:
        inv = np.linalg.inv(mat)
    except np.linalg.LinAlgError:
        out["status"] = "singular_response"
        return out
    G = -(htau @ inv)
    trG2 = np.sum(G * G, axis=(1, 2))
    finite = np.isfinite(trG2)
    out["frac_divergent"] = float(np.sum(w[~finite]))
    if not np.all(finite):
        out["status"] = "divergent_curvature"
        return out
    kat = float(np.sum(w * trG2))
    lam_at0 = 1.0 / chi ** 2 - alpha * delta ** 4 * kat
    if not np.isfinite(lam_at0):
        return out
    out.update(lamAT0=float(lam_at0), KAT=kat, status="ok")
    return out


# ---------------------------------------------------------------------------
# one point: zero-T saddle + AT
# ---------------------------------------------------------------------------
def solve_point(dF, delta, alpha, m=1.0, lam=0.8, tau=0.25,
                kind="sobol", n=1024, seed=0, env_seed=0, tol=1e-7,
                max_iter=300, x0=(0.5, 1.2, 0.2), **env_kw):
    """Solve the zero-T saddle at fixed tau and evaluate lambda_AT^0."""
    row = dict(alpha=float(alpha), dF=float(dF), Delta=float(delta),
               tau=float(tau), m=float(m), lam=float(lam),
               node_kind=kind, node_n=int(n), node_seed=int(seed),
               env_seed=int(env_seed),
               status="not_started", M=NAN, q=NAN, chi=NAN,
               lamAT0=NAN, KAT=NAN, n_fail=0, fail_mass=0.0,
               residual=NAN, n_iter=0, n_eval=0, wall_s=NAN,
               start_id=-1, damping_used=NAN)
    v, w = make_nodes(kind, n, seed)
    s = ZeroTSolver(m=m, delta=delta, alpha=alpha, dF=dF, lam=lam,
                    tau=tau, v=v, w=w, env_seed=env_seed, env_kw=env_kw)
    # Multistart: the zero-T map has several fixed points and the damped
    # iteration can stall on the wrong one (measured: (alpha=1.0, dF=2, D=0.3)
    # stalls at M~1.22 from the default start).  Keep the converged result with
    # the smallest final residual; if nothing converges keep the best one.
    starts = [(1.5, 2.5, 1.0 / lam), tuple(x0), (1.2, 1.6, 0.4)]
    best = None
    for k, x0k in enumerate(starts):
        for damp in ((1.0,) if k > 0 else (1.0, 0.5)):
            rr = s.solve(x0=np.array(x0k, dtype=float), max_iter=max_iter,
                         tol=tol, damping=damp)
            rr["_start"] = k
            rr["_damping"] = damp
            if best is None:
                best = rr
            else:
                bk = (best["converged"], -best["residual"])
                rk = (rr["converged"], -rr["residual"])
                if rk > bk:
                    best = rr
            if rr["converged"]:
                break
        if best["converged"]:
            break
    r = best
    M, q, chi = r["x"]
    row.update(status=r["status"], M=float(M), q=float(q), chi=float(chi),
               residual=float(r["residual"]), n_iter=int(r["n_iter"]),
               n_eval=int(r["obs"].get("n_eval", 0)),
               wall_s=float(r["obs"].get("wall_s", NAN)),
               start_id=int(r.get("_start", -1)),
               damping_used=float(r.get("_damping", NAN)))
    if np.isfinite(M) and np.isfinite(q) and q > 0:
        obs = zeroT_observables(M, q, m=m, delta=delta)
        row.update(kappa=obs["kappa"], Acc=obs["Acc"],
                   Dm2=obs["Dm2"], Dp2=obs["Dp2"])
        if abs(M) > 1e-6:
            row["branch"] = "nontrivial"
        else:
            row["branch"] = "trivial"
    if not r["converged"]:
        row["status"] = "saddle_not_converged"
        return row
    at = at_replicon0(M, q, chi, delta, alpha, dF, tau, v, w,
                      seed=env_seed, **env_kw)
    row.update(lamAT0=at["lamAT0"], KAT=at["KAT"],
               n_fail=at["n_fail"], fail_mass=at["fail_mass"],
               status=("ok" if at["status"] == "ok" else at["status"]),
               AT_status=at["status"])
    return row
