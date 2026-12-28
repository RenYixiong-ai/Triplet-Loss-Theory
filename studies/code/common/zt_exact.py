"""zt_exact.py -- exact-ReLU (tau = 0) zero-temperature envelope solver.

PROVENANCE (AGENTS.md rule 3 -- traceable local copy)
-----------------------------------------------------
Source: limit_zero/code/zero_T_core.py
        sha256 4b184ce1f3454330ec2d09ed98dfbedeb9a5b6a6003af3fd700cb29a82595631
Copied essentially verbatim: _min_eig3, _true_value, _interior_newton,
_u_at_mu, _batched_solve4, _boundary_newton, _boundary_sheet_candidates,
_boundary_candidates, _tgrid_candidates, and the module function ``envelope``
(Moreau envelope of ReLU(g) with c = Delta^2 chi), including the three-regime
partition (satisfied / interior / boundary projection), the KKT and
tangential second-order validations, and the heavy t-grid global search.
The geometry helpers g_of / grad_g / hess_g / batched_solve3 are shared with
zt_core.py (same values; not re-copied).

CHANGES made in this local copy (deliberate, for traceability):
  1. Self-contained w.r.t. the limit_zero workspace: imports only numpy and
     zt_core geometry helpers, so importing this module writes nothing outside
     the studies task tree (the reference file imports zero_T_tau etc.).
  2. The module constant _MAX_NORM_GRAD_G and _EPS are carried over verbatim.
  3. ``envelope`` returns the same dict contract as the reference, with the
     addition of ``branch_frac``-style fields kept minimal: no new fields were
     added; downstream code uses flag (0 satisfied / 1 interior / 2 boundary)
     and kkt_res / g_res / n_cand exactly as the reference does.

NOTATION (current manuscript): q self-overlap, chi susceptibility, M alignment;
envelope ell*(zbar;chi) = min_u' [ ReLU(g(zbar+u')) + ||u'||^2/(2 Delta^2 chi) ],
ghat = -u*/(Delta^2 chi) with the three-branch rule of zero_T_core Sec. 1.

This module is used by E5 (R2-Q8): (i) as the exact-hinge (tau=0) reference
solver, and (ii) as the exact-ReLU warm start for failed rows of the
tau-smoothed envelope in zt_quad.envelope_fast (numerical aid only; every
returned row is still validated against the TRUE tau objective there).
"""
from __future__ import annotations

import numpy as np

from zt_core import g_of, grad_g, hess_g, batched_solve3

_EPS = 1e-12
_MAX_NORM_GRAD_G = 4.0 * np.sqrt(3.0)  # |dg/dz_i| <= 4 for each component


def _min_eig3(A: np.ndarray) -> np.ndarray:
    """Smallest eigenvalue of (n, 3, 3) symmetric matrices.

    Pathologically ill-conditioned rows (eigvalsh non-convergence at extreme
    field points) are reported as -inf so the caller's acceptance test
    rejects them instead of crashing the whole batch.
    """
    try:
        return np.linalg.eigvalsh(A)[:, 0]
    except np.linalg.LinAlgError:
        out = np.full(A.shape[0], -np.inf, dtype=float)
        for i in range(A.shape[0]):
            try:
                out[i] = np.linalg.eigvalsh(A[i])[0]
            except np.linalg.LinAlgError:
                pass
        return out


def _true_value(z: np.ndarray, u: np.ndarray, dF: float, c: float) -> np.ndarray:
    """Objective of the original 3-D problem: max(g(z+u),0) + ||u||^2/2c."""
    return np.maximum(g_of(z + u, dF), 0.0) + np.sum(u * u, axis=1) / (2.0 * c)


# ----------------------------------------------------------------------------
# interior (unconstrained) minimizer of psi(u) = g(zbar+u) + ||u||^2/(2c)
# ----------------------------------------------------------------------------
def _interior_newton(zb: np.ndarray, dF: float, c: float, uinit: np.ndarray,
                     max_newton: int = 25, tol: float = 1e-12) -> np.ndarray:
    """Damped Newton on psi, vectorized over a batch with per-row freezing
    of converged rows; returns u (may be non-converged per row, flagged by
    NaN in the residual check outside)."""
    uk = uinit.copy()
    n = zb.shape[0]
    cv = np.zeros(n, dtype=bool)
    for _ in range(max_newton):
        z = zb + uk
        gr = grad_g(z)
        Hg = hess_g(z)
        res = uk + c * gr                      # stationarity residual
        rn = np.linalg.norm(res, axis=1)
        cv = rn < tol * (1.0 + np.linalg.norm(uk, axis=1))
        if np.all(cv):
            break
        active = ~cv
        A = np.eye(3, dtype=z.dtype)[None] + c * Hg
        du = -batched_solve3(A, res)
        if not np.all(np.isfinite(du)):
            bad = ~np.all(np.isfinite(du), axis=1)
            du[bad] = -res[bad] * 0.5 * c     # gradient descent fallback
        # backtracking on psi (active rows only, accept-frozen)
        step = np.ones(n)
        cur = g_of(z, dF) + np.sum(uk * uk, axis=1) / (2.0 * c)
        accept = np.zeros(n, dtype=bool)
        for _ in range(8):
            pending = active & ~accept
            unew = uk + step[:, None] * du
            pnew = g_of(zb + unew, dF) + np.sum(unew * unew, axis=1) / (2.0 * c)
            decr = pnew < cur - 1e-15 * np.maximum(1.0, np.abs(cur))
            step_ok = decr & pending
            accept |= step_ok
            uk = np.where(step_ok[:, None], unew, uk)
            cur = np.where(step_ok, pnew, cur)
            step = np.where(pending & ~decr, 0.5 * step, step)
            if np.all(accept | ~active):
                break
    return uk


# ----------------------------------------------------------------------------
# boundary projection:  u = -mu grad g(zbar+u),  g(zbar+u) = 0,  mu in [0, c]
# ----------------------------------------------------------------------------
def _u_at_mu(zb: np.ndarray, dF: float, mu: float, u0: np.ndarray,
             max_newton: int = 12) -> np.ndarray:
    """Solve u = -mu grad_g(zbar+u) by Newton (vectorized)."""
    uk = u0.copy()
    for _ in range(max_newton):
        z = zb + uk
        gr = grad_g(z)
        Hg = hess_g(z)
        res = uk + mu * gr
        rn = np.linalg.norm(res, axis=1)
        if np.all(rn < 1e-13 * (1.0 + np.linalg.norm(uk, axis=1))):
            break
        A = np.eye(3, dtype=z.dtype)[None] + mu * Hg
        du = -batched_solve3(A, res)
        if not np.all(np.isfinite(du)):
            bad = ~np.all(np.isfinite(du), axis=1)
            du[bad] = 0.0
        uk = uk + du
    return uk


def _batched_solve4(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(A, b[..., None])[..., 0]
    except np.linalg.LinAlgError:
        # degenerate starts (e.g. grad_g(zbar)=0): per-row least-norm fallback
        n = A.shape[0]
        out = np.empty((n, A.shape[1]))
        for i in range(n):
            try:
                out[i] = np.linalg.solve(A[i], b[i])
            except np.linalg.LinAlgError:
                out[i] = np.linalg.pinv(A[i]) @ b[i]
        return out


def _boundary_newton(zb: np.ndarray, dF: float, c: float, uinit: np.ndarray,
                     muinit: np.ndarray, max_newton: int = 30) -> tuple:
    """Coupled Newton on the boundary system
        F1 = u + mu grad g(zbar+u) = 0 ,   F2 = g(zbar+u) = 0
    vectorized over the batch, with PER-ROW freezing of converged rows (so
    batch context does not perturb individual trajectories).
    Returns (u, mu, converged-flag)."""
    uk = uinit.copy()
    muk = muinit.copy()
    n = zb.shape[0]
    cv = np.zeros(n, dtype=bool)
    step = np.ones(n)
    for _ in range(max_newton):
        z = zb + uk
        gr = grad_g(z)
        Hg = hess_g(z)
        gg = g_of(z, dF)
        F1 = uk + muk[:, None] * gr
        rn = np.maximum(np.max(np.abs(F1), axis=1), np.abs(gg))
        scale = 1.0 + np.linalg.norm(uk, axis=1) \
            + np.abs(muk) * np.linalg.norm(gr, axis=1)
        cv = rn < 1e-9 * scale
        if np.all(cv):
            break
        active = ~cv
        # Jacobian of (F1, F2) wrt (u, mu):  [I+mu H, g ; g^T, 0]
        A = np.zeros((n, 4, 4), dtype=z.dtype)
        A[:, :3, :3] = np.eye(3, dtype=z.dtype)[None] + muk[:, None, None] * Hg
        A[:, :3, 3] = gr
        A[:, 3, :3] = gr
        b = np.concatenate([F1, gg[:, None]], axis=1)
        du = _batched_solve4(A, -b)
        if not np.all(np.isfinite(du)):
            bad = ~np.all(np.isfinite(du), axis=1)
            du[bad] = 0.0
        # backtracking on merit ||F||^2 (active rows only; rows that
        # accepted a step are frozen for the rest of the backtracking)
        Fnorm = np.sum(b * b, axis=1)
        accept = np.zeros(n, dtype=bool)
        for _ in range(14):
            pending = active & ~accept
            unew = uk + step[:, None] * du[:, :3]
            munew = np.clip(muk + step * du[:, 3], -0.1 * c, 1.1 * c)
            zn = zb + unew
            F1n = unew + munew[:, None] * grad_g(zn)
            F2n = g_of(zn, dF)
            Fnn = np.sum(F1n * F1n, axis=1) + F2n * F2n
            decr = Fnn < Fnorm - 1e-18 * np.maximum(1.0, Fnorm)
            step_ok = decr & pending
            accept |= step_ok
            uk = np.where(step_ok[:, None], unew, uk)
            muk = np.where(step_ok, munew, muk)
            step = np.where(pending & ~decr, 0.5 * step, step)
            if np.all(accept | ~active):
                break
    return uk, muk, cv


def _boundary_sheet_candidates(zb: np.ndarray, dF: float, c: float,
                               n_grid: int = 9, n_polish: int = 6) -> tuple:
    """Boundary candidates via the exact two-sheet parameterization of the
    level set g = 0:

        g = 0  <=>  t2 = t1 +- sqrt((t1 - t3)^2 + dF)   (t = tanh(z+u))

    Coarse 2-D grid over (t1, t3) on each sheet + Newton polish of the best
    few points with the coupled (u, mu) system.  This covers projections
    that the mu-continuation misses (pitchfork branches, multiple sheets).
    """
    n = zb.shape[0]
    mu_best = np.full(n, np.inf)
    u_best = np.zeros_like(zb)
    best_val = np.full(n, np.inf)

    t1g = np.linspace(-0.96, 0.96, n_grid)
    t3g = np.linspace(-0.96, 0.96, n_grid)
    T1, T3 = np.meshgrid(t1g, t3g, indexing="ij")
    T1f = T1.ravel()
    T3f = T3.ravel()
    arg = (T1f - T3f) ** 2 + dF

    for sign in (+1.0, -1.0):
        if np.any(arg < 0.0):
            continue
        T2f = T1f + sign * np.sqrt(arg)
        ok = np.abs(T2f) < 0.99
        t = np.stack([T1f, T2f, T3f], axis=1)[ok]          # (k, 3)
        if t.shape[0] == 0:
            continue
        u_cand = np.arctanh(t)[None, :, :] - zb[:, None, :]  # (n, k, 3)
        cost = np.sum(u_cand * u_cand, axis=2) / (2.0 * c)   # (n, k)
        kk = min(n_polish, t.shape[0])
        idx = np.argpartition(cost, kk - 1, axis=1)[:, :kk]  # (n, kk)
        rows = np.arange(n)[:, None]
        u_top = u_cand[rows, idx]                            # (n, kk, 3)
        cost_top = cost[rows, idx]
        # polish with coupled Newton; initial mu from u = -mu grad g
        for j in range(kk):
            uj = u_top[:, j, :].copy()
            zj = zb + uj
            gr = grad_g(zj)
            gn2 = np.sum(gr * gr, axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                mu0 = np.where(gn2 > 1e-24, -np.sum(uj * gr, axis=1) / gn2, 0.5 * c)
            mu0 = np.clip(mu0, 0.0, c)
            uk, muk, cv = _boundary_newton(zb, dF, c, uj, mu0, max_newton=30)
            valid = cv & (muk >= -1e-10) & (muk <= c + 1e-10)
            if np.any(valid):
                val = np.sum(uk * uk, axis=1) / (2.0 * c)
                better = valid & (val < best_val)
                mu_best = np.where(better, muk, mu_best)
                u_best = np.where(better[:, None], uk, u_best)
                best_val = np.where(better, val, best_val)

    found = np.isfinite(mu_best)
    return mu_best, u_best, found


def _boundary_candidates(zb: np.ndarray, dF: float, c: float,
                         rng_seed: int = 0) -> tuple:
    """Boundary candidates u = -mu grad g, g = 0, 0 <= mu <= c.

    Combines (a) multi-start coupled Newton (mu-continuation fails when the
    branch bifurcates off the trivial point) and (b) the exact two-sheet
    parameterization grid search.  Returns (mu_best, u_best, found) per row.
    """
    mu_best, u_best, _ = _boundary_sheet_candidates(zb, dF, c)
    best_val = np.full(zb.shape[0], np.inf)
    with np.errstate(invalid="ignore"):
        fin = np.isfinite(mu_best)
    best_val = np.where(fin, np.sum(u_best * u_best, axis=1) / (2.0 * c), np.inf)

    n = zb.shape[0]
    rng = np.random.default_rng(rng_seed)
    g0 = grad_g(zb)
    u_starts = [-c * g0]
    for _ in range(3):
        d = rng.normal(size=(n, 3))
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        u_starts.append(c * d)
    mu_starts = [0.25 * c, 0.5 * c, 0.75 * c, 0.95 * c]
    for us in u_starts:
        for ms in mu_starts:
            uk, muk, cv = _boundary_newton(zb, dF, c, us.copy(),
                                           np.full(n, ms), max_newton=30)
            valid = cv & (muk >= -1e-10) & (muk <= c + 1e-10)
            if np.any(valid):
                val = np.sum(uk * uk, axis=1) / (2.0 * c)
                better = valid & (val < best_val)
                mu_best = np.where(better, muk, mu_best)
                u_best = np.where(better[:, None], uk, u_best)
                best_val = np.where(better, val, best_val)

    found = np.isfinite(mu_best)
    return mu_best, u_best, found


def _tgrid_candidates(zb: np.ndarray, dF: float, c: float,
                      n_grid: int = 6, n_polish: int = 8) -> tuple:
    """Global-coverage candidates via a coarse t-space grid (t = tanh(z+u)).

    psi_tilde(t) = max(g(t),0) + ||atanh(t) - zbar||^2/(2c) is evaluated on a
    uniform grid in (-1,1)^3 (bijective in u); the best few points are
    polished with BOTH the interior Newton and the coupled boundary Newton.
    Returns (u_best, mu_best, region_best, found) per row where region is
    1 (interior) or 2 (boundary).
    """
    n = zb.shape[0]
    u_best = np.zeros_like(zb)
    mu_best = np.full(n, np.inf)
    reg_best = np.zeros(n, dtype=np.int8)
    best_val = np.full(n, np.inf)

    tt = np.linspace(-0.92, 0.92, n_grid)
    T = np.array(np.meshgrid(tt, tt, tt, indexing="ij")).reshape(3, -1).T
    tgrid = T[None, :, :]                                     # (1, k, 3)
    u_cand = np.arctanh(tgrid) - zb[:, None, :]               # (n, k, 3)
    g_cand = g_of(tgrid[0], dF)                               # (k,)
    cost = np.maximum(g_cand, 0.0)[None, :] \
        + np.sum(u_cand * u_cand, axis=2) / (2.0 * c)         # (n, k)
    kk = min(n_polish, T.shape[0])
    idx = np.argpartition(cost, kk - 1, axis=1)[:, :kk]       # (n, kk)
    rows = np.arange(n)[:, None]

    for j in range(kk):
        uj = u_cand[np.arange(n), idx[:, j]].copy()           # (n, 3)
        gj = g_cand[idx[:, j]]                                # (n,)
        # interior polish from this point
        uk = _interior_newton(zb, dF, c, uj, max_newton=30)
        z = zb + uk
        gr = grad_g(z)
        Hg = hess_g(z)
        rn = np.linalg.norm(uk + c * gr, axis=1) / (1.0 + np.linalg.norm(uk, axis=1))
        gg = g_of(z, dF)
        eigmin = _min_eig3(np.eye(3, dtype=z.dtype)[None] + c * Hg)
        ok_i = (rn < 1e-10) & (gg > 0.0) & (eigmin > -1e-10) \
            & np.all(np.isfinite(uk), axis=1)
        if np.any(ok_i):
            val = _true_value(zb[ok_i], uk[ok_i], dF, c)
            val_full = np.full(n, np.inf)
            val_full[ok_i] = val
            better = ok_i & (val_full < best_val)
            u_best = np.where(better[:, None], uk, u_best)
            reg_best = np.where(better, 1, reg_best)
            best_val = np.where(better, val_full, best_val)
        # boundary polish from this point
        gn2 = np.sum(gr * gr, axis=1)
        mu0 = np.clip(np.where(gn2 > 1e-24,
                               -np.sum(uj * gr, axis=1) / np.maximum(gn2, 1e-24),
                               0.5 * c), 0.0, c)
        ub, mub, cv = _boundary_newton(zb, dF, c, uj, mu0, max_newton=30)
        valid = cv & (mub >= -1e-10) & (mub <= c + 1e-10)
        if np.any(valid):
            val = np.sum(ub * ub, axis=1) / (2.0 * c)
            better = valid & (val < best_val)
            u_best = np.where(better[:, None], ub, u_best)
            mu_best = np.where(better, mub, mu_best)
            reg_best = np.where(better, 2, reg_best)
            best_val = np.where(better, val, best_val)

    found = np.isfinite(best_val)
    return u_best, mu_best, reg_best, found


# ----------------------------------------------------------------------------
# Moreau envelope of ReLU(g) with parameter c = Delta^2 * chi
# ----------------------------------------------------------------------------
def envelope(zbar: np.ndarray, dF: float, c: float,
             max_newton: int = 25, n_grid: int = 24,
             rng_seed: int = 0, tol_kkt: float = 1e-8,
             heavy: bool = False) -> dict:
    """Moreau envelope of ReLU(g(.+u')) + ||u'||^2/(2c) at zbar.

    All valid candidates (satisfied / interior stationary / boundary
    projection) are generated, validated by region conditions, KKT and
    second-order checks, and compared by the TRUE objective value
    max(g,0) + ||u||^2/2c.  ``heavy=True`` adds a t-space coarse-grid global
    search (with local polish) for certification runs; the returned point
    always passes a final authoritative validation gate.  Failed samples get
    status=1 and NaN values (no silent fallback).

    Returns
    -------
    dict: ell (n,), u (n,3), zstar (n,3), ghat (n,3), flag (n,) in {0,1,2},
          status (n,) 0=ok 1=failed, kkt_res (n,), g_res (n,) constraint
          residual at boundary, n_cand (n,)
    """
    zbar = np.asarray(zbar, dtype=np.float64)
    n = zbar.shape[0]
    g0 = g_of(zbar, dF)
    sat = g0 <= 0.0

    ell = np.zeros(n)
    u = np.zeros((n, 3))
    flag = np.zeros(n, dtype=np.int8)
    status = np.zeros(n, dtype=np.int8)
    kkt_res = np.zeros(n)
    g_res = np.zeros(n)
    n_cand = np.zeros(n, dtype=np.int8)

    if np.all(sat):
        zstar = zbar.copy()
        return dict(ell=ell, u=u, zstar=zstar, ghat=np.zeros_like(u),
                    flag=flag, status=status, kkt_res=kkt_res, g_res=g_res,
                    n_cand=n_cand)

    idx = np.flatnonzero(~sat)
    zb = zbar[idx]
    g0v = g0[idx]
    m = idx.size

    best_u = np.zeros_like(zb)
    best_val = np.full(m, np.inf)

    def consider(mask: np.ndarray, uu: np.ndarray, val: np.ndarray):
        better = mask & (val < best_val)
        best_u[:] = np.where(better[:, None], uu, best_u)
        best_val[:] = np.where(better, val, best_val)

    # ---- interior candidates: stationary points of psi with g > 0 ----------
    rng = np.random.default_rng(rng_seed)
    starts = [np.zeros_like(zb), -c * grad_g(zb)]
    for k in range(8):
        d = rng.normal(size=(m, 3))
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        starts.append(c * d)
    # extra starts along the coordinate axes (saturated-tanh robustness)
    for e in np.eye(3):
        starts.append(c * np.tile(e[None, :], (m, 1)))
        starts.append(-c * np.tile(e[None, :], (m, 1)))
    interior_ok = np.zeros(m, dtype=bool)
    for uinit in starts:
        uk = _interior_newton(zb, dF, c, uinit, max_newton=max_newton)
        z = zb + uk
        gr = grad_g(z)
        Hg = hess_g(z)
        rn = np.linalg.norm(uk + c * gr, axis=1) / (1.0 + np.linalg.norm(uk, axis=1))
        gg = g_of(z, dF)
        eigmin = _min_eig3(np.eye(3, dtype=z.dtype)[None] + c * Hg)
        ok = (rn < 1e-10) & (gg > 0.0) & (eigmin > -1e-10)
        ok &= np.all(np.isfinite(uk), axis=1)
        if np.any(ok):
            val = _true_value(zb[ok], uk[ok], dF, c)
            val_full = np.full(m, np.inf)
            val_full[ok] = val
            consider(ok, uk, val_full)
            interior_ok |= ok
            kkt_res[idx[ok]] = rn[ok]

    # ---- boundary candidates -------------------------------------------------
    need = best_val > g0v * g0v / (2.0 * c * _MAX_NORM_GRAD_G ** 2)
    need |= ~np.isfinite(best_val)   # no interior candidate: scan everything
    mu_b = np.full(m, np.inf)
    u_b = np.zeros_like(zb)
    if np.any(need):
        jdx = np.flatnonzero(need)
        mu_j, u_j, found = _boundary_candidates(zb[jdx], dF, c)
        mu_b[jdx] = mu_j
        u_b[jdx] = u_j
    boundary_ok = np.zeros(m, dtype=bool)
    with np.errstate(invalid="ignore"):
        bb = np.isfinite(mu_b) & (mu_b >= -1e-10) & (mu_b <= c + 1e-10)
    if np.any(bb):
        jdx = np.flatnonzero(bb)
        zs = zb[jdx] + u_b[jdx]
        gg = g_of(zs, dF)
        gr = grad_g(zs)
        Hg = hess_g(zs)
        gn2 = np.sum(gr * gr, axis=1)
        mu_j = mu_b[jdx]
        # KKT residual:  u + mu grad g = 0   (u = -mu grad g)
        rn = np.linalg.norm(u_b[jdx] + mu_j[:, None] * gr, axis=1) \
            / (1.0 + np.linalg.norm(u_b[jdx], axis=1))
        # tangential second-order condition: P (I + mu H) P >= 0 on T = g^perp
        eye = np.eye(3, dtype=z.dtype)[None]
        A = eye + mu_j[:, None, None] * Hg
        with np.errstate(invalid="ignore", divide="ignore"):
            ghat_n = gr / np.maximum(np.sqrt(gn2), 1e-14)[:, None]
        P = eye - ghat_n[:, :, None] * ghat_n[:, None, :]
        B = np.einsum("mij,mjk,mkl->mil", P, A, P)
        tang_min = _min_eig3(B)
        ok = (rn < tol_kkt) & (np.abs(gg) < tol_kkt * (1.0 + np.abs(g0v[jdx]))
                               + 1e-12) \
            & (gn2 > 1e-24) & (tang_min > -1e-8) & (mu_j >= -1e-10) \
            & (mu_j <= c + 1e-10)
        ok &= np.all(np.isfinite(u_b[jdx]), axis=1)
        if np.any(ok):
            jj = jdx[ok]
            u_full = np.zeros_like(zb)
            u_full[jj] = u_b[jj]
            val_full = np.full(m, np.inf)
            val_full[jj] = _true_value(zb[jj], u_b[jj], dF, c)
            mask_full = np.zeros(m, dtype=bool)
            mask_full[jj] = True
            consider(mask_full, u_full, val_full)
            boundary_ok[jj] = True
            kkt_res[idx[jj]] = rn[ok]
            g_res[idx[jj]] = np.abs(g_of(zb[jj] + u_b[jj], dF))

    # ---- heavy global-coverage candidates (t-space grid + polish) ----------
    if heavy:
        u_t, mu_t, reg_t, found_t = _tgrid_candidates(zb, dF, c)
        t_int = (reg_t == 1)
        t_bnd = (reg_t == 2)
        if np.any(t_int):
            val = _true_value(zb[t_int], u_t[t_int], dF, c)
            val_full = np.full(m, np.inf)
            val_full[t_int] = val
            consider(t_int, u_t, val_full)
            interior_ok |= t_int
        if np.any(t_bnd):
            val_full = np.full(m, np.inf)
            val_full[t_bnd] = np.sum(u_t[t_bnd] ** 2, axis=1) / (2.0 * c)
            consider(t_bnd, u_t, val_full)
            boundary_ok |= t_bnd

    # ---- final assignment + authoritative validation gate -------------------
    fin = np.isfinite(best_val)
    if not np.all(fin):
        fail = ~fin
        status[idx[fail]] = 1
        ell[idx[fail]] = np.nan
        u[idx[fail]] = np.nan
        n_cand[idx[fail]] = 0

    jdx = np.flatnonzero(fin)
    # decide region of the winner: recompute g at winner
    u_win = best_u[jdx]
    z_win = zb[jdx] + u_win
    g_win = g_of(z_win, dF)
    is_bnd = boundary_ok[jdx] & (np.abs(g_win) <= 1e-6 * (1.0 + np.abs(g0v[jdx])))
    is_int = interior_ok[jdx] & (g_win > 0.0) & ~is_bnd
    # a candidate that is neither a validated interior nor boundary point but
    # has g <= 0 and u = 0 corresponds to the satisfied case (g0 > 0 cannot
    # occur there), so anything else is a bug guard:
    is_sat = ~is_int & ~is_bnd

    u[idx[jdx]] = u_win
    ell[idx[jdx]] = _true_value(zb[jdx], u_win, dF, c)
    flag[idx[jdx]] = np.where(is_int, 1, np.where(is_bnd, 2, 0))
    n_cand[idx[jdx]] = 1 + interior_ok[jdx].astype(int) + boundary_ok[jdx].astype(int)

    # authoritative per-region validation of the winner
    zs = zb[jdx] + u_win
    gr = grad_g(zs)
    Hg = hess_g(zs)
    bad = np.zeros(jdx.size, dtype=bool)
    # satisfied: u = 0 and g(zbar) <= 0 (already true; u must vanish)
    sat_sel = is_sat
    bad |= sat_sel & (np.linalg.norm(u_win, axis=1) > 1e-10)
    # interior: stationarity + second order
    int_sel = is_int
    rn_int = np.linalg.norm(u_win + c * gr, axis=1) / (1.0 + np.linalg.norm(u_win, axis=1))
    eig_int = _min_eig3(np.eye(3, dtype=zs.dtype)[None] + c * Hg)
    bad |= int_sel & ((rn_int > 1e-8) | (g_win <= 0.0) | (eig_int <= -1e-10))
    kkt_res[idx[jdx]] = np.where(int_sel, rn_int, 0.0)
    # boundary: KKT + constraint + tangential second order
    bnd_sel = is_bnd
    if np.any(bnd_sel):
        gb = gr[bnd_sel]
        ub = u_win[bnd_sel]
        gn2 = np.sum(gb * gb, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu_b = np.where(gn2 > 1e-24, -np.sum(ub * gb, axis=1) / gn2, -1.0)
        rn_b = np.linalg.norm(ub + mu_b[:, None] * gb, axis=1) \
            / (1.0 + np.linalg.norm(ub, axis=1))
        eye = np.eye(3, dtype=zs.dtype)[None]
        A = eye + np.clip(mu_b, 0, c)[:, None, None] * Hg[bnd_sel]
        with np.errstate(invalid="ignore", divide="ignore"):
            ghat_n = gb / np.maximum(np.sqrt(gn2), 1e-14)[:, None]
        P = eye - ghat_n[:, :, None] * ghat_n[:, None, :]
        B = np.einsum("mij,mjk,mkl->mil", P, A, P)
        tang = _min_eig3(B)
        bad_b = (rn_b > 1e-8) | (np.abs(g_win[bnd_sel]) > 1e-8 * (1.0 + np.abs(g0v[jdx][bnd_sel]))) \
            | (gn2 <= 1e-24) | (mu_b < -1e-10) | (mu_b > c + 1e-10) | (tang <= -1e-8)
        bad_b_full = np.zeros(jdx.size, dtype=bool)
        bad_b_full[bnd_sel] = bad_b
        bad |= bad_b_full
        kkt_res[idx[jdx][bnd_sel]] = rn_b
        g_res[idx[jdx][bnd_sel]] = np.abs(g_win[bnd_sel])

    if np.any(bad):
        status[idx[jdx[bad]]] = 1
        ell[idx[jdx[bad]]] = np.nan
        u[idx[jdx[bad]]] = np.nan

    # ghat
    zstar = zbar + u
    ghat = np.zeros_like(u)
    gz = grad_g(zstar)
    ok1 = flag == 1
    ok2 = flag == 2
    ghat[ok1] = gz[ok1]
    if np.any(ok2):
        # recover mu from u = -mu grad g
        gb = gz[ok2]
        ub = u[ok2]
        gn2 = np.sum(gb * gb, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu2 = np.where(gn2 > 1e-24, -np.sum(ub * gb, axis=1) / gn2, 0.0)
        mu2 = np.clip(mu2, 0.0, c)
        ghat[ok2] = (mu2 / c)[:, None] * gb

    # failed samples: NaN gradient as well
    fail_rows = status == 1
    ghat[fail_rows] = np.nan

    return dict(ell=ell, u=u, zstar=zstar, ghat=ghat, flag=flag,
                status=status, kkt_res=kkt_res, g_res=g_res, n_cand=n_cand)
