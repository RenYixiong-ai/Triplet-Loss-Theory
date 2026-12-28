"""Zero-temperature (beta -> infinity) RS solver for the triplet-loss perceptron.

Theory: ../theory/zero_T_derivation.md

Notation (literature convention, see derivation doc Sec. 0):
    q_d : self-overlap  (supplement_en.tex uses q)
    q   : replica overlap (supplement_en.tex uses Q)
    chi : beta*(q_d - q), the zero-T susceptibility order parameter
    M   : weight / class-mean alignment

Model: x = (m y / N) 1 + (Delta / sqrt(N)) xi,  triplet (a, n, p) with
y1 = y3 = y, y2 = -y.  Embedding f = tanh(w . x),
g = (t1 - t3)^2 - (t1 - t2)^2 + dF,  H = ReLU(g).

Zero-T single-triplet effective energy (Moreau envelope):
    ell*(zbar; chi) = min_u' [ ReLU(g(zbar + u')) + ||u'||^2 / (2 Delta^2 chi) ]
with c = Delta^2*chi.  Three regimes (validated locally, see Sec. 2.3):
    0 satisfied : g(zbar) <= 0  -> ell = 0, u = 0, ghat = 0   (global: obj >= 0)
    1 interior  : stationarity u = -c grad g(z*),  g(z*) > 0,
                  second order I + c H(z*) > 0    -> ell = psi(u*), ghat = grad g(z*)
    2 boundary  : u = -mu grad g(z*),  g(z*) = 0,  0 <= mu <= c (KKT of
                  min ||u||^2/2c s.t. g = 0 plus one-sided optimality of the
                  ReLU envelope), tangential second-order condition
                  -> ell = ||u||^2/(2c), ghat = (mu/c) grad g(z*)

Saddle equations (Sec. 3):
    M/chi = -alpha m E[ y1 (g1+g3) + y2 g2 ]            (eff. gradients)
    1/chi = lambda + (alpha Delta / sqrt(q)) E[ sum_i v_i gi ]
    q - M^2 = (alpha / Delta^2) E[ ||u'*||^2 ]

Zero-T AT replicon (Sec. 3.3):
    lam_AT0 = 1/chi^2 - alpha Delta^4 E[ Tr( H (I + Delta^2 chi H)^{-1} )^2 ]

The exact-ReLU boundary projection Hessian diverges at focal configurations,
so production AT grids are computed on the SAME tau-regularized model as the
saddle (see at_replicon0_reg and the tau-consistent re-scan).
"""

from __future__ import annotations

import numpy as np
from scipy.special import erf

_EPS = 1e-12
_MAX_NORM_GRAD_G = 4.0 * np.sqrt(3.0)  # |dg/dz_i| <= 4 for each component


# ----------------------------------------------------------------------------
# local geometry of g
# ----------------------------------------------------------------------------
def g_of(z: np.ndarray, dF: float) -> np.ndarray:
    """z: (..., 3) -> g = (t1-t3)^2 - (t1-t2)^2 + dF."""
    t1 = np.tanh(z[..., 0])
    t2 = np.tanh(z[..., 1])
    t3 = np.tanh(z[..., 2])
    return (t1 - t3) ** 2 - (t1 - t2) ** 2 + dF


def grad_g(z: np.ndarray) -> np.ndarray:
    """z: (..., 3) -> dg/dz_i (..., 3)."""
    t1 = np.tanh(z[..., 0])
    t2 = np.tanh(z[..., 1])
    t3 = np.tanh(z[..., 2])
    s1 = 1.0 - t1 * t1
    s2 = 1.0 - t2 * t2
    s3 = 1.0 - t3 * t3
    g1 = 2.0 * s1 * (t2 - t3)
    g2 = 2.0 * s2 * (t1 - t2)
    g3 = 2.0 * s3 * (t3 - t1)
    return np.stack([g1, g2, g3], axis=-1)


def hess_g(z: np.ndarray) -> np.ndarray:
    """z: (..., 3) -> Hessian d^2g/dz_i dz_j (..., 3, 3).

    g11 = -4 t1 (t2-t3) s1
    g22 = -2 s2^2 - 4 t2 (t1-t2) s2
    g33 =  2 s3^2 - 4 t3 (t3-t1) s3
    g12 = 2 s1 s2,  g13 = -2 s1 s3,  g23 = 0
    """
    t1 = np.tanh(z[..., 0])
    t2 = np.tanh(z[..., 1])
    t3 = np.tanh(z[..., 2])
    s1 = 1.0 - t1 * t1
    s2 = 1.0 - t2 * t2
    s3 = 1.0 - t3 * t3
    g11 = -4.0 * t1 * (t2 - t3) * s1
    g22 = -2.0 * s2 * s2 - 4.0 * t2 * (t1 - t2) * s2
    g33 = 2.0 * s3 * s3 - 4.0 * t3 * (t3 - t1) * s3
    g12 = 2.0 * s1 * s2
    g13 = -2.0 * s1 * s3
    out = np.zeros(z.shape[:-1] + (3, 3), dtype=z.dtype)
    out[..., 0, 0] = g11
    out[..., 1, 1] = g22
    out[..., 2, 2] = g33
    out[..., 0, 1] = out[..., 1, 0] = g12
    out[..., 0, 2] = out[..., 2, 0] = g13
    out[..., 1, 2] = out[..., 2, 1] = 0.0
    return out


def _batched_solve3(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve A x = b for (n, 3, 3), (n, 3).  Returns NaN rows on failure."""
    try:
        return np.linalg.solve(A, b[..., None])[..., 0]
    except np.linalg.LinAlgError:
        A = A + 1e-9 * np.eye(3, dtype=A.dtype)[None]
        return np.linalg.solve(A, b[..., None])[..., 0]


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
        du = -_batched_solve3(A, res)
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
        du = -_batched_solve3(A, res)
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


# ----------------------------------------------------------------------------
# zero-T saddle map and solver
# ----------------------------------------------------------------------------
def _gh_nodes3(n_v: int) -> tuple[np.ndarray, np.ndarray]:
    """3-D Gauss-Hermite nodes/weights for the v-integral (y = +1 only)."""
    nodes, weights = np.polynomial.hermite.hermgauss(n_v)
    nodes = np.sqrt(2.0) * nodes
    weights = weights / np.sqrt(np.pi)
    grid = np.array(np.meshgrid(nodes, nodes, nodes, indexing="ij"))
    grid = grid.reshape(3, -1).T
    w = np.prod(np.array(np.meshgrid(weights, weights, weights, indexing="ij"))
                .reshape(3, -1).T, axis=1)
    return grid, w


class ZeroTSolver:
    """Fixed-point solver for the zero-T RS saddle equations.

    The v-average uses Monte Carlo with common random numbers across
    iterations (so the fixed-point map is deterministic for a given seed);
    ``n_samples`` controls the noise level.
    """

    def __init__(self, m=1.0, delta=0.5, alpha=1.0, dF=1.0, lam=0.8,
                 seed=0, n_samples=65536, n_gh=8, use_gh=False,
                 use_torch=False, use_tau=False, tau=0.02):
        self.m = m
        self.delta = delta
        self.alpha = alpha
        self.dF = dF
        self.lam = lam
        self.seed = seed
        self.n_samples = n_samples
        self.use_torch = use_torch
        self.use_tau = use_tau
        self.tau = tau
        self.y = np.array([1.0, -1.0, 1.0])
        if use_gh:
            self.v, self.w = _gh_nodes3(n_gh)
        else:
            rng = np.random.default_rng(seed)
            self.v = rng.standard_normal((n_samples, 3))
            self.w = np.full(n_samples, 1.0 / n_samples)

    def _envelope(self, zbar: np.ndarray, c: float) -> dict:
        if self.use_tau:
            from zero_T_tau import envelope_tau
            return envelope_tau(zbar, self.dF, c, self.tau, single_start=False)
        if self.use_torch:
            from envelope_torch import envelope_torch
            env = envelope_torch(zbar, self.dF, c)
            return dict(ell=env["ell"], u=env["u"], zstar=env["zstar"],
                        ghat=env["ghat"], flag=env["flag"],
                        status=np.zeros(len(env["flag"]), dtype=np.int8))
        return envelope(zbar, self.dF, c)

    def saddle_map(self, x: np.ndarray) -> tuple[np.ndarray, dict]:
        """x = (M, q, chi) -> (M', q', chi') and observables."""
        M, q, chi = x
        c = self.delta ** 2 * chi
        if q <= 1e-14 or chi <= 1e-8 or not np.isfinite(c):
            return np.full(3, np.nan), {}
        sqrt_q = np.sqrt(q)
        zbar = self.m * self.y[None, :] * M + self.delta * sqrt_q * self.v
        env = self._envelope(zbar, c)
        ok = env["status"] == 0
        n_fail = int(np.sum(~ok))
        # revision 14.1: NO dropping / zeroing / renormalization of failed
        # nodes; any nonzero-weight failure fails the whole map.
        if n_fail:
            fail_mass = float(np.sum(self.w[~ok]))
            return np.full(3, np.nan), dict(status="integration_failed",
                                            n_fail=n_fail,
                                            fail_mass=fail_mass,
                                            n_fallback=0)
        ghat = env["ghat"]
        termM = float(np.sum(self.w * (ghat[:, 0] + ghat[:, 2] - ghat[:, 1])))
        termQ = float(np.sum(self.w * np.sum(self.v * ghat, axis=1)))
        termChi = float(np.sum(self.w * np.sum(env["u"] * env["u"], axis=1)))

        M_new = -self.alpha * self.m * chi * termM
        denom = self.lam + (self.alpha * self.delta / sqrt_q) * termQ
        chi_new = 1.0 / denom if denom > 0 else np.nan
        q_new = M_new ** 2 + (self.alpha / self.delta ** 2) * termChi

        e0 = (self.alpha * float(np.sum(self.w * env["ell"])) + self.lam * q / 2.0
              - (q - M ** 2) / (2.0 * chi))
        obs = dict(e0=e0, termM=termM, termQ=termQ, termChi=termChi,
                   n_fail=0, fail_mass=0.0)
        return np.array([M_new, q_new, chi_new]), obs

    def solve(self, x0=(1.5, 2.5, 1.25), max_iter=400, tol=1e-4,
              damping=0.5, anderson=4, min_M=0.01):
        """Damped fixed-point iteration with safeguarded Anderson acceleration.

        Revision 14.2: convergence is decided ONLY by the full-map residual
        recomputed at the FINAL returned state (cycle-averaged when the
        deterministic map plateaus on a limit cycle); all observables come
        from that same final-state map call.
        """
        x = np.array(x0, dtype=float)
        x_prev = None
        r_prev = None
        DX = []
        DR = []
        res_prev = np.inf
        eta = damping
        obs = {}
        hist = [x.copy()]
        bad_and = 0          # Anderson safety monitor (revision 14.2)
        for it in range(max_iter):
            F, obs = self.saddle_map(x)
            if not np.all(np.isfinite(F)):
                obs["status"] = obs.get("status", "map_failed")
                return x, False, it, np.inf, obs
            r = F - x
            residual = np.linalg.norm(r) / (1.0 + np.linalg.norm(x))

            x_and = None
            if anderson and it > 5 and residual < 0.5 and r_prev is not None:
                DX.append(x - x_prev)
                DR.append(r - r_prev)
                if len(DX) > anderson:
                    DX.pop(0)
                    DR.pop(0)
                Rmat = np.stack(DR, axis=1)
                Xmat = np.stack(DX, axis=1)
                try:
                    Q, Rpiv = np.linalg.qr(Rmat)
                    if Rpiv.shape[1] and np.abs(Rpiv[-1, -1]) > 1e-10:
                        gamma = np.linalg.solve(Rpiv, Q.T @ r)
                        x_and = x + r - (Xmat + Rmat) @ gamma
                        if not np.all(np.isfinite(x_and)) or \
                                np.linalg.norm(x_and - x) > 10 * (1 + np.linalg.norm(x)):
                            x_and = None
                except np.linalg.LinAlgError:
                    x_and = None
            if x_and is not None and bad_and < 5:
                x_new = (1.0 - eta) * x + eta * x_and
            else:
                x_new = x + eta * r
                x_and = None

            if np.any(~np.isfinite(x_new)):
                obs["status"] = "diverged"
                return x, False, it, np.inf, obs
            if residual > res_prev:
                if x_and is not None:
                    bad_and += 1
            else:
                bad_and = 0
            eta = damping
            x_prev = x.copy()
            r_prev = r.copy()
            res_prev = residual
            x = x_new
            if x[2] <= 0:
                obs["status"] = "chi_nonpositive"
                return x, False, it, np.inf, obs
            hist.append(x.copy())
            if residual < tol:
                break

        # final-state protocol (revision 14.2): if the iteration converged
        # (residual < tol at the last iterate) use that iterate directly;
        # otherwise average the trajectory tail as the best estimate.
        if residual < tol:
            x_avg = x.copy()
        else:
            K = min(30, len(hist))
        x_avg = np.mean(np.asarray(hist[-K:]), axis=0)
        F2, obs2 = self.saddle_map(x_avg)
        if np.all(np.isfinite(F2)):
            res_final = np.linalg.norm(F2 - x_avg) / (1.0 + np.linalg.norm(x_avg))
            obs2["res_recheck"] = res_final
        else:
            res_final = np.inf
            obs2["res_recheck"] = np.inf
            obs2["status"] = obs2.get("status", "map_failed")
        M, q, chi = x_avg
        physical = (q >= M ** 2 - 1e-12) and (chi > 0) and np.all(np.isfinite(x_avg))
        obs2["n_iter"] = it + 1
        if res_final < tol and physical and obs2.get("n_fail", 0) == 0:
            obs2["status"] = "converged"
            return x_avg, True, it + 1, res_final, obs2
        if obs2.get("n_fail", 0) > 0:
            obs2["status"] = "integration_failed"
        elif not physical:
            obs2["status"] = "invalid_state"
        elif np.isfinite(res_final):
            obs2["status"] = "unconverged"
        return x_avg, False, it + 1, res_final, obs2


def observables(M: float, q: float, chi: float, m: float, delta: float,
                dF: float, alpha: float, lam: float,
                env_summary: dict | None = None,
                v: np.ndarray | None = None, sigma_attack=0.5,
                epsilon_attack=0.5) -> dict:
    """Standard observables at a zero-T saddle point."""
    sqrt_q = np.sqrt(max(q, 1e-14))
    kappa = m * M / sqrt_q

    # D+^2, D-^2 via 1-D Gauss-Hermite expectation of tanh / tanh^2
    nodes, weights = np.polynomial.hermite.hermgauss(80)
    uu = np.sqrt(2.0) * nodes
    ww = weights / np.sqrt(np.pi)
    zz = m * M + delta * sqrt_q * uu
    muA = float(np.sum(ww * np.tanh(zz)))
    nuA = float(np.sum(ww * np.tanh(zz) ** 2))
    Dplus2 = max(0.0, 2.0 * (nuA - muA ** 2))
    Dminus2 = max(0.0, 2.0 * (nuA + muA ** 2))

    # R1, gamma1 (zero-T Gaussian weight marginal)
    var_w = max(q - M * M, 1e-14)
    s = np.sqrt(var_w)
    r1 = s * np.sqrt(2.0 / np.pi) * np.exp(-(M * M) / (2.0 * var_w)) \
        + M * erf(M / (np.sqrt(2.0) * s))
    gamma1 = r1 / sqrt_q

    acc = float(_norm_cdf(kappa / delta))
    acc_g = float(_norm_cdf(kappa / np.sqrt(delta ** 2 + sigma_attack ** 2)))
    acc_f = float(_norm_cdf((kappa - epsilon_attack * gamma1) / delta))

    out = dict(M=M, q=q, chi=chi, kappa=kappa, R1=r1, gamma1=gamma1,
               accuracy=acc, Dplus2=Dplus2, Dminus2=Dminus2,
               Dplus=np.sqrt(Dplus2), Dminus=np.sqrt(Dminus2),
               gaussianAccuracy=acc_g, fgsmAccuracy=acc_f,
               sigmaAttack=sigma_attack, epsilonAttack=epsilon_attack)
    return out


def envelope_hess(zbar: np.ndarray, dF: float, c: float,
                  env: dict | None = None) -> np.ndarray:
    """Hessian of the envelope value  ell*(zbar) = min_u [ReLU(g)+||u||^2/2c]
    with respect to zbar (the exact second derivative of the Moreau
    envelope; used for the reaction in AMP and for the zero-T AT).

    - satisfied : 0
    - interior  : H_eff = H (I + c H)^{-1}          (H = grad^2 g(z*))
    - boundary  : (mu/c) H_b (I + M) + (grad g / c) (x) w
                  with M = du_b/dzbar, w = d mu/dzbar from
                  (I + mu H_b) M + grad g (x) w = -mu H_b,
                  grad g^T M = -grad g^T.

    NOTE: the boundary projection Hessian diverges at focal configurations
    (singular (I + mu H) on the tangent space); callers must regularize
    (see at_replicon0_reg) or restrict to non-focal points.
    """
    if env is None:
        env = envelope(zbar, dF, c)
    n = zbar.shape[0]
    Hout = np.zeros((n, 3, 3), dtype=zbar.dtype)
    interior = env["flag"] == 1
    boundary = env["flag"] == 2
    if np.any(interior):
        H = hess_g(env["zstar"][interior])
        eye = np.eye(3, dtype=H.dtype)[None]
        Hout[interior] = H @ np.linalg.inv(eye + c * H)
    if np.any(boundary):
        zb = env["zstar"][boundary]
        Hb = hess_g(zb)
        gb = grad_g(zb)                      # (m, 3)
        ub = env["u"][boundary]
        gn2 = np.sum(gb * gb, axis=1)
        mu = np.where(gn2 > 1e-24, -np.sum(ub * gb, axis=1) / gn2, 0.0)
        m = boundary.sum()
        eye = np.eye(3, dtype=Hb.dtype)[None]
        A = eye + mu[:, None, None] * Hb    # (m,3,3)
        Ainv = np.linalg.inv(A)
        Ainv_g = np.einsum("mij,mj->mi", Ainv, gb)          # A^{-1} g
        denom = np.einsum("mi,mi->m", gb, Ainv_g)           # g^T A^{-1} g
        Ainv_H = np.einsum("mij,mjk->mik", Ainv, Hb)
        ww = (gb - mu[:, None] * np.einsum("mi,mij->mj", gb, Ainv_H)) \
            / np.maximum(denom, 1e-24)[:, None]             # (m,3)
        M = -mu[:, None, None] * Ainv_H \
            - np.einsum("mi,mj->mij", Ainv_g, ww)           # (m,3,3)
        Hout[boundary] = (mu / c)[:, None, None] \
            * np.einsum("mij,mjk->mik", Hb, eye + M) \
            + np.einsum("mi,mj->mij", gb, ww) / c
    return Hout


def envelope_response(zbar: np.ndarray, dF: float, c: float,
                      env: dict | None = None) -> np.ndarray:
    """Total response matrix  d(ghat)/d(zbar)  (envelope relaxation
    included):  R = grad^2 ell* . (I + du'/dzbar).

    - satisfied : 0
    - interior  : H_eff (I - c H_eff) = H (I + c H)^{-2}
    - boundary  : grad^2 ell* . (I + M)   (M = du_b/dzbar)
    """
    if env is None:
        env = envelope(zbar, dF, c)
    n = zbar.shape[0]
    R = np.zeros((n, 3, 3), dtype=zbar.dtype)
    interior = env["flag"] == 1
    boundary = env["flag"] == 2
    if np.any(interior):
        H = hess_g(env["zstar"][interior])
        eye = np.eye(3, dtype=H.dtype)[None]
        Cm = np.linalg.inv(eye + c * H)
        Heff = H @ Cm
        R[interior] = Heff @ (eye - c * Heff)
    if np.any(boundary):
        zb = env["zstar"][boundary]
        Hb = hess_g(zb)
        gb = grad_g(zb)
        ub = env["u"][boundary]
        gn2 = np.sum(gb * gb, axis=1)
        mu = np.where(gn2 > 1e-24, -np.sum(ub * gb, axis=1) / gn2, 0.0)
        m = boundary.sum()
        eye = np.eye(3, dtype=Hb.dtype)[None]
        A = eye + mu[:, None, None] * Hb
        Ainv = np.linalg.inv(A)
        Ainv_g = np.einsum("mij,mj->mi", Ainv, gb)
        denom = np.einsum("mi,mi->m", gb, Ainv_g)
        Ainv_H = np.einsum("mij,mjk->mik", Ainv, Hb)
        ww = (gb - mu[:, None] * np.einsum("mi,mij->mj", gb, Ainv_H)) \
            / np.maximum(denom, 1e-24)[:, None]
        M = -mu[:, None, None] * Ainv_H \
            - np.einsum("mi,mj->mij", Ainv_g, ww)
        Heff_b = (mu / c)[:, None, None] * np.einsum("mij,mjk->mik", Hb, eye + M) \
            + np.einsum("mi,mj->mij", gb, ww) / c
        R[boundary] = np.einsum("mij,mjk->mik", Heff_b, eye + M)
    return R


def at_replicon0_reg(M: float, q: float, chi: float, m: float, delta: float,
                     alpha: float, dF: float, v: np.ndarray, y: np.ndarray,
                     w: np.ndarray | None = None, tau: float = 0.01) -> dict:
    """Zero-T AT replicon on the tau-regularized model.

    Must be called with the saddle point (M, q, chi) OF THE SAME tau model
    (solve the saddle with use_tau=True and the same tau); do not mix the
    exact-ReLU saddle with a tau-regularized Hessian.
    """
    from zero_T_tau import envelope_tau
    c = delta ** 2 * chi
    sqrt_q = np.sqrt(max(q, 1e-14))
    zbar = m * y[None, :] * M + delta * sqrt_q * v
    # revision 14.1/14.5: multi-start envelope; failures are NOT dropped or
    # renormalized - any nonzero-weight failure marks the AT as unknown.
    env = envelope_tau(zbar, dF, c, tau, single_start=False)
    ok = env["status"] == 0
    n_fail = int(np.sum(~ok))
    fail_mass = float(np.sum(w[~ok])) if n_fail else 0.0
    z = env["zstar"]
    g = g_of(z, dF)
    lam = 1.0 / (1.0 + np.exp(-g / tau))
    gr = grad_g(z)
    Hg = hess_g(z)
    Htau = lam[:, None, None] * Hg \
        + (lam * (1.0 - lam) / tau)[:, None, None] * gr[:, :, None] * gr[:, None, :]
    eye = np.eye(3, dtype=z.dtype)[None]
    ellH = Htau @ np.linalg.inv(eye + c * Htau)
    G = -ellH
    trG2 = np.sum(G * G, axis=(1, 2))
    # divergent / non-finite curvature contributions must NOT be zeroed:
    # they mark the AT value as unknown (revision 14.5).
    divergent = ~np.all(np.isfinite(G.reshape(-1, 9)), axis=1) | (trG2 > 1e10)
    div_mass = float(np.sum(w[divergent]))
    if n_fail or div_mass > 0.0:
        return dict(lambdaAT0=np.nan, KAT=np.nan,
                    frac_violated=np.nan, frac_interior=0.0,
                    frac_boundary=0.0, tau=tau, n_fail=n_fail,
                    fail_mass=fail_mass, divergent_mass=div_mass,
                    AT_status="unknown")
    kat = float(np.sum(w * trG2))
    lam0 = 1.0 / chi ** 2 - alpha * delta ** 4 * kat
    return dict(lambdaAT0=lam0, KAT=kat,
                frac_violated=float(np.sum(w * (g > 0.0))),
                frac_interior=0.0, frac_boundary=0.0, tau=tau, n_fail=0,
                fail_mass=0.0, divergent_mass=0.0, AT_status="ok")


def at_replicon0(M: float, q: float, chi: float, m: float, delta: float,
                 alpha: float, dF: float, v: np.ndarray, y: np.ndarray,
                 w: np.ndarray | None = None) -> dict:
    """Zero-T AT replicon eigenvalue lambda_AT^0 for the EXACT envelope at
    the given saddle point.

    G = -grad^2 ell*(zbar) (the exact envelope Hessian): interior
    -H(I+cH)^{-1}, boundary = projection Hessian, satisfied = 0.

    The boundary contribution diverges at focal configurations; such
    contributions are NOT zeroed: the AT value is reported as
    AT_status="unknown" with the focal weight mass (revision 14.5).
    """
    c = delta ** 2 * chi
    sqrt_q = np.sqrt(max(q, 1e-14))
    zbar = m * y[None, :] * M + delta * sqrt_q * v
    env = envelope(zbar, dF, c)
    if np.any(env["status"] != 0):
        fail_mass = float(np.sum(w[env["status"] != 0]))
        return dict(lambdaAT0=np.nan, KAT=np.nan, frac_violated=np.nan,
                    frac_interior=np.nan, frac_boundary=np.nan,
                    frac_focal=np.nan, fail_mass=fail_mass,
                    divergent_mass=fail_mass, AT_status="unknown",
                    n_fail=int(np.sum(env["status"] != 0)))
    G = -envelope_hess(zbar, dF, c, env=env)
    trG2 = np.sum(G * G, axis=(1, 2))
    focal = ~np.all(np.isfinite(G.reshape(-1, 9)), axis=1) | (trG2 > 1e10)
    focal_mass = float(np.sum(w[focal]))
    if focal_mass > 0.0:
        return dict(lambdaAT0=np.nan, KAT=np.nan, frac_violated=np.nan,
                    frac_interior=np.nan, frac_boundary=np.nan,
                    frac_focal=focal_mass, fail_mass=0.0,
                    divergent_mass=focal_mass, AT_status="unknown",
                    n_fail=0)
    kat = float(np.sum(w * trG2))
    lam0 = 1.0 / chi ** 2 - alpha * delta ** 4 * kat
    viol = env["flag"] > 0
    return dict(lambdaAT0=lam0, KAT=kat, frac_violated=float(np.sum(w * viol)),
                frac_interior=float(np.sum(w * (env["flag"] == 1))),
                frac_boundary=float(np.sum(w * (env["flag"] == 2))),
                frac_focal=0.0, fail_mass=0.0, divergent_mass=0.0,
                AT_status="ok", n_fail=0)


def _norm_cdf(x):
    from math import erf
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))
