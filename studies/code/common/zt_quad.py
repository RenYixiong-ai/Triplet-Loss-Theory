"""zt_quad.py -- quadrature layer for the local zero-T solver.

Why this module exists (measured; raw diagnostics in tmp/, summary in logs/)
---------------------------------------------------------------------------
The zero-T saddle map needs three 3-D Gaussian averages

    termM    = E_v[ ghat_1 + ghat_3 - ghat_2 ]
    termQ    = E_v[ sum_i v_i ghat_i ]
    termChi  = E_v[ |u*|^2 ]

with ghat = sigmoid(g(z*)/tau) grad g(z*), z* = argmin_u [phi_tau(g(zbar+u)) +
|u|^2/(2c)], zbar = m y M + Delta sqrt(q) v and c = Delta^2 chi.

The integrands are determined by the proximal map of phi_tau(g), i.e. by a
projection onto the curved surface g = 0: their gradient is discontinuous on the
medial axis of that surface (where the projection switches branch), and ~89% of
the Gaussian quadrature weight sits in the softplus transition layer
|g(z*)| < tau.  MEASURED CONSEQUENCE: tensor-product Gauss-Hermite orders
n = 6, 8, 10, 12, 16, 20, 24, 28, 32 give

    termM = -0.378 -0.672 -0.583 -0.574 -0.474 -0.449 -0.533 -0.545 -0.519

i.e. no convergence at all, whereas plain Monte-Carlo with 65536 nodes gives
-0.5374, -0.5366, -0.5310 from three independent seeds (+-0.003).  Gauss-Hermite
is therefore NOT the production rule here.  A scrambled Sobol / Monte-Carlo node
set with an explicitly estimated statistical error is used instead, and the
quadrature error is certified by comparing INDEPENDENT node sets rather than by
order refinement.  This mirrors the already documented finite-beta finding of the
neighbouring task (../rs_alpha_0p3/logs/quadrature_convergence.md).

Node sets are frozen before the fixed-point iteration, so the map stays a
deterministic function of (M, q, chi) and the 1e-10 residual criterion of
PLAN Sec. 5.1 remains meaningful; the frozen-node bias is measured and reported
separately.

E5 CHANGE (2026-11-19, R2-Q8): envelope_fast now adds an exact-ReLU
(zt_exact.envelope) warm-start tier for rows still failed after the
eigenvalue-shifted Newton fallback.  This restores the reference
zero_T_tau.py behaviour and is required at small tau (tau <= 0.1), where the
softplus envelope stiffens toward the ReLU envelope; the tier is a numerical
aid only and every returned row is re-certified against the TRUE tau
objective.  See the inline comment at the fallback site.
"""
from __future__ import annotations

import math

import numpy as np

from zt_core import (g_of, grad_g, batched_solve3, softplus_stable,
                     sigmoid_stable, _fallback_refine)

EYE3 = np.eye(3)
Y3 = np.array([1.0, -1.0, 1.0])


# --------------------------------------------------------------------------
# node sets
# --------------------------------------------------------------------------
def nodes_gh(n):
    x, w = np.polynomial.hermite.hermgauss(n)
    x = math.sqrt(2.0) * x
    w = w / math.sqrt(math.pi)
    grid = np.array(np.meshgrid(x, x, x, indexing="ij")).reshape(3, -1).T
    ww = np.prod(np.array(np.meshgrid(w, w, w, indexing="ij")).reshape(3, -1).T, axis=1)
    return np.ascontiguousarray(grid), np.ascontiguousarray(ww)


def nodes_mc(n, seed):
    rng = np.random.default_rng(int(seed))
    n = int(n)
    return rng.standard_normal((n, 3)), np.full(n, 1.0 / n)


def nodes_sobol(n, seed):
    """Scrambled Sobol points mapped to the standard normal by the inverse CDF."""
    from scipy.stats import qmc
    from scipy.special import ndtri
    n = int(n)
    s = qmc.Sobol(d=3, scramble=True, seed=int(seed))
    u = s.random(n)
    u = np.clip(u, 1e-12, 1.0 - 1e-12)
    return ndtri(u), np.full(n, 1.0 / n)


def make_nodes(kind, n, seed):
    if kind == "gh":
        return nodes_gh(n)
    if kind == "mc":
        return nodes_mc(n, seed)
    if kind == "sobol":
        return nodes_sobol(n, seed)
    raise ValueError("unknown quadrature kind: %r" % (kind,))


# --------------------------------------------------------------------------
# fast envelope (single-pass geometry, subset backtracking)
# --------------------------------------------------------------------------
def _geom(z):
    """g (without dF), grad g and hess g from one set of tanh evaluations."""
    t1 = np.tanh(z[..., 0])
    t2 = np.tanh(z[..., 1])
    t3 = np.tanh(z[..., 2])
    s1 = 1.0 - t1 * t1
    s2 = 1.0 - t2 * t2
    s3 = 1.0 - t3 * t3
    g = (t1 - t3) ** 2 - (t1 - t2) ** 2
    gr = np.empty(z.shape, dtype=z.dtype)
    gr[..., 0] = 2.0 * s1 * (t2 - t3)
    gr[..., 1] = 2.0 * s2 * (t1 - t2)
    gr[..., 2] = 2.0 * s3 * (t3 - t1)
    H = np.empty(z.shape[:-1] + (3, 3), dtype=z.dtype)
    H[..., 0, 0] = -4.0 * t1 * (t2 - t3) * s1
    H[..., 1, 1] = -2.0 * s2 * s2 - 4.0 * t2 * (t1 - t2) * s2
    H[..., 2, 2] = 2.0 * s3 * s3 - 4.0 * t3 * (t3 - t1) * s3
    H[..., 0, 1] = H[..., 1, 0] = 2.0 * s1 * s2
    H[..., 0, 2] = H[..., 2, 0] = -2.0 * s1 * s3
    H[..., 1, 2] = H[..., 2, 1] = 0.0
    return g, gr, H


def _psi_of(zb, dF, c, tau, u):
    g, _, _ = _geom(zb + u)
    return softplus_stable(g + dF, tau) + np.sum(u * u, axis=1) / (2.0 * c)


def _derivs(zb, dF, c, tau, u):
    g, gr, H = _geom(zb + u)
    g = g + dF
    lam = sigmoid_stable(g, tau)
    grad = lam[:, None] * gr + u / c
    hess = (lam[:, None, None] * H
            + ((lam * (1.0 - lam) / tau)[:, None, None]
               * gr[:, :, None] * gr[:, None, :])
            + EYE3[None] / c)
    return g, lam, gr, grad, hess


def _newton_fast(zb, u0, dF, c, tau, max_iter=18, res_tol=1e-11, bt=10,
                 stall_limit=2):
    u = np.array(u0, dtype=float, copy=True)
    n = zb.shape[0]
    stalled = np.zeros(n, dtype=np.int32)
    prev = np.full(n, np.inf)
    for _ in range(max_iter):
        g, lam, gr, grad, hess = _derivs(zb, dF, c, tau, u)
        rn = np.linalg.norm(grad, axis=1)
        cv = rn < res_tol * (1.0 + np.linalg.norm(u, axis=1))
        if np.all(cv):
            break
        cur = softplus_stable(g, tau) + np.sum(u * u, axis=1) / (2.0 * c)
        better = cur < prev * (1.0 - 1e-15)
        stalled = np.where(better, 0, stalled + 1)
        prev = np.minimum(prev, cur)
        if np.all(cv | (stalled >= stall_limit)):
            break
        du = -batched_solve3(hess, grad)
        bad = ~np.all(np.isfinite(du), axis=1)
        if np.any(bad):
            du[bad] = -grad[bad] * 0.5 * c
        idx = np.flatnonzero(~cv)
        sub_u = u[idx]
        sub_du = du[idx]
        sub_cur = cur[idx]
        sub_zb = zb[idx]
        step = np.ones(idx.size)
        active = np.ones(idx.size, dtype=bool)
        for _bt in range(bt):
            if not np.any(active):
                break
            unew = sub_u + step[:, None] * sub_du
            pnew = _psi_of(sub_zb, dF, c, tau, unew)
            ok = active & (pnew <= sub_cur + 1e-13 * np.maximum(1.0, np.abs(sub_cur)))
            sub_u = np.where(ok[:, None], unew, sub_u)
            sub_cur = np.where(ok, pnew, sub_cur)
            active = active & ~ok
            step = np.where(active, 0.5 * step, step)
        u[idx] = sub_u
        stuck = idx[active]
        if stuck.size:
            u[stuck] = u[stuck] - 0.5 * c * grad[stuck]
    return u


def _certify_fast(zb, dF, c, tau, u, res_tol=3e-8, curv_tol=-1e-10):
    g, lam, gr, grad, hess = _derivs(zb, dF, c, tau, u)
    rn = np.linalg.norm(grad, axis=1) / (1.0 + np.linalg.norm(u, axis=1))
    n = zb.shape[0]
    eig = np.full(n, np.inf)
    fin = np.all(np.isfinite(hess.reshape(n, -1)), axis=1)
    if np.any(fin):
        try:
            eig[fin] = np.linalg.eigvalsh(hess[fin])[:, 0]
        except np.linalg.LinAlgError:
            for i in np.flatnonzero(fin):
                try:
                    eig[i] = np.linalg.eigvalsh(hess[i])[0]
                except np.linalg.LinAlgError:
                    pass
    psi = softplus_stable(g, tau) + np.sum(u * u, axis=1) / (2.0 * c)
    ok = (rn < res_tol) & (eig > curv_tol) & np.all(np.isfinite(u), axis=1)
    return psi, rn, eig, ok, g, lam, gr


START_RADII = (0.5, 1.0, 2.0, 4.0)


def envelope_fast(zb, dF, c, tau, seed=0, n_random=20, max_newton=25,
                  res_tol=3e-8, curv_tol=-1e-10, radii=None):
    """Multi-start minimisation of the tau envelope.

    Same contract as zt_core.envelope_tau: per-node objective, minimiser, ghat,
    stationarity residual, minimum curvature eigenvalue, winning start index and
    a status flag.  Failed nodes are returned as NaN and are never dropped or
    renormalised by the caller.
    """
    n = zb.shape[0]
    grad0 = grad_g(zb)
    rng = np.random.default_rng(seed)
    radii = tuple(START_RADII if radii is None else radii)
    starts = [np.zeros((n, 3)), -c * grad0, c * grad0]
    # Random directions on a RADIUS LADDER: the optimum |u*| can be several
    # times c, and a single-radius cloud converges much more slowly
    # (measured: 8 starts at r=c leave +2.7e-3 in termM, while 16 starts spread
    # over r in {0.5,1,2,4}c reach the 35-start baseline; see tmp/diag10).
    for k in range(int(n_random)):
        d = rng.normal(size=(n, 3))
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        starts.append(c * radii[k % len(radii)] * d)

    best_u = np.zeros((n, 3))
    best_psi = np.full(n, np.inf)
    best_res = np.full(n, np.inf)
    best_eig = np.full(n, np.inf)
    best_start = np.full(n, -1, dtype=np.int16)
    n_fb = 0
    for si, u0 in enumerate(starts):
        uk = _newton_fast(zb, u0, dF, c, tau, max_iter=max_newton)
        psi, rn, eig, ok, g, lam, gr = _certify_fast(zb, dF, c, tau, uk,
                                                      res_tol, curv_tol)
        better = ok & (psi <= best_psi + 1e-13 * np.maximum(1.0, np.abs(best_psi)))
        best_u = np.where(better[:, None], uk, best_u)
        best_psi = np.where(better, psi, best_psi)
        best_res = np.where(better, rn, best_res)
        best_eig = np.where(better, eig, best_eig)
        best_start = np.where(better, si, best_start)

    failed = ~np.isfinite(best_psi)
    if np.any(failed):
        idx = np.flatnonzero(failed)
        for k, s in enumerate((0.0, -0.25, -1.0, -4.0, 0.25, 1.0, 4.0)):
            u0 = (s * c * grad0[idx]) if s != 0.0 else np.zeros((idx.size, 3))
            uk = _fallback_refine(zb[idx], u0, dF, c, tau)
            psi, rn, eig, ok, g, lam, gr = _certify_fast(zb[idx], dF, c, tau, uk,
                                                          res_tol, curv_tol)
            better = ok & (psi <= best_psi[idx] + 1e-13)
            jj = idx[better]
            best_u[jj] = uk[better]
            best_psi[jj] = psi[better]
            best_res[jj] = rn[better]
            best_eig[jj] = eig[better]
            best_start[jj] = 100 + k
            n_fb += 1
    failed = ~np.isfinite(best_psi)
    # E5 (R2-Q8) tier: exact-ReLU warm start for rows still failed.  This is
    # the restoration of the reference implementation's heavy-exact fallback
    # (zero_T_tau.envelope_tau -> zero_T_core.envelope, removed in the E2 port
    # because E2 was fixed-tau=0.25).  It is a NUMERICAL AID only: the exact
    # minimizer is used as the Newton start on the TRUE tau objective and the
    # result is re-certified against the tau objective below, so a wrong start
    # can never enter the returned row.
    if np.any(failed):
        from zt_exact import envelope as envelope_exact
        idx2 = np.flatnonzero(failed)
        env_ex = envelope_exact(zb[idx2], dF, c, rng_seed=seed)
        ok_ex = env_ex["status"] == 0
        if np.any(ok_ex):
            jj = idx2[ok_ex]
            uk = _newton_fast(zb[jj], env_ex["u"][ok_ex], dF, c, tau,
                              max_iter=60, res_tol=1e-11, bt=12)
            psi, rn, eig, ok, g, lam, gr = _certify_fast(zb[jj], dF, c, tau, uk,
                                                          res_tol, curv_tol)
            better = ok & (psi <= best_psi[jj] + 1e-13)
            kk = jj[better]
            best_u[kk] = uk[better]
            best_psi[kk] = psi[better]
            best_res[kk] = rn[better]
            best_eig[kk] = eig[better]
            best_start[kk] = 200
            n_fb += 1
    failed = ~np.isfinite(best_psi)
    u = best_u.copy()
    u[failed] = np.nan
    zstar = zb + u
    g = g_of(zstar, dF)
    lam = sigmoid_stable(g, tau)
    ghat = lam[:, None] * grad_g(zstar)
    ghat[failed] = np.nan
    return dict(u=u, zstar=zstar, ghat=ghat, psi=best_psi,
                status=np.where(failed, 1, 0).astype(np.int8),
                kkt_res=best_res, min_eig=best_eig, start_id=best_start,
                n_fail=int(np.sum(failed)), n_fallback=int(n_fb))


# --------------------------------------------------------------------------
# saddle-map integrals for a frozen node set
# --------------------------------------------------------------------------
def map_integrals(v, w, M, q, chi, dF, delta, m=1.0, tau=0.25, seed=0,
                  env="fast", **env_kw):
    """(termM, termQ, termChi, info) for the frozen node set (v, w)."""
    c = delta ** 2 * chi
    zbar = m * Y3[None, :] * M + delta * math.sqrt(q) * v
    if env == "fast":
        e = envelope_fast(zbar, dF, c, tau, seed=seed, **env_kw)
    else:
        from zt_core import envelope_tau
        e = envelope_tau(zbar, dF, c, tau, seed=seed, **env_kw)
    info = dict(n_fail=int(e["n_fail"]),
                n_fallback=int(e.get("n_fallback", 0)),
                fail_mass=float(np.sum(w[e["status"] != 0])))
    if e["n_fail"]:
        return np.nan, np.nan, np.nan, info
    gh = e["ghat"]
    termM = float(np.sum(w * (gh[:, 0] + gh[:, 2] - gh[:, 1])))
    termQ = float(np.sum(w * np.sum(v * gh, axis=1)))
    termChi = float(np.sum(w * np.sum(e["u"] ** 2, axis=1)))
    info.update(termM=termM, termQ=termQ, termChi=termChi,
                ell=float(np.sum(w * e["psi"])))
    return termM, termQ, termChi, info
