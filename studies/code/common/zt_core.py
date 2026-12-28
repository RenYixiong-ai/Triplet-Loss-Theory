"""zt_core.py -- LOCAL zero-temperature RS solver for the triplet-loss perceptron.

PROVENANCE (AGENTS.md rule 3 -- traceable local copy / wrapper)
---------------------------------------------------------------
Source A: limit_zero/code/zero_T_core.py
          sha256 4b184ce1f3454330ec2d09ed98dfbedeb9a5b6a6003af3fd700cb29a82595631
          functions copied essentially verbatim: g_of, grad_g, hess_g,
          _batched_solve3, and the Gauss-Hermite node convention of _gh_nodes3
          (adapted here to a tensor-product rule), plus the observables
          formulas rewritten in the current-manuscript notation.
Source B: limit_zero/code/zero_T_tau.py
          sha256 ce4237041de52ed9304f29e4009cb1a7add3605bf6fba583eaac331564b7ee2b
          the tau-softplus envelope minimiser (envelope_tau) and the
          damped/Anderson fixed-point driver (ZeroTTauSolver) are the
          templates for envelope_tau / ZeroTSolver below.

CHANGES made in this local copy (all deliberate, listed for traceability):
  1. Self-contained: the reference files import each other (zero_T_tau ->
     zero_T_core), which would write __pycache__ into the read-only
     limit_zero/ workspace.  Every numeric helper used here is therefore
     re-implemented / copied locally, so importing this module touches nothing
     outside this task directory.
  2. The heavy exact-ReLU warm-start fallback of zero_T_tau.envelope_tau
     (which calls zero_T_core.envelope, the tau -> 0 partition solver) is
     REPLACED by a self-contained eigenvalue-shifted damped Newton fallback
     (_fallback_refine).  Reason: the exact-ReLU solver belongs to a different
     (tau = 0) model and PLAN Sec. 3 forbids using it as the model here; the
     fallback is only a numerical aid and every returned row is still validated
     against the true tau = 0.25 objective, stationarity and curvature.
  3. The outer 3-D Gaussian average supports a tensor-product Gauss-Hermite
     rule of selectable order (n_gh) as the production path (the reference used
     Monte-Carlo with 65536 samples by default), so that integration precision
     can be certified by order refinement instead of being limited by MC noise.
     A Monte-Carlo mode is retained for cross-checks.
  4. Extra per-node bookkeeping (objective, stationarity, min curvature, which
     start produced the winner) and per-map bookkeeping (number of failed nodes
     and their quadrature weight mass) are returned so that no failed node can
     be silently dropped or renormalised.
  5. The fixed-point driver returns a full record including the residual
     recomputed at the FINAL returned state, the M >= 0 orientation step and an
     explicit physical-viability flag.

E5 CHANGE (2026-11-19, R2-Q8): saddle_map now accepts env_impl="exact", which
routes the single-triplet envelope through zt_exact.envelope (the exact-ReLU
tau=0 partition solver ported from zero_T_core.py) while keeping the same
saddle equations.  Used by E5-3 for the exact-hinge reference at tau=0.  The
tau=0 objective is a DIFFERENT model from the tau-smoothed one; results from
env_impl="exact" are never mixed with tau-smoothed rows in E5 outputs.

NOTATION (current manuscript, PLAN Sec. 3; rs_core.py uses the opposite Q/q!)
    q   : self-overlap                  (paper: Q;  rs_core.q)
    chi : beta (Q - q) limit            (c = Delta^2 chi)
    M   : class-mean alignment
    tau : softplus smoothing of the hinge; FIXED at 0.25

Envelope:
    ell*(zbar;chi) = min_u [ phi_tau(g(zbar+u)) + |u|^2 / (2 Delta^2 chi) ]
    ghat = -u* / (Delta^2 chi) = phi'_tau(g(z*)) grad g(z*)

Saddle equations:
    M/chi  = -alpha m E[ y1 (ghat1+ghat3) + y2 ghat2 ]
    1/chi  = lambda + (alpha Delta / sqrt(q)) E[ sum_i v_i ghat_i ]
    q - M^2 = (alpha / Delta^2) E[ |u*|^2 ]
"""
from __future__ import annotations

import math
import time

import numpy as np

# --------------------------------------------------------------------------
# local geometry of g  (Source A, verbatim)
# --------------------------------------------------------------------------
def g_of(z: np.ndarray, dF: float) -> np.ndarray:
    """z: (..., 3) -> g = (t1-t3)^2 - (t1-t2)^2 + dF,  t_i = tanh(z_i)."""
    t1 = np.tanh(z[..., 0])
    t2 = np.tanh(z[..., 1])
    t3 = np.tanh(z[..., 2])
    return (t1 - t3) ** 2 - (t1 - t2) ** 2 + dF


def grad_g(z: np.ndarray) -> np.ndarray:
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
    """z: (..., 3) -> Hessian d2g/dz_i dz_j (..., 3, 3)."""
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


def batched_solve3(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve A x = b for (n,3,3), (n,3) with a Tikhonov retry (Source A)."""
    try:
        return np.linalg.solve(A, b[..., None])[..., 0]
    except np.linalg.LinAlgError:
        A = A + 1e-9 * np.eye(3, dtype=A.dtype)[None]
        return np.linalg.solve(A, b[..., None])[..., 0]


def softplus_stable(g: np.ndarray, tau: float) -> np.ndarray:
    a = g / tau
    return tau * np.where(a > 0, a + np.log1p(np.exp(-np.abs(a))),
                          np.log1p(np.exp(-np.abs(a))))


def sigmoid_stable(g: np.ndarray, tau: float) -> np.ndarray:
    a = g / tau
    return np.where(a > 0.0, 1.0 / (1.0 + np.exp(-np.abs(a))),
                    np.exp(-np.abs(a)) / (1.0 + np.exp(-np.abs(a))))


# --------------------------------------------------------------------------
# quadrature
# --------------------------------------------------------------------------
def gh_nodes1(n: int):
    """Nodes/weights for the standard normal measure on R (Source A/B convention)."""
    x, w = np.polynomial.hermite.hermgauss(n)
    return math.sqrt(2.0) * x, w / math.sqrt(math.pi)


def gh_nodes3(n: int):
    """Tensor-product nodes/weights for the standard normal measure on R^3."""
    x1, w1 = gh_nodes1(n)
    grid = np.array(np.meshgrid(x1, x1, x1, indexing="ij")).reshape(3, -1).T
    w = np.prod(np.array(np.meshgrid(w1, w1, w1, indexing="ij")).reshape(3, -1).T,
                axis=1)
    return np.ascontiguousarray(grid), np.ascontiguousarray(w)


# --------------------------------------------------------------------------
# inner envelope:  min_u  phi_tau(g(zbar+u)) + |u|^2/(2c)
# --------------------------------------------------------------------------
def _psi(zbar, u, dF, c, tau):
    return softplus_stable(g_of(zbar + u, dF), tau) + np.sum(u * u, axis=1) / (2.0 * c)


def _psi_derivs(zbar, u, dF, c, tau):
    z = zbar + u
    g = g_of(z, dF)
    lam = sigmoid_stable(g, tau)
    gr = grad_g(z)
    Hg = hess_g(z)
    grad = lam[:, None] * gr + u / c
    hess = (lam[:, None, None] * Hg
            + (lam * (1.0 - lam) / tau)[:, None, None]
            * gr[:, :, None] * gr[:, None, :]
            + np.eye(3, dtype=z.dtype)[None] / c)
    return g, lam, gr, grad, hess


def _certify(zbar, u, dF, c, tau, res_tol=3e-8, curv_tol=-1e-10):
    """Stationarity + second-order + objective for a batch of candidates."""
    g, lam, gr, grad, hess = _psi_derivs(zbar, u, dF, c, tau)
    rn = np.linalg.norm(grad, axis=1) / (1.0 + np.linalg.norm(u, axis=1))
    n = zbar.shape[0]
    eig = np.full(n, np.inf)
    finite = np.all(np.isfinite(hess.reshape(n, -1)), axis=1)
    if np.any(finite):
        try:
            eig[finite] = np.linalg.eigvalsh(hess[finite])[:, 0]
        except np.linalg.LinAlgError:
            for i in np.flatnonzero(finite):
                try:
                    eig[i] = np.linalg.eigvalsh(hess[i])[0]
                except np.linalg.LinAlgError:
                    pass
    psi = _psi(zbar, u, dF, c, tau)
    ok = (rn < res_tol) & (eig > curv_tol) & np.all(np.isfinite(u), axis=1)
    return dict(psi=psi, rn=rn, eig=eig, ok=ok, grad=grad, hess=hess,
                g=g, lam=lam, gr=gr)


def _newton_run(zbar, u0, dF, c, tau, max_iter=25, res_tol=1e-10, backtrack=10,
                stall_limit=3):
    """Damped Newton with per-row backtracking on the TRUE tau objective.

    Rows that stop improving (the hinge/kink shell where backtracking stalls) are
    frozen after 'stall_limit' consecutive non-decreasing steps; they are still
    certified afterwards, so freezing can only save work, never silently accept
    a bad node.
    """
    u = u0.copy()
    n = zbar.shape[0]
    stalled = np.zeros(n, dtype=np.int32)
    prev = np.full(n, np.inf)
    for _ in range(max_iter):
        _, _, _, grad, hess = _psi_derivs(zbar, u, dF, c, tau)
        rn = np.linalg.norm(grad, axis=1)
        cv = rn < res_tol * (1.0 + np.linalg.norm(u, axis=1))
        if np.all(cv):
            break
        cur_pre = _psi(zbar, u, dF, c, tau)
        stalled += (cur_pre >= prev * (1.0 - 1e-14)).astype(np.int32)
        prev = np.minimum(prev, cur_pre)
        if np.all(cv | (stalled >= stall_limit)):
            break
        du = -batched_solve3(hess, grad)
        bad = ~np.all(np.isfinite(du), axis=1)
        if np.any(bad):
            du[bad] = -grad[bad] * 0.5 * c
        cur = _psi(zbar, u, dF, c, tau)
        active = ~cv
        step = np.ones(n)
        accept = np.zeros(n, dtype=bool)
        for _bt in range(backtrack):
            pending = active & ~accept
            if not np.any(pending):
                break
            unew = u + step[:, None] * du
            pnew = _psi(zbar, unew, dF, c, tau)
            decr = pnew <= cur + 1e-12 * np.maximum(1.0, np.abs(cur))
            take = decr & pending
            accept |= take
            u = np.where(take[:, None], unew, u)
            cur = np.where(take, pnew, cur)
            step = np.where(pending & ~decr, 0.5 * step, step)
        no_move = active & ~accept
        if np.any(no_move):
            u = np.where(no_move[:, None], u - 0.5 * c * grad, u)
    return u


def _fallback_refine(zbar, u0, dF, c, tau, max_iter=200):
    """Eigenvalue-shifted damped Newton (Hessian may be indefinite).

    Replaces the reference implementation's exact-ReLU (tau = 0) warm start; it
    is model-agnostic and stays inside the tau = 0.25 problem.
    """
    u = u0.copy()
    eye = np.eye(3)[None]
    for _ in range(max_iter):
        _, _, _, grad, hess = _psi_derivs(zbar, u, dF, c, tau)
        rn = np.linalg.norm(grad, axis=1) / (1.0 + np.linalg.norm(u, axis=1))
        if np.all(rn < 3e-9):
            break
        ev = np.linalg.eigvalsh(hess)
        shift = np.maximum(0.0, 1.0 - ev[:, 0])
        step = batched_solve3(hess + shift[:, None, None] * eye, grad)
        cur = _psi(zbar, u, dF, c, tau)
        alpha = np.ones(zbar.shape[0])
        moved = np.zeros(zbar.shape[0], dtype=bool)
        for _bt in range(60):
            pending = ~moved
            if not np.any(pending):
                break
            unew = u - alpha[:, None] * step
            pnew = _psi(zbar, unew, dF, c, tau)
            good = (pnew <= cur) & pending
            u = np.where(good[:, None], unew, u)
            moved |= good
            alpha = np.where(pending & ~good, 0.5 * alpha, alpha)
        if not np.any(moved):
            break
    return u


def envelope_tau(zbar, dF, c, tau, seed=0, res_tol=3e-8, curv_tol=-1e-10,
                 n_random=10, max_newton=25):
    """Minimise the tau-softplus Moreau envelope node by node (multi-start).

    Returns per node: objective, minimiser u, ghat, stationarity residual,
    smallest curvature eigenvalue, the index of the winning start, and a status
    (0 = certified, 1 = failed).  Failed nodes come back as NaN and are never
    dropped or renormalised by the caller.
    """
    n = zbar.shape[0]
    best_u = np.zeros((n, 3))
    best_psi = np.full(n, np.inf)
    best_res = np.full(n, np.inf)
    best_eig = np.full(n, np.inf)
    best_start = np.full(n, -1, dtype=np.int16)

    grad0 = grad_g(zbar)
    rng = np.random.default_rng(seed)
    starts = [np.zeros((n, 3)), -c * grad0, c * grad0]
    for _ in range(n_random):
        d = rng.normal(size=(n, 3))
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        starts.append(c * d)

    for si, uinit in enumerate(starts):
        uk = _newton_run(zbar, uinit, dF, c, tau, max_iter=max_newton)
        cert = _certify(zbar, uk, dF, c, tau, res_tol, curv_tol)
        better = cert["ok"] & (cert["psi"] <= best_psi + 1e-12 * np.maximum(1.0, np.abs(best_psi)))
        best_u = np.where(better[:, None], uk, best_u)
        best_psi = np.where(better, cert["psi"], best_psi)
        best_res = np.where(better, cert["rn"], best_res)
        best_eig = np.where(better, cert["eig"], best_eig)
        best_start = np.where(better, si, best_start)

    failed = ~np.isfinite(best_psi)
    n_fb = 0
    if np.any(failed):
        idx = np.flatnonzero(failed)
        g0 = grad0[idx]
        fbinit = [np.zeros((idx.size, 3))]
        for s in (0.25, 1.0, 4.0, 0.5, 2.0):
            fbinit.append(-s * c * g0)
        for k, u0 in enumerate(fbinit):
            uk = _fallback_refine(zbar[idx], u0, dF, c, tau)
            cert = _certify(zbar[idx], uk, dF, c, tau, res_tol, curv_tol)
            better = cert["ok"] & (cert["psi"] <= best_psi[idx] + 1e-12)
            jj = idx[better]
            best_u[jj] = uk[better]
            best_psi[jj] = cert["psi"][better]
            best_res[jj] = cert["rn"][better]
            best_eig[jj] = cert["eig"][better]
            best_start[jj] = 100 + k
            n_fb += 1

    failed = ~np.isfinite(best_psi)
    status = np.where(failed, 1, 0).astype(np.int8)
    u = best_u.copy()
    u[failed] = np.nan
    zstar = zbar + u
    g = g_of(zstar, dF)
    lam = sigmoid_stable(g, tau)
    ghat = lam[:, None] * grad_g(zstar)
    ghat[failed] = np.nan
    return dict(u=u, zstar=zstar, ghat=ghat, psi=best_psi, status=status,
                kkt_res=best_res, min_eig=best_eig, start_id=best_start,
                n_fallback=int(n_fb), n_fail=int(np.sum(failed)))


# --------------------------------------------------------------------------
# zero-T saddle point solver (fixed tau)
# --------------------------------------------------------------------------
class ZeroTSolver:
    """Zero-temperature RS saddle solver at fixed tau (PLAN Sec. 3.1)."""

    def __init__(self, m=1.0, delta=0.5, alpha=0.3, dF=1.0, lam=0.8,
                 tau=0.25, n_gh=12, seed=0, mode="gh", n_mc=1 << 18,
                 v=None, w=None, env_impl="fast", env_seed=0, env_kw=None):
        self.m = float(m)
        self.delta = float(delta)
        self.alpha = float(alpha)
        self.dF = float(dF)
        self.lam = float(lam)
        self.tau = float(tau)
        self.seed = int(seed)
        self.n_gh = int(n_gh)
        self.mode = mode
        self.y = np.array([1.0, -1.0, 1.0])
        self.env_impl = env_impl
        self.env_seed = int(env_seed)
        self.env_kw = dict(env_kw or {})
        if v is not None:
            # FROZEN node set supplied by the caller (production path): the map is
            # then a deterministic function of x alone.
            self.v = np.ascontiguousarray(v, dtype=float)
            self.w = (np.full(self.v.shape[0], 1.0 / self.v.shape[0])
                      if w is None else np.ascontiguousarray(w, dtype=float))
            self.mode = "frozen"
        elif mode == "gh":
            self.v, self.w = gh_nodes3(self.n_gh)
        elif mode == "mc":
            rng = np.random.default_rng(seed)
            self.v = rng.standard_normal((n_mc, 3))
            self.w = np.full(n_mc, 1.0 / n_mc)
        else:
            raise ValueError("mode must be 'gh', 'mc' or v=...")
        self.n_eval = 0
        self.last_env = None

    def saddle_map(self, x, seed=None):
        """One evaluation of the zero-T saddle map F(x), x = (M, q, chi)."""
        M, q, chi = float(x[0]), float(x[1]), float(x[2])
        diag = {"n_fail": 0, "fail_mass": 0.0, "n_fallback": 0, "map_ok": False}
        if not np.all(np.isfinite([M, q, chi])) or not (q > 1e-14) or not (chi > 1e-10):
            diag["status"] = "invalid_state"
            return np.full(3, np.nan), diag
        c = self.delta ** 2 * chi
        sqrt_q = math.sqrt(q)
        zbar = self.m * self.y[None, :] * M + self.delta * sqrt_q * self.v
        eseed = self.env_seed if seed is None else seed
        if self.env_impl == "fast":
            from zt_quad import envelope_fast
            env = envelope_fast(zbar, self.dF, c, self.tau, seed=eseed,
                                **self.env_kw)
        elif self.env_impl == "exact":
            # E5 (R2-Q8): exact-ReLU (tau = 0) envelope.  tau is ignored in
            # the envelope itself; the saddle equations are identical.
            # Two-tier robustness (E5-1b fix of the historical 73-76/4096
            # failures): light pass first; nodes still failed are retried
            # with the heavy t-grid global search (per-node, on failures
            # only).  Remaining failures are counted and abort the map, so
            # nothing is silently dropped.
            from zt_exact import envelope as envelope_exact
            env_ex = envelope_exact(zbar, self.dF, c, rng_seed=eseed,
                                    **self.env_kw)
            if env_ex["status"].any():
                bad = env_ex["status"] != 0
                kw = dict(self.env_kw)
                kw.pop("heavy", None)
                env_h = envelope_exact(zbar[bad], self.dF, c, rng_seed=eseed,
                                       heavy=True, **kw)
                ok_h = env_h["status"] == 0
                if np.any(ok_h):
                    jj = np.flatnonzero(bad)[ok_h]
                    for k in ("ell", "u", "zstar", "ghat", "flag", "status",
                              "kkt_res", "g_res", "n_cand"):
                        env_ex[k][jj] = env_h[k][ok_h]
            env = dict(u=env_ex["u"], ghat=env_ex["ghat"], psi=env_ex["ell"],
                       status=env_ex["status"], kkt_res=env_ex["kkt_res"],
                       min_eig=np.nan, start_id=env_ex["flag"],
                       n_fallback=0, n_fail=int(np.sum(env_ex["status"] != 0)),
                       flag=env_ex["flag"], g_res=env_ex["g_res"],
                       n_cand=env_ex["n_cand"])
        else:
            env = envelope_tau(zbar, self.dF, c, self.tau, seed=eseed,
                               **self.env_kw)
        self.last_env = env
        self.n_eval += 1
        diag["n_fail"] = env["n_fail"]
        diag["n_fallback"] = env["n_fallback"]
        if env["n_fail"]:
            diag["fail_mass"] = float(np.sum(self.w[env["status"] != 0]))
            diag["status"] = "integration_failed"
            return np.full(3, np.nan), diag
        ghat = env["ghat"]
        termM = float(np.sum(self.w * (ghat[:, 0] + ghat[:, 2] - ghat[:, 1])))
        termQ = float(np.sum(self.w * np.sum(self.v * ghat, axis=1)))
        termChi = float(np.sum(self.w * np.sum(env["u"] * env["u"], axis=1)))
        if not (np.isfinite(termM) and np.isfinite(termQ) and np.isfinite(termChi)):
            diag["status"] = "integration_failed"
            return np.full(3, np.nan), diag
        M_new = -self.alpha * self.m * chi * termM
        denom = self.lam + (self.alpha * self.delta / sqrt_q) * termQ
        if not (denom > 0.0):
            diag["status"] = "chi_denominator_nonpositive"
            diag["denom"] = float(denom)
            return np.full(3, np.nan), diag
        chi_new = 1.0 / denom
        q_new = M_new ** 2 + (self.alpha / self.delta ** 2) * termChi
        diag.update(termM=termM, termQ=termQ, termChi=termChi, denom=denom,
                    map_ok=True, status="ok",
                    ell_mean=float(np.sum(self.w * env["psi"])))
        return np.array([M_new, q_new, chi_new]), diag

    def solve(self, x0=(0.5, 1.2, 0.2), max_iter=200, tol=1e-10, damping=1.0,
              anderson=8, anderson_from=0.05, eta_floor=0.5):
        """Damped / Anderson fixed-point iteration.

        Damping schedule (tuned against this map, see tmp/probe8.py): the
        relaxation is allowed up to 1.0 and is never driven below eta_floor by
        small residual wobbles -- an earlier "halve on any increase" monitor
        collapsed eta to 0.05 and pinned the residual at ~1e-3, which is a
        property of the monitor, not of the map (the frozen-node map is smooth:
        |dF|/delta is constant to delta = 1e-10, see tmp/probe6.py).

        The convergence decision uses ONLY the residual of the full map
        recomputed at the FINAL returned state (PLAN Sec. 5.1).
        """
        x = np.array(x0, dtype=float)
        x_prev = r_prev = None
        DX, DR = [], []
        res_prev = np.inf
        eta = damping
        obs = {}
        traj = [x.copy()]
        res_hist = []
        n_eval0 = self.n_eval
        t0 = time.time()
        it = 0
        for it in range(max_iter):
            F, obs = self.saddle_map(x)
            if not np.all(np.isfinite(F)):
                return self._record(x, False, it + 1, np.inf, obs, res_hist,
                                    n_eval0, t0)
            r = F - x
            residual = float(np.linalg.norm(r) / (1.0 + np.linalg.norm(x)))
            res_hist.append(residual)
            x_and = None
            # Anderson is only engaged in the polishing phase: on this map a
            # cold Anderson start provokes a limit cycle that costs hundreds of
            # extra map evaluations (measured), while the plain damped sweep
            # converges monotonically with ratio ~ 1 - damping.
            if (anderson and residual < anderson_from and r_prev is not None
                    and np.all(np.isfinite(x_prev))):
                DX.append(x - x_prev)
                DR.append(r - r_prev)
                if len(DX) > anderson:
                    DX.pop(0)
                    DR.pop(0)
                Rmat = np.stack(DR, axis=1)
                Xmat = np.stack(DX, axis=1)
                try:
                    Qm, Rp = np.linalg.qr(Rmat)
                    if Rp.shape[1] and abs(Rp[-1, -1]) > 1e-12:
                        gam = np.linalg.solve(Rp, Qm.T @ r)
                        cand = x + r - (Xmat + Rmat) @ gam
                        if np.all(np.isfinite(cand)) and np.linalg.norm(cand - x) < 10.0 * (1.0 + np.linalg.norm(x)):
                            x_and = cand
                except np.linalg.LinAlgError:
                    x_and = None
            x_new = (1.0 - eta) * x + eta * x_and if x_and is not None else x + eta * r
            if not np.all(np.isfinite(x_new)):
                return self._record(x, False, it + 1, np.inf, obs, res_hist,
                                    n_eval0, t0)
            if residual > 2.0 * res_prev:
                eta = max(0.2, eta * 0.5)
            elif residual > 1.10 * res_prev:
                eta = max(eta_floor, eta * 0.8)
            else:
                eta = min(damping, eta * 1.1)
            x_prev, r_prev, res_prev = x.copy(), r.copy(), residual
            x = x_new
            if x[2] <= 0.0:
                obs = dict(obs, status="chi_nonpositive")
                return self._record(x, False, it + 1, np.inf, obs, res_hist,
                                    n_eval0, t0)
            traj.append(x.copy())
            if residual < tol:
                break

        F2, obs2 = self.saddle_map(x)
        if np.all(np.isfinite(F2)):
            res_final = float(np.linalg.norm(F2 - x) / (1.0 + np.linalg.norm(x)))
        else:
            res_final = np.inf
        obs2 = dict(obs2)
        obs2["res_recheck"] = res_final
        return self._record(x, res_final < tol, it + 1, res_final, obs2,
                            res_hist, n_eval0, t0)

    def _record(self, x, ok, n_iter, res_final, obs, res_hist, n_eval0, t0):
        M, q, chi = float(x[0]), float(x[1]), float(x[2])
        finite = bool(np.all(np.isfinite(x)))
        physical = bool(finite and (chi > 0.0) and (q >= M * M - 1e-10) and (q > 0.0))
        obs = dict(obs)
        obs.update(converged=bool(ok and physical and obs.get("n_fail", 0) == 0),
                   n_iter=int(n_iter), residual=float(res_final),
                   M=M, q=q, chi=chi, physical=physical,
                   n_eval=int(self.n_eval - n_eval0),
                   wall_s=float(time.time() - t0),
                   res_history_tail=[float(v) for v in res_hist[-8:]])
        return dict(x=(M, q, chi), converged=obs["converged"], status=obs["status"],
                    residual=float(res_final), n_iter=int(n_iter), obs=obs)


# --------------------------------------------------------------------------
# observables (PLAN Sec. 3.2)
# --------------------------------------------------------------------------
def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def zeroT_observables(M, q, m=1.0, delta=0.5, n_gh=240):
    """kappa, Acc, mu, nu, D_-^2, D_+^2 at zero temperature (Q_inf = q_inf)."""
    if not np.isfinite(M) or not np.isfinite(q) or q <= 0.0:
        return dict(kappa=np.nan, Acc=np.nan, mu=np.nan, nu=np.nan,
                    Dm2=np.nan, Dp2=np.nan)
    u, w = gh_nodes1(n_gh)
    t = np.tanh(m * M + delta * math.sqrt(q) * u)
    mu = float(np.sum(w * t))
    nu = float(np.sum(w * t * t))
    Dm2 = 2.0 * (nu + mu * mu)
    Dp2 = 2.0 * (nu - mu * mu)
    kappa = m * M / math.sqrt(q)
    return dict(kappa=float(kappa), Acc=float(norm_cdf(kappa / delta)),
                mu=float(mu), nu=float(nu),
                Dm2=float(Dm2), Dp2=float(Dp2))


def kappa_of(M, q, m=1.0):
    return m * M / math.sqrt(q)
