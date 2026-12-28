"""Zero-T envelope with tau-smoothed hinge (softplus) — used for the
two-step limit check of Milestone M1:

    beta -> infinity at fixed tau   (tau-envelope zero-T theory)
    tau  -> 0                       (exact ReLU zero-T theory)

The softplus objective  Psi_tau(u') = tau ln(1+e^{g/tau}) + ||u'||^2/(2c)
is smooth, so there is no satisfied/boundary regime split; the minimizer is
unique (for small c) and found by Newton from two deterministic starts.

For tau -> 0 this converges to the exact-ReLU envelope of zero_T_core.
"""

from __future__ import annotations

import numpy as np

from zero_T_core import g_of, grad_g, hess_g, _batched_solve3, ZeroTSolver

try:
    import torch
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


def _softplus(g, tau):
    a = g / tau
    return tau * np.where(a > 0, a + np.log1p(np.exp(-a)), np.log1p(np.exp(a)))


def _sigmoid(g, tau):
    # stable sigmoid: avoid exp overflow at extreme |g|/tau
    a = g / tau
    return np.where(a > 0.0, 1.0 / (1.0 + np.exp(-a)),
                    np.exp(a) / (1.0 + np.exp(a)))


def envelope_tau(zbar: np.ndarray, dF: float, c: float, tau: float,
                 max_newton: int = 25, single_start: bool = False,
                 rng_seed: int = 0) -> dict:
    """tau-envelope: min_u' [ softplus_tau(g(zbar+u')) + ||u'||^2/(2c) ].

    Multi-start damped Newton with per-row freezing; candidates validated by
    stationarity and second-order conditions and compared by the TRUE tau
    objective.  Failed rows return status=1 and NaN (no silent fallback).
    """
    n = zbar.shape[0]
    best_u = np.zeros((n, 3), dtype=zbar.dtype)
    best_psi = np.full(n, np.inf, dtype=zbar.dtype)
    best_res = np.full(n, np.inf, dtype=zbar.dtype)
    best_eig = np.full(n, np.inf, dtype=zbar.dtype)
    grad0 = grad_g(zbar)
    rng = np.random.default_rng(rng_seed)
    starts = [np.zeros_like(best_u)] if single_start \
        else [np.zeros_like(best_u), -c * grad0, c * grad0]
    if not single_start:
        for _ in range(10):
            d = rng.normal(size=(n, 3))
            d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
            starts.append(c * d)
    for uinit in starts:
        uk = uinit.copy()
        cv = np.zeros(n, dtype=bool)
        for _ in range(max_newton):
            z = zbar + uk
            g = g_of(z, dF)
            lam = _sigmoid(g, tau)
            gr = grad_g(z)
            Hg = hess_g(z)
            psi_grad = lam[:, None] * gr + uk / c
            rn = np.linalg.norm(psi_grad, axis=1)
            cv = rn < 1e-10 * (1.0 + np.linalg.norm(uk, axis=1))
            if np.all(cv):
                break
            psi_hess = (lam[:, None, None] * Hg
                        + (lam * (1.0 - lam) / tau)[:, None, None]
                        * gr[:, :, None] * gr[:, None, :]
                        + np.eye(3, dtype=z.dtype)[None] / c)
            du = -_batched_solve3(psi_hess, psi_grad)
            if not np.all(np.isfinite(du)):
                bad = ~np.all(np.isfinite(du), axis=1)
                du[bad] = -psi_grad[bad] * 0.5 * c
            active = ~cv
            # backtracking on psi (accept-frozen per row)
            step = np.ones(n)
            cur = _softplus(g, tau) + np.sum(uk * uk, axis=1) / (2.0 * c)
            accept = np.zeros(n, dtype=bool)
            for _ in range(10):
                pending = active & ~accept
                unew = uk + step[:, None] * du
                gnew = g_of(zbar + unew, dF)
                pnew = _softplus(gnew, tau) + np.sum(unew * unew, axis=1) / (2.0 * c)
                decr = pnew <= cur + 1e-12 * np.maximum(1.0, np.abs(cur))
                step_ok = decr & pending
                accept |= step_ok
                uk = np.where(step_ok[:, None], unew, uk)
                cur = np.where(step_ok, pnew, cur)
                step = np.where(pending & ~decr, 0.5 * step, step)
                if np.all(accept | ~active):
                    break
            # LM fallback: indefinite Hessian -> Newton direction is not a
            # descent direction; take a damped gradient step instead
            no_move = active & ~accept
            if np.any(no_move):
                uk = np.where(no_move[:, None], uk - 0.5 * c * psi_grad, uk)
        z = zbar + uk
        g = g_of(z, dF)
        lam = _sigmoid(g, tau)
        gr = grad_g(z)
        Hg = hess_g(z)
        psi = _softplus(g, tau) + np.sum(uk * uk, axis=1) / (2.0 * c)
        psi_grad = lam[:, None] * gr + uk / c
        rn = np.linalg.norm(psi_grad, axis=1) / (1.0 + np.linalg.norm(uk, axis=1))
        psi_hess = (lam[:, None, None] * Hg
                    + (lam * (1.0 - lam) / tau)[:, None, None]
                    * gr[:, :, None] * gr[:, None, :]
                    + np.eye(3, dtype=z.dtype)[None] / c)
        eig = np.full(n, np.inf)
        finite_rows = np.all(np.isfinite(psi_hess.reshape(n, -1)), axis=1)
        if np.any(finite_rows):
            try:
                eig[finite_rows] = np.linalg.eigvalsh(psi_hess[finite_rows])[:, 0]
            except np.linalg.LinAlgError:
                # pathological rows: eig stays inf -> acceptance rejects them
                pass
        ok = (rn < 3e-8) & (eig > -1e-10) & np.all(np.isfinite(uk), axis=1)
        better = ok & (psi <= best_psi + 1e-12 * np.maximum(1.0, np.abs(best_psi)))
        best_u = np.where(better[:, None], uk, best_u)
        best_psi = np.where(better, psi, best_psi)
        best_res = np.where(better, rn, best_res)
        best_eig = np.where(better, eig, best_eig)

    status = np.zeros(n, dtype=np.int8)
    failed = ~np.isfinite(best_psi)
    status[failed] = 1
    n_fallback = np.zeros(n, dtype=np.int8)

    # ---- heavy-exact warm-start fallback for failed rows (revision 14.1):
    # use the exact-ReLU envelope minimizer (the regression-validated global
    # candidate machinery) as the Newton start; no node is silently dropped.
    if np.any(failed):
        from zero_T_core import envelope as envelope_exact
        idx = np.flatnonzero(failed)
        # lean exact fallback (heavy t-grid is used only in the certified
        # regression path, not per-iteration in production)
        env_ex = envelope_exact(zbar[idx], dF, c)
        ok_ex = env_ex["status"] == 0
        if np.any(ok_ex):
            jj = idx[ok_ex]
            u0 = env_ex["u"][ok_ex]
            uk = u0.copy()
            # plain damped Newton from the exact minimizer (robust at the
            # hinge shell where backtracking stalls)
            for _ in range(100):
                z = zbar[jj] + uk
                g = g_of(z, dF)
                lam = _sigmoid(g, tau)
                gr = grad_g(z)
                Hg = hess_g(z)
                psi_grad = lam[:, None] * gr + uk / c
                rn = np.linalg.norm(psi_grad, axis=1) \
                    / (1.0 + np.linalg.norm(uk, axis=1))
                if np.all(rn < 3e-8):
                    break
                psi_hess = (lam[:, None, None] * Hg
                            + (lam * (1.0 - lam) / tau)[:, None, None]
                            * gr[:, :, None] * gr[:, None, :]
                            + np.eye(3, dtype=z.dtype)[None] / c)
                du = -_batched_solve3(psi_hess, psi_grad)
                if not np.all(np.isfinite(du)):
                    bad = ~np.all(np.isfinite(du), axis=1)
                    du[bad] = -psi_grad[bad] * 0.5 * c
                uk = uk + 0.8 * du
            z = zbar[jj] + uk
            g = g_of(z, dF)
            lam = _sigmoid(g, tau)
            gr = grad_g(z)
            Hg = hess_g(z)
            psi = _softplus(g, tau) + np.sum(uk * uk, axis=1) / (2.0 * c)
            psi_grad = lam[:, None] * gr + uk / c
            rn = np.linalg.norm(psi_grad, axis=1) / (1.0 + np.linalg.norm(uk, axis=1))
            psi_hess = (lam[:, None, None] * Hg
                        + (lam * (1.0 - lam) / tau)[:, None, None]
                        * gr[:, :, None] * gr[:, None, :]
                        + np.eye(3, dtype=z.dtype)[None] / c)
            eig = np.full(jj.size, np.inf)
            fr = np.all(np.isfinite(psi_hess.reshape(jj.size, -1)), axis=1)
            if np.any(fr):
                eig[fr] = np.linalg.eigvalsh(psi_hess[fr])[:, 0]
            ok2 = (rn < 3e-8) & (eig > -1e-10) & np.all(np.isfinite(uk), axis=1)
            jj2 = jj[ok2]
            best_u[jj2] = uk[ok2]
            best_psi[jj2] = psi[ok2]
            best_res[jj2] = rn[ok2]
            best_eig[jj2] = eig[ok2]
            n_fallback[jj2] = 1
            status[jj2] = 0
        # rows where even the exact warm start failed stay failed (status 1)

    failed2 = ~np.isfinite(best_psi)
    best_u[failed2] = np.nan
    best_psi[failed2] = np.nan

    zstar = zbar + best_u
    g = g_of(zstar, dF)
    lam = _sigmoid(g, tau)
    ghat = lam[:, None] * grad_g(zstar)
    ghat[failed2] = np.nan
    flag = np.ones(n, dtype=np.int8)
    return dict(ell=best_psi, u=best_u, zstar=zstar, ghat=ghat, flag=flag,
                status=status, kkt_res=best_res, n_fallback=n_fallback)


class ZeroTTauSolver:
    """Zero-T saddle solver for the tau-envelope (fixed tau)."""

    def __init__(self, m=1.0, delta=0.5, alpha=1.0, dF=1.0, lam=0.8,
                 tau=0.25, seed=0, n_samples=65536, n_gh=8, use_gh=False):
        self.m = m
        self.delta = delta
        self.alpha = alpha
        self.dF = dF
        self.lam = lam
        self.tau = tau
        self.seed = seed
        self.y = np.array([1.0, -1.0, 1.0])
        if use_gh:
            from zero_T_core import _gh_nodes3
            self.v, self.w = _gh_nodes3(n_gh)
        else:
            rng = np.random.default_rng(seed)
            self.v = rng.standard_normal((n_samples, 3))
            self.w = np.full(n_samples, 1.0 / n_samples)

    def saddle_map(self, x):
        M, q, chi = x
        c = self.delta ** 2 * chi
        if q <= 1e-14 or chi <= 1e-8:
            return np.full(3, np.nan), {}
        sqrt_q = np.sqrt(q)
        zbar = self.m * self.y[None, :] * M + self.delta * sqrt_q * self.v
        # production path (revision 14.1): multi-start with heavy-exact
        # fallback; NO dropping / zeroing / renormalization of failed nodes.
        env = envelope_tau(zbar, self.dF, c, self.tau, single_start=False)
        ok = env["status"] == 0
        n_fail = int(np.sum(~ok))
        fail_mass = float(np.sum(self.w[~ok])) if n_fail else 0.0
        n_fallback = int(np.sum(env["n_fallback"]))
        if n_fail:
            return np.full(3, np.nan), dict(status="integration_failed",
                                            n_fail=n_fail,
                                            fail_mass=fail_mass,
                                            n_fallback=n_fallback)
        ghat = env["ghat"]
        termM = float(np.sum(self.w * (ghat[:, 0] + ghat[:, 2] - ghat[:, 1])))
        termQ = float(np.sum(self.w * np.sum(self.v * ghat, axis=1)))
        termChi = float(np.sum(self.w * np.sum(env["u"] * env["u"], axis=1)))
        if not (np.isfinite(termM) and np.isfinite(termQ) and np.isfinite(termChi)):
            return np.full(3, np.nan), dict(status="integration_failed",
                                            n_fail=0, fail_mass=0.0,
                                            n_fallback=n_fallback)
        M_new = -self.alpha * self.m * chi * termM
        denom = self.lam + (self.alpha * self.delta / sqrt_q) * termQ
        chi_new = 1.0 / denom if denom > 0 else np.nan
        q_new = M_new ** 2 + (self.alpha / self.delta ** 2) * termChi
        e0 = (self.alpha * float(np.sum(self.w * env["ell"])) + self.lam * q / 2
              - (q - M ** 2) / (2.0 * chi))
        return np.array([M_new, q_new, chi_new]), dict(e0=e0, n_fail=0,
                                                       fail_mass=0.0,
                                                       n_fallback=n_fallback)

    def solve(self, x0=(1.5, 2.5, 1.25), max_iter=400, tol=1e-10, damping=0.5,
              anderson=4, min_M=0.01):
        """Damped/Anderson fixed-point iteration.

        Revision 14.2: the convergence decision uses ONLY the residual of
        the full map recomputed at the FINAL returned state (cycle-averaged
        when the iteration plateaus on a limit cycle, which is the honest
        deterministic-map protocol); e0/nFail/failMass/nFallback come from
        that same final-state map call (no stale iteration caches).
        """
        x = np.array(x0, dtype=float)
        x_prev = r_prev = None
        DX, DR = [], []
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
                    if Rpiv.shape[1] and abs(Rpiv[-1, -1]) > 1e-10:
                        gamma = np.linalg.solve(Rpiv, Q.T @ r)
                        x_and = x + r - (Xmat + Rmat) @ gamma
                        if not np.all(np.isfinite(x_and)) or \
                                np.linalg.norm(x_and - x) > 10 * (1 + np.linalg.norm(x)):
                            x_and = None
                except np.linalg.LinAlgError:
                    x_and = None
            x_new = (1.0 - eta) * x + eta * x_and if x_and is not None \
                else x + eta * r
            if np.any(~np.isfinite(x_new)):
                obs["status"] = "diverged"
                return x, False, it, np.inf, obs
            if residual > res_prev:
                if x_and is not None:
                    bad_and += 1
            else:
                bad_and = 0
            eta = damping
            x_prev, r_prev, res_prev = x.copy(), r.copy(), residual
            x = x_new
            if x[2] <= 0:
                obs["status"] = "chi_nonpositive"
                return x, False, it, np.inf, obs
            hist.append(x.copy())
            if residual < tol:
                break

        # final-state protocol (revision 14.2): if the iteration converged
        # (residual < tol at the last iterate) use that iterate directly;
        # otherwise average the trajectory tail (deterministic limit cycle)
        # as the best estimate.  Everything is recomputed by a fresh map
        # call at the chosen state.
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
        physical = (q >= M ** 2 - 1e-12) and (chi > 0) \
            and np.all(np.isfinite(x_avg))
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
