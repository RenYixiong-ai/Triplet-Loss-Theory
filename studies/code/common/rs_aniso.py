# =============================================================================
# rs_aniso.py -- finite-beta RS saddle point with a general covariance Sigma_0.
#
# Workspace: studies/code/common  (E8, R2-Q2).
# Derivation: ../../E8_anisotropic/notes/rs_anisotropic_derivation.md
#
# Model:
#     x = m y 1/N + (1/sqrt(N)) Sigma_0^{1/2} xi,  xi ~ N(0, I_N)
#   isotropic limit: Sigma_0 = Delta^2 I_N.
#
# Order parameters (main.tex convention):
#     M  = (1/N) sum_k w_k           (signal overlap)
#     Q  = (1/N) ||w||^2             (weight self-overlap / norm)
#     q  = (1/N) w^r . w^s  (r!=s)   (replica overlap)
#     R  = (1/N) w^T Sigma_0 w       (noise-metric self-overlap = Q_Sigma)
#     r  = (1/N) (w^r)^T Sigma_0 w^s (noise-metric replica overlap)
#   conjugates M^, R^, r^ are active; Q^ = q^ = 0 identically because the
#   energy term depends on (M, R, r) but not on (Q, q).
#
# Entropy sector (spectral sums over Sigma_0's eigenvalue support; A_j = beta*lam
#                 + (2 R^ - r^) lambda_j):
#     M = M^ sum_j s_j / A_j
#     q = M^^2 sum_j s_j/A_j^2  -  r^ sum_j w_j lambda_j/A_j^2
#     Q = q + sum_j w_j / A_j
#     r = M^^2 sum_j s_j lambda_j/A_j^2  -  r^ sum_j w_j lambda_j^2/A_j^2
#     R = r + sum_j w_j lambda_j / A_j
#
# Energy sector (local fields z_i = m y_i M + sqrt(r) v_i + sqrt(R-r) u_i):
#     M^ = -alpha beta m  E[ y1<H1+H3> + y2<H2> ]
#     R^ =  (alpha beta/2)  E< sum_i (H_ii - beta H_i^2) >
#     r^ = -alpha beta^2     E[ <H1>^2 + <H2>^2 + <H3>^2 ]
#
# The spectrum is supplied as parallel arrays:
#     lambd[j] : eigenvalue of Sigma_0
#     w[j]     : eigenvalue (density) weight, sum_j w[j] = 1   (empirical 1/N sum)
#     s[j]     : signal weight,           sum_j s[j] = 1       (c_k^2 / N sum)
# Isotropic Delta^2 I_N  ->  lambd=[Delta^2], w=[1], s=[1].
# Spike along signal      ->  two atoms (see E8 notes).
# =============================================================================

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass

import numpy as np

# Reuse numerical primitives from the isotropic solver (no copy of the solver
# algorithm itself; only quadrature / local-geometry helpers are shared).
# common/ has no __init__.py; scripts add this directory to sys.path and
# import the modules flat, so mirror that convention here.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ft_core import (  # noqa: E402
    gh_nodes1,
    gh_nodes3,
    g_of,
    softplus,
    local_quantities,
    _inv3,
    _chol3,
)


# ---------------------------------------------------------------------------
# spectrum container
# ---------------------------------------------------------------------------
@dataclass
class Spectrum:
    lambd: np.ndarray  # eigenvalues (positive)
    w: np.ndarray      # eigenvalue density weights (sum = 1)
    s: np.ndarray      # signal weights (sum = 1)

    def __post_init__(self):
        self.lambd = np.asarray(self.lambd, dtype=float)
        self.w = np.asarray(self.w, dtype=float)
        self.s = np.asarray(self.s, dtype=float)
        if self.lambd.shape != self.w.shape or self.lambd.shape != self.s.shape:
            raise ValueError("Spectrum arrays must have equal length")
        if np.any(self.lambd <= 0.0):
            raise ValueError("eigenvalues must be positive")

    @staticmethod
    def isotropic(delta2: float) -> "Spectrum":
        return Spectrum(np.array([delta2]), np.array([1.0]), np.array([1.0]))

    @staticmethod
    def two_scale(lo2: float, hi2: float, frac_hi: float,
                  signal_frac_hi: float) -> "Spectrum":
        """frac_hi = fraction of directions with eigenvalue hi2.
        signal_frac_hi = fraction of the signal energy on the high-noise block.
        (signal_frac_hi == frac_hi recovers the delocalised-signal case)."""
        return Spectrum(np.array([lo2, hi2]),
                        np.array([1.0 - frac_hi, frac_hi]),
                        np.array([1.0 - signal_frac_hi, signal_frac_hi]))

    @staticmethod
    def spike_signal(delta2: float, c: float, frac: float = 1e-3) -> "Spectrum":
        """Sigma_0 = Delta^2 I + c (1 1^T)/N  (spike along the signal).
        The spike eigenvalue is Delta^2 + c with weight frac -> 0, carrying all
        signal weight; the bulk is Delta^2.  frac is a small regulariser for the
        density weight (the physical limit is frac -> 0)."""
        return Spectrum(np.array([delta2 + c, delta2]),
                        np.array([frac, 1.0 - frac]),
                        np.array([1.0, 0.0]))

    @staticmethod
    def powerlaw(delta2: float, gamma: float, n: int = 800) -> "Spectrum":
        """Power-law spectrum lambda_k ~ k^{-gamma}, normalised to mean delta2,
        signal delocalised (s_j = w_j)."""
        k = np.arange(1, n + 1, dtype=float)
        lam = k ** (-gamma)
        lam = lam * (delta2 / np.mean(lam))
        w = np.full(n, 1.0 / n)
        return Spectrum(lam, w, w.copy())


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------
@dataclass
class AnisoParams:
    m: float = 1.0
    beta: float = 20.0
    lam: float = 0.8
    tau: float = 0.25
    alpha: float = 1.0
    dF: float = 1.0
    n_v: int = 9
    n_u: int = 4

    def as_dict(self) -> dict:
        d = dict(m=self.m, beta=self.beta, lam=self.lam, tau=self.tau,
                 alpha=self.alpha, dF=self.dF, n_v=self.n_v, n_u=self.n_u)
        return d


# ---------------------------------------------------------------------------
# solver
# ---------------------------------------------------------------------------
DEFAULT_X0 = (0.4, 0.3, 0.2, 0.1, 0.05)


class AnisoRSCore:
    """Fixed-point map for the anisotropic RS system (5 order parameters)."""

    def __init__(self, p: AnisoParams, spec: Spectrum):
        self.p = p
        self.spec = spec
        self.y = np.array([1.0, -1.0, 1.0])
        self.v, self.wv = gh_nodes3(p.n_v)
        self.xu, self.wu = gh_nodes3(p.n_u)
        self._w_star = None
        self.n_eval = 0

    # -- inner (u) integration around the Laplace point --------------------
    def _psi(self, zbar: np.ndarray, chi: float, w: np.ndarray) -> np.ndarray:
        p = self.p
        return p.beta * softplus(g_of(zbar + w, p.dF), p.tau) \
            + 0.5 * np.sum(w * w, axis=1) / chi

    def _psi_min(self, zbar: np.ndarray, chi: float, w0=None):
        p = self.p
        w = np.zeros_like(zbar) if w0 is None else w0.copy()
        psi = self._psi(zbar, chi, w)
        eye = np.eye(3)[None]
        for _ in range(45):
            z = zbar + w
            h, hgrad, hhess = local_quantities(z, p.dF, p.tau)
            grad = p.beta * hgrad + w / chi
            hess = p.beta * hhess + eye / chi
            ev = np.linalg.eigvalsh(hess)
            shift = np.maximum(0.0, 1.0 - ev[:, 0])
            step = np.einsum("nij,nj->ni", _inv3(hess + shift[:, None, None] * eye), grad)
            wn = w - step
            psin = self._psi(zbar, chi, wn)
            ok = psin <= psi
            if not np.all(ok):
                alpha = np.where(ok, 1.0, 0.5)
                for _bt in range(40):
                    wt = w - alpha[:, None] * step
                    psit = self._psi(zbar, chi, wt)
                    good = psit <= psi
                    if np.all(good | ok):
                        wn = np.where(good[:, None], wt, wn)
                        psin = np.where(good, psit, psin)
                        ok = ok | good
                        break
                    alpha = np.where(good, alpha, alpha * 0.5)
                    if np.all(alpha < 1e-12):
                        break
            w = np.where(ok[:, None], wn, w)
            psi = np.where(ok, psin, psi)
            if np.all(np.linalg.norm(w - (z - zbar), axis=1)
                      < 1e-11 * (1.0 + np.linalg.norm(w, axis=1))):
                break
        return w

    def _energy_stats(self, M: float, R: float, r: float) -> dict | None:
        p = self.p
        chi = R - r
        if chi <= 1e-14 or r < 0.0:
            return None
        zbar = p.m * self.y[None, :] * M + math.sqrt(max(r, 0.0)) * self.v
        w = self._psi_min(zbar, chi, self._w_star)
        self._w_star = w
        z = zbar + w
        h, hgrad, hhess = local_quantities(z, p.dF, p.tau)
        hess_psi = p.beta * hhess + np.eye(3)[None] / chi
        ev = np.linalg.eigvalsh(hess_psi)
        shift = np.maximum(0.0, 1e-10 - ev[:, 0])
        hess_psi = hess_psi + shift[:, None, None] * np.eye(3)[None]
        L = _chol3(_inv3(hess_psi))
        zq = z[:, None, :] + np.einsum("nij,uj->nui", L, self.xu)
        nv, nu = zq.shape[0], zq.shape[1]
        zflat = zq.reshape(-1, 3)
        h, hgrad, hhess = local_quantities(zflat, p.dF, p.tau)
        h = h.reshape(nv, nu)
        hgrad = hgrad.reshape(nv, nu, 3)
        hhess = hhess.reshape(nv, nu, 3, 3)
        quad = hgrad[:, :, :, None] * hgrad[:, :, None, :]
        wq = zq - zbar[:, None, :]
        logw = (-p.beta * h - 0.5 * np.sum(wq ** 2, axis=2) / chi
                + 0.5 * np.sum(self.xu ** 2, axis=1)[None, :])
        logw = logw - np.max(logw, axis=1, keepdims=True)
        wgt = np.exp(logw) * self.wu[None, :]
        norm = np.sum(wgt, axis=1)
        if not np.all(np.isfinite(norm)) or np.any(norm <= 0.0):
            return None
        avg_grad = np.einsum("nu,nui->ni", wgt, hgrad) / norm[:, None]
        avg_hess = np.einsum("nu,nuij->nij", wgt, hhess) / norm[:, None, None]
        avg_grad_outer = np.einsum("nu,nuij->nij", wgt, quad) / norm[:, None, None]
        wv = self.wv
        termM = float(np.sum(wv * (avg_grad[:, 0] + avg_grad[:, 2] - avg_grad[:, 1])))
        trace_term = np.trace(avg_hess, axis1=1, axis2=2) \
            - p.beta * np.trace(avg_grad_outer, axis1=1, axis2=2)
        termQh = float(np.sum(wv * trace_term))
        termQ = float(np.sum(wv * np.sum(avg_grad ** 2, axis=1)))
        Mh = -p.alpha * p.beta * p.m * termM
        Rh = p.alpha * p.beta * termQh / 2.0
        rh = -p.alpha * p.beta ** 2 * termQ
        return dict(Mh=Mh, Rh=Rh, rh=rh, termM=termM, termQh=termQh, termQ=termQ)

    # -- entropy sector ----------------------------------------------------
    def _entropy(self, Mh: float, Rh: float, rh: float) -> dict | None:
        p = self.p
        spec = self.spec
        A = p.beta * p.lam + (2.0 * Rh - rh) * spec.lambd
        if np.any(A <= 1e-14):
            return None
        invA = 1.0 / A
        invA2 = invA ** 2
        M_new = Mh * float(np.sum(spec.s * invA))
        q_new = Mh ** 2 * float(np.sum(spec.s * invA2)) \
            - rh * float(np.sum(spec.w * spec.lambd * invA2))
        Q_new = q_new + float(np.sum(spec.w * invA))
        r_new = Mh ** 2 * float(np.sum(spec.s * spec.lambd * invA2)) \
            - rh * float(np.sum(spec.w * spec.lambd ** 2 * invA2))
        R_new = r_new + float(np.sum(spec.w * spec.lambd * invA))
        return dict(M=M_new, q=q_new, Q=Q_new, r=r_new, R=R_new)

    # -- fixed-point map ----------------------------------------------------
    def rs_map(self, x: np.ndarray):
        M, Q, q, R, r = (float(v) for v in x)
        st = self._energy_stats(M, R, r)
        if st is None:
            return None, None
        ent = self._entropy(st["Mh"], st["Rh"], st["rh"])
        if ent is None:
            return None, st
        out = np.array([ent["M"], ent["Q"], ent["q"], ent["R"], ent["r"]])
        if not np.all(np.isfinite(out)):
            return None, st
        # physical ordering: Q >= q, R >= r, q > 0, r > 0
        if ent["q"] <= 1e-14 or ent["r"] <= 1e-14 or ent["Q"] < ent["q"] or ent["R"] < ent["r"]:
            return None, st
        return out, {**st, **ent}

    def _finalize(self, x, st, residual, iterations, status):
        p = self.p
        if x[0] < 0.0:
            x = x.copy()
            x[0] = -x[0]
            st = dict(st)
            if "Mh" in st:
                st["Mh"] = -st.get("Mh", np.nan)
        out = dict(status=status, residual=float(residual), iterations=int(iterations),
                   M=float(x[0]), Q=float(x[1]), q=float(x[2]),
                   R=float(x[3]), r=float(x[4]))
        for k in ("Mh", "Rh", "rh", "termM", "termQh", "termQ"):
            out[k] = float(st.get(k, np.nan))
        obs = aniso_observables(out["M"], out["Q"], out["R"], p.m)
        out.update(obs)
        return out

    def _solve_once(self, x0, tol, max_iter, damping, anderson):
        p = self.p
        x = np.array(DEFAULT_X0 if x0 is None else x0, dtype=float)
        self._w_star = None
        DX, DR = [], []
        x_prev = r_prev = None
        res_prev = np.inf
        eta = damping
        residual = np.inf
        st = {}
        for it in range(max_iter):
            F, st = self.rs_map(x)
            if F is None:
                nan5 = {k: np.nan for k in ("M", "Q", "q", "R", "r")}
                return dict(status="failed", residual=res_prev, iterations=it,
                            **nan5, Mh=np.nan, Rh=np.nan, rh=np.nan)
            r = F - x
            residual = float(np.linalg.norm(r) / (1.0 + np.linalg.norm(x)))
            x_and = None
            if anderson and it > 0 and r_prev is not None:
                DX.append(x - x_prev)
                DR.append(r - r_prev)
                if len(DX) > anderson:
                    DX.pop(0)
                    DR.pop(0)
                Rmat = np.stack(DR, axis=1)
                Xmat = np.stack(DX, axis=1)
                try:
                    Qq, Rp = np.linalg.qr(Rmat)
                    if Rp.shape[1] and abs(Rp[-1, -1]) > 1e-12:
                        gamma = np.linalg.solve(Rp, Qq.T @ r)
                        cand = x + r - (Xmat + Rmat) @ gamma
                        if np.all(np.isfinite(cand)) and \
                                np.linalg.norm(cand - x) < 10.0 * (1.0 + np.linalg.norm(x)):
                            x_and = cand
                except np.linalg.LinAlgError:
                    x_and = None
            x_new = (1.0 - eta) * x + eta * x_and if x_and is not None else x + eta * r
            if not np.all(np.isfinite(x_new)):
                return dict(status="diverged", residual=res_prev, iterations=it,
                            M=np.nan, Q=np.nan, q=np.nan, R=np.nan, r=np.nan,
                            Mh=np.nan, Rh=np.nan, rh=np.nan)
            eta = max(0.1, eta * 0.6) if residual > res_prev else min(damping, eta * 1.02)
            x_prev, r_prev, res_prev = x.copy(), r.copy(), residual
            x = x_new
            if residual < tol:
                return self._finalize(x, st, residual, it + 1, "converged")
        return self._finalize(x, st, residual, max_iter, "max_iter")

    def solve(self, x0=None, tol=1e-10, max_iter=500, damping=0.5, anderson=5,
              multistart=True):
        out = self._solve_once(x0, tol, max_iter, damping, anderson)
        out["branch"] = "nontrivial" if abs(out.get("M", 0.0)) > 1e-6 else "trivial"
        if multistart and (abs(out.get("M", 0.0)) <= 1e-6 or out["status"] != "converged"):
            best = out
            for x0b in ((0.3, 1.2, 0.2, 0.4, 0.05),
                        (1.0, 2.0, 0.5, 0.8, 0.1),
                        (0.05, 0.3, 0.05, 0.1, 0.01)):
                o2 = self._solve_once(x0b, tol, max_iter, damping, anderson)
                if o2["status"] != "converged":
                    continue
                o2["branch"] = "nontrivial" if abs(o2["M"]) > 1e-6 else "trivial"
                if abs(o2["M"]) > 1e-6 or best["status"] != "converged":
                    if o2.get("accuracy", -1.0) >= best.get("accuracy", -1.0):
                        best = o2
            out = best
        return out


# ---------------------------------------------------------------------------
# observables
# ---------------------------------------------------------------------------
def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _gamma1(rho):
    """gamma_1(rho) from main.tex eq:gamma_alignment."""
    if abs(rho) >= 1.0:
        return 1.0
    a = math.sqrt(2.0 * (1.0 - rho ** 2) / math.pi)
    return a * math.exp(-rho ** 2 / (2.0 * (1.0 - rho ** 2))) \
        + rho * math.erf(rho / math.sqrt(2.0 * (1.0 - rho ** 2)))


def aniso_observables(M, Q, R, m, n_gh=120):
    if not np.isfinite(M) or not np.isfinite(Q) or not np.isfinite(R) \
            or Q <= 0.0 or R <= 0.0:
        return dict(rho=np.nan, rho_tilde=np.nan, accuracy=np.nan,
                    Dminus2=np.nan, Dplus2=np.nan)
    u, w = gh_nodes1(n_gh)
    t1 = np.tanh(m * M + math.sqrt(R) * u)
    t2 = np.tanh(-m * M + math.sqrt(R) * u)
    mu1 = float(np.sum(w * t1))
    mu2 = float(np.sum(w * t2))
    nu1 = float(np.sum(w * t1 ** 2))
    nu2 = float(np.sum(w * t2 ** 2))
    Dminus2 = max(0.0, nu1 + nu2 - 2.0 * mu1 * mu2)
    Dplus2 = max(0.0, nu1 + nu2 - mu1 ** 2 - mu2 ** 2)
    rho = M / math.sqrt(Q)
    rho_tilde = M / math.sqrt(R)
    accuracy = _norm_cdf(m * M / math.sqrt(R))
    return dict(rho=float(rho), rho_tilde=float(rho_tilde),
                accuracy=float(accuracy),
                Dminus2=float(Dminus2), Dplus2=float(Dplus2))


def gaussian_accuracy(M, Q, R, m, sigma):
    if R + sigma ** 2 * Q <= 0.0:
        return np.nan
    return _norm_cdf(m * M / math.sqrt(R + sigma ** 2 * Q))


def fgsm_accuracy(M, Q, R, m, eps):
    if Q <= 0.0 or R <= 0.0:
        return np.nan
    rho = M / math.sqrt(Q)
    R1 = math.sqrt(Q) * _gamma1(rho)
    return _norm_cdf((m * M - eps * R1) / math.sqrt(R))
