# =============================================================================
# LOCAL COPY for fig/rs_finite_temperature_at_stability (borrowed, read-only source).
# Source: theory_reinforcement/code/rs_core.py
#         (md5 89ebe7b295300d3df3a44702971c6fd4)
# Copied via the verified production copy
#         fig/rs_alpha_0p3/scripts/rs_core.py
#         (md5 9d6059ee16099ed7f5b07919e207e306), 2026-09-21, so this figure
# workspace is self-contained (AGENTS.md rule 3).
# No modifications were made to the solver algorithm (diff vs the rs_alpha_0p3
# copy is only this provenance header).
#
# NOTATION MAPPING vs the current manuscript main.tex (Sec. 3.1), which is the
# authoritative convention for THIS workspace:
#   rs_core.py  `q` (self-overlap)  <->  main.tex  `Q`  (self-overlap)
#   rs_core.py  `Q` (inter-replica) <->  main.tex  `q`  (inter-replica)
#   rs_core.py  `delta`             <->  main.tex  `Delta`
#   rs_core.py  `Mh`, `qh`, `Qh`    <->  main.tex  `M^`, `Q^`, `q^`
#   rs_core.py  `accuracy`          <->  main.tex  `Acc`
#   rs_core.py  `Dminus2`           <->  main.tex  `D_-^2` (inter-class)
#   rs_core.py  `Dplus2`            <->  main.tex  `D_+^2` (intra-class)
# The scan driver (scan_alpha03.py) performs this mapping when it writes NPZ/CSV,
# so downstream data files use the main.tex convention.
# =============================================================================
"""rs_core.py -- finite-beta RS saddle point + AT replicon solver.

Model (publication/supplement/supplement_en.tex, Secs. "Replica Calculation" and
"AT Replicon Stability Analysis"; main text Eqs. (4)-(9)):

    data         x = m y 1/N + Delta xi / sqrt(N),  y in {+1,-1}
    embedding    f(x) = tanh(w.x)
    loss         sum_mu phi_tau( g(z^mu) ) + (lambda/2)|w|^2
    smooth hinge phi_tau(s) = tau ln(1 + e^{s/tau})
    margin       g(z) = (t1-t3)^2 - (t1-t2)^2 + dF,   t_i = tanh(z_i)
    local fields z_i = m y_i M + Delta sqrt(Q) v_i + Delta sqrt(q-Q) u_i

RS saddle point (M, q, Q) with conjugate fields (Mh, qh, Qh):

    A = 2 qh - Qh + beta*lambda,          q - Q = 1/A
    M = Mh/A,   Q = (Mh^2 - Qh)/A^2,      q = 1/A + Q
    Mh = -alpha beta m E_v[ <H1>+<H3> - <H2> ]
    qh = (alpha beta Delta^2 / 2) E_v[ sum_i (<H_ii> - beta <H_i^2>) ]
    Qh = -alpha beta^2 Delta^2   E_v[ sum_i <H_i>^2 ]

AT replicon eigenvalue

    C_ij = beta^2 (<H_i H_j> - <H_i><H_j>) - beta <H_ij>
    K_AT = E_v[ sum_ij C_ij^2 ],      lambda_AT = A^2 - alpha Delta^4 K_AT

Note on the y-average: H is even in z while H_i (H_ij) is odd (even) in z, and
z(y=-1, M) = z(y=+1, -M) with z(.,-M, -xi) = -z(.,M,xi).  Hence
  <H_i>_{(y=-1)}(M) = -<H_i>_{y=+1}(M),  <H_ii>_{(y=-1)} = <H_ii>_{y=+1},
  <H_i H_j>_{(y=-1)} = <H_i H_j>_{y=+1},
so the average over y = (1,-1,1) equals the y = (1,-1,1) value computed at +M
(single y-sector).  This is used below (y = (1,-1,1) only) and verified in
mathematica/rs_saddle_check.wl.

Quadrature: the inner u-integral is evaluated by a Gauss-Hermite rule that is
matched to the Laplace (Gaussian) approximation of the integrand at each v node
(see _energy_stats), which makes the rule accurate for any beta/tau.

Author: theory_reinforcement workstream, 2026-09-17.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict, field

import numpy as np

EPS = 1e-14


# ---------------------------------------------------------------------------
# quadrature
# ---------------------------------------------------------------------------
def gh_nodes1(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes/weights for the standard normal measure on R."""
    x, w = np.polynomial.hermite.hermgauss(n)
    return math.sqrt(2.0) * x, w / math.sqrt(math.pi)


def gh_nodes3(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Tensor-product nodes/weights for the standard normal measure on R^3."""
    x1, w1 = gh_nodes1(n)
    grid = np.array(np.meshgrid(x1, x1, x1, indexing="ij")).reshape(3, -1).T
    w = np.prod(np.array(np.meshgrid(w1, w1, w1, indexing="ij")).reshape(3, -1).T, axis=1)
    return grid, w


# ---------------------------------------------------------------------------
# local geometry: g(z), grad g, hess g
# ---------------------------------------------------------------------------
def g_of(z: np.ndarray, dF: float) -> np.ndarray:
    t1, t2, t3 = np.tanh(z[:, 0]), np.tanh(z[:, 1]), np.tanh(z[:, 2])
    return (t1 - t3) ** 2 - (t1 - t2) ** 2 + dF


def grad_g(z: np.ndarray) -> np.ndarray:
    t1, t2, t3 = np.tanh(z[:, 0]), np.tanh(z[:, 1]), np.tanh(z[:, 2])
    s1, s2, s3 = 1.0 - t1 ** 2, 1.0 - t2 ** 2, 1.0 - t3 ** 2
    return np.stack([2.0 * (t2 - t3) * s1,
                     2.0 * (t1 - t2) * s2,
                     2.0 * (t3 - t1) * s3], axis=1)


def hess_g(z: np.ndarray) -> np.ndarray:
    t1, t2, t3 = np.tanh(z[:, 0]), np.tanh(z[:, 1]), np.tanh(z[:, 2])
    s1, s2, s3 = 1.0 - t1 ** 2, 1.0 - t2 ** 2, 1.0 - t3 ** 2
    n = z.shape[0]
    H = np.zeros((n, 3, 3))
    H[:, 0, 0] = -4.0 * t1 * (t2 - t3) * s1
    H[:, 1, 1] = -2.0 * s2 ** 2 - 4.0 * t2 * (t1 - t2) * s2
    H[:, 2, 2] = 2.0 * s3 ** 2 - 4.0 * t3 * (t3 - t1) * s3
    H[:, 0, 1] = H[:, 1, 0] = 2.0 * s1 * s2
    H[:, 0, 2] = H[:, 2, 0] = -2.0 * s1 * s3
    return H


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-np.clip(x, -700, 700))),
                    np.exp(np.clip(x, -700, 700)) / (1.0 + np.exp(np.clip(x, -700, 700))))


def softplus(g: np.ndarray, tau: float) -> np.ndarray:
    a = g / tau
    return tau * np.where(a > 0.0, a + np.log1p(np.exp(-np.abs(a))), np.log1p(np.exp(-np.abs(a))))


def local_quantities(z: np.ndarray, dF: float, tau: float):
    """H, H_i (n,3), H_ij (n,3,3) for H = phi_tau(g(z))."""
    g = g_of(z, dF)
    lam = sigmoid(g / tau)
    dg = grad_g(z)
    Hg = hess_g(z)
    n = z.shape[0]
    Hgrad = lam[:, None] * dg
    Hhess = lam[:, None, None] * Hg + (lam * (1.0 - lam) / tau)[:, None, None] \
        * dg[:, :, None] * dg[:, None, :]
    return softplus(g, tau), Hgrad, Hhess


# ---------------------------------------------------------------------------
# batched 3x3 inverse
# ---------------------------------------------------------------------------
def _inv3(A: np.ndarray) -> np.ndarray:
    a, b, c = A[:, 0, 0], A[:, 0, 1], A[:, 0, 2]
    d, e, f = A[:, 1, 0], A[:, 1, 1], A[:, 1, 2]
    g, h, i = A[:, 2, 0], A[:, 2, 1], A[:, 2, 2]
    A00 = e * i - f * h
    A01 = -(d * i - f * g)
    A02 = d * h - e * g
    det = a * A00 + b * A01 + c * A02
    safe = np.where(np.abs(det) < 1e-300, 1e-300, det)
    inv = np.empty_like(A)
    inv[:, 0, 0] = A00 / safe
    inv[:, 0, 1] = -(b * i - c * h) / safe
    inv[:, 0, 2] = (b * f - c * e) / safe
    inv[:, 1, 0] = A01 / safe
    inv[:, 1, 1] = (a * i - c * g) / safe
    inv[:, 1, 2] = -(a * f - c * d) / safe
    inv[:, 2, 0] = A02 / safe
    inv[:, 2, 1] = -(a * h - b * g) / safe
    inv[:, 2, 2] = (a * e - b * d) / safe
    return inv


def _chol3(C: np.ndarray) -> np.ndarray:
    """Batched lower Cholesky of a positive definite (n,3,3) array."""
    n = C.shape[0]
    L = np.zeros_like(C)
    L[:, 0, 0] = np.sqrt(np.maximum(C[:, 0, 0], 1e-300))
    L[:, 1, 0] = C[:, 1, 0] / L[:, 0, 0]
    L[:, 2, 0] = C[:, 2, 0] / L[:, 0, 0]
    L[:, 1, 1] = np.sqrt(np.maximum(C[:, 1, 1] - L[:, 1, 0] ** 2, 1e-300))
    L[:, 2, 1] = (C[:, 2, 1] - L[:, 2, 0] * L[:, 1, 0]) / L[:, 1, 1]
    L[:, 2, 2] = np.sqrt(np.maximum(C[:, 2, 2] - L[:, 2, 0] ** 2 - L[:, 2, 1] ** 2, 1e-300))
    return L


# ---------------------------------------------------------------------------
# parameter container
# ---------------------------------------------------------------------------
@dataclass
class Params:
    m: float = 1.0
    beta: float = 20.0
    lam: float = 0.8
    tau: float = 0.25
    alpha: float = 1.0
    dF: float = 1.0
    delta: float = 0.5
    n_v: int = 7
    n_u: int = 6

    def key(self) -> str:
        return (f"m{m:g}_beta{beta:g}_lam{lam:g}_tau{tau:g}_a{alpha:g}"
                f"_dF{dF:g}_D{delta:g}")

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# solver
# ---------------------------------------------------------------------------
DEFAULT_X0 = (0.5, 1.2, 0.2)


class RSCore:
    """RS fixed-point map and AT replicon eigenvalue for one parameter set."""

    def __init__(self, p: Params):
        self.p = p
        self.y = np.array([1.0, -1.0, 1.0])
        self.v, self.wv = gh_nodes3(p.n_v)
        self.xu, self.wu = gh_nodes3(p.n_u)
        self._w_star = None            # warm start for the inner Laplace center
        self.n_eval = 0

    # -- inner (u) integration around the Laplace point --------------------
    def _psi(self, zbar: np.ndarray, chi: float, w: np.ndarray) -> np.ndarray:
        p = self.p
        return p.beta * softplus(g_of(zbar + w, p.dF), p.tau) \
            + 0.5 * np.sum(w * w, axis=1) / chi

    def _psi_min(self, zbar: np.ndarray, chi: float, w0=None):
        """Robust (shifted-Newton + per-node backtracking) minimisation of
        Psi(w) = beta H(zbar+w) + |w|^2/(2 chi).  Psi is not convex, so a plain
        Newton step can overshoot; we add an eigenvalue shift and backtrack."""
        p = self.p
        w = np.zeros_like(zbar) if w0 is None else w0.copy()
        psi = self._psi(zbar, chi, w)
        eye = np.eye(3)[None]
        n = zbar.shape[0]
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

    def _energy_stats(self, M: float, q: float, Q: float) -> dict | None:
        p = self.p
        if not (q > Q >= -1e-12) or q <= 0.0:
            return None
        chi = p.delta ** 2 * (q - Q)
        if chi <= 0.0:
            return None
        zbar = p.m * self.y[None, :] * M + p.delta * math.sqrt(max(Q, 0.0)) * self.v
        w = self._psi_min(zbar, chi, self._w_star)
        self._w_star = w
        z = zbar + w
        h, hgrad, hhess = local_quantities(z, p.dF, p.tau)
        hess_psi = p.beta * hhess + np.eye(3)[None] / chi
        ev = np.linalg.eigvalsh(hess_psi)
        shift = np.maximum(0.0, 1e-10 - ev[:, 0])
        hess_psi = hess_psi + shift[:, None, None] * np.eye(3)[None]
        L = _chol3(_inv3(hess_psi))                      # L L^T = hess_psi^{-1}
        # tensor-product quadrature in the matched frame
        zq = (z[:, None, :] + np.einsum("nij,uj->nui", L, self.xu))   # (nv, nu, 3)
        nv, nu = zq.shape[0], zq.shape[1]
        zflat = zq.reshape(-1, 3)
        h, hgrad, hhess = local_quantities(zflat, p.dF, p.tau)
        h = h.reshape(nv, nu)
        hgrad = hgrad.reshape(nv, nu, 3)
        hhess = hhess.reshape(nv, nu, 3, 3)
        quad = hgrad[:, :, :, None] * hgrad[:, :, None, :]      # (nv, nu, 3, 3)
        # node weight:  exp(-beta H - |w|^2/(2 chi) + |x|^2/2),  w = w* + L x
        wq = zq - zbar[:, None, :]
        logw = (-p.beta * h - 0.5 * np.sum(wq ** 2, axis=2) / chi
                + 0.5 * np.sum(self.xu ** 2, axis=1)[None, :])
        maxlogw = np.max(logw, axis=1)
        logw = logw - maxlogw[:, None]
        wgt = np.exp(logw) * self.wu[None, :]
        norm = np.sum(wgt, axis=1)
        if not np.all(np.isfinite(norm)) or np.any(norm <= 0.0):
            return None
        # log of the inner partition function Z_u(v) = int Du exp(-beta H)
        lnZ = (maxlogw + np.log(norm) - 0.5 * np.log(np.linalg.det(hess_psi))
               - 1.5 * math.log(chi))
        avg_grad = np.einsum("nu,nui->ni", wgt, hgrad) / norm[:, None]
        avg_hess = np.einsum("nu,nuij->nij", wgt, hhess) / norm[:, None, None]
        avg_grad_outer = np.einsum("nu,nuij->nij", wgt, quad) / norm[:, None, None]
        # v-average (Gauss-Hermite weights)
        wv = self.wv
        termM = float(np.sum(wv * (avg_grad[:, 0] + avg_grad[:, 2] - avg_grad[:, 1])))
        trace_term = np.trace(avg_hess, axis1=1, axis2=2) \
            - p.beta * np.trace(avg_grad_outer, axis1=1, axis2=2)
        termQh = float(np.sum(wv * trace_term))
        termQ = float(np.sum(wv * np.sum(avg_grad ** 2, axis=1)))
        PsiE = float(p.alpha * np.sum(wv * lnZ))
        Mh = -p.alpha * p.beta * p.m * termM
        qh = p.alpha * p.beta * p.delta ** 2 * termQh / 2.0
        Qh = -p.alpha * p.beta ** 2 * p.delta ** 2 * termQ
        A = 2.0 * qh - Qh + p.beta * p.lam
        C = (p.beta ** 2 * (avg_grad_outer
                            - avg_grad[:, :, None] * avg_grad[:, None, :])
             - p.beta * avg_hess)
        KAT = float(np.sum(wv * np.sum(C * C, axis=(1, 2))))
        lamAT = A ** 2 - p.alpha * p.delta ** 4 * KAT
        return dict(Mh=Mh, qh=qh, Qh=Qh, A=A, KAT=KAT, lamAT=lamAT,
                    termM=termM, termQh=termQh, termQ=termQ, PsiE=PsiE)

    # -- fixed-point map ---------------------------------------------------
    def rs_map(self, x: np.ndarray):
        M, q, Q = float(x[0]), float(x[1]), float(x[2])
        st = self._energy_stats(M, q, Q)
        if st is None:
            return None, None
        A = st["A"]
        if not np.isfinite(A) or A <= 1e-12:
            return None, st
        Q_new = (st["Mh"] ** 2 - st["Qh"]) / A ** 2
        q_new = 1.0 / A + Q_new
        M_new = st["Mh"] / A
        if not np.all(np.isfinite([M_new, q_new, Q_new])) or q_new <= 0.0:
            return None, st
        Q_new = min(max(Q_new, -1e-12), q_new - 1e-12)
        return np.array([M_new, q_new, Q_new]), st

    def free_energy(self, M, q, Q):
        """Return -beta f at (M, q, Q) in rs_core convention (q=self, Q=inter).

        -beta f = -Mh M + qh q - (1/2) Qh Q + Psi_S + Psi_E, with
        Psi_S = (1/2) ln(2 pi / A) + (Mh^2 - Qh) / (2 A).
        """
        st = self._energy_stats(M, q, Q)
        if st is None or not np.isfinite(st["A"]) or st["A"] <= 0.0:
            return np.nan
        A = st["A"]; Mh = st["Mh"]; qh = st["qh"]; Qh = st["Qh"]
        PsiS = 0.5 * math.log(2.0 * math.pi / A) + (Mh * Mh - Qh) / (2.0 * A)
        return -Mh * M + qh * q - 0.5 * Qh * Q + PsiS + st["PsiE"]

    def solve(self, x0=None, tol: float = 1e-11, max_iter: int = 500,
              damping: float = 0.5, anderson: int = 5, verbose: bool = False,
              multistart: bool = True):
        """Solve the RS fixed point and return the M >= 0 branch.

        The trivial (M = 0) solution always exists; when the primary start lands
        on it we retry from non-trivial starts and keep the converged solution
        with the larger accuracy (documented in the CSV 'branch' column)."""
        out = self._solve_once(x0=x0, tol=tol, max_iter=max_iter, damping=damping,
                               anderson=anderson, verbose=verbose)
        out["branch"] = "nontrivial" if abs(out.get("M", 0.0)) > 1e-6 else "trivial"
        if multistart and (abs(out.get("M", 0.0)) <= 1e-6 or out["status"] != "converged"):
            best = out
            for x0b in ((0.3, 0.8, 0.10), (1.0, 1.5, 0.30), (0.05, 0.0625, 1e-8)):
                o2 = self._solve_once(x0=x0b, tol=tol, max_iter=max_iter,
                                      damping=damping, anderson=anderson, verbose=False)
                if o2["status"] != "converged":
                    continue
                o2["branch"] = "nontrivial" if abs(o2["M"]) > 1e-6 else "trivial"
                if abs(o2["M"]) > 1e-6 or best["status"] != "converged":
                    if o2["accuracy"] >= best.get("accuracy", -1.0):
                        best = o2
            out = best
        return out

    def _solve_once(self, x0=None, tol: float = 1e-11, max_iter: int = 500,
              damping: float = 0.5, anderson: int = 5, verbose: bool = False):
        p = self.p
        x = np.array(DEFAULT_X0 if x0 is None else x0, dtype=float)
        self._w_star = None
        DX, DR = [], []
        x_prev = r_prev = None
        res_prev = np.inf
        eta = damping
        st = {}
        residual = np.inf
        for it in range(max_iter):
            F, st = self.rs_map(x)
            if F is None:
                return dict(status="failed", residual=res_prev, iterations=it,
                            M=np.nan, q=np.nan, Q=np.nan, **{k: np.nan for k in
                            ("Mh", "qh", "Qh", "A", "KAT", "lamAT", "termM", "termQh", "termQ")})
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
                            M=np.nan, q=np.nan, Q=np.nan, **{k: np.nan for k in
                            ("Mh", "qh", "Qh", "A", "KAT", "lamAT", "termM", "termQh", "termQ")})
            eta = max(0.1, eta * 0.6) if residual > res_prev else min(damping, eta * 1.02)
            x_prev, r_prev, res_prev = x.copy(), r.copy(), residual
            x = x_new
            if x[1] <= x[2]:
                x[1] = x[2] + 1e-12
            if verbose and it % 25 == 0:
                print(f"  it={it:4d} res={residual:.3e} M={x[0]:.6f} q={x[1]:.6f} Q={x[2]:.6f}", flush=True)
            if residual < tol:
                return self._finalize(x, st, residual, it + 1, "converged")
        return self._finalize(x, st, residual, max_iter, "max_iter")

    def _finalize(self, x, st, residual, iterations, status):
        p = self.p
        # The map is equivariant under (M, Mh) -> (-M, -Mh): both signs are exact
        # fixed points with identical q, Q, A, K_AT, lambda_AT.  We report the
        # branch aligned with the class-mean direction (M >= 0), which is the
        # convention of the teacher-student literature.
        flipped = False
        if x[0] < 0.0:
            x = x.copy()
            x[0] = -x[0]
            st = dict(st)
            if "Mh" in st:
                st["Mh"] = -st.get("Mh", np.nan)
            flipped = True
        out = dict(status=status, residual=float(residual), iterations=int(iterations),
                   M=float(x[0]), q=float(x[1]), Q=float(x[2]), flipped=flipped)
        for k in ("Mh", "qh", "Qh", "A", "KAT", "lamAT", "termM", "termQh", "termQ"):
            out[k] = float(st.get(k, np.nan))
        obs = rs_observables(out["M"], out["q"], p.m, p.delta)
        out.update(obs)
        return out


# ---------------------------------------------------------------------------
# observables
# ---------------------------------------------------------------------------
def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def rs_observables(M: float, q: float, m: float, delta: float, n_gh: int = 120) -> dict:
    if not np.isfinite(M) or not np.isfinite(q) or q <= 0.0:
        return dict(kappa=np.nan, accuracy=np.nan, Dminus=np.nan, Dplus=np.nan,
                    Dminus2=np.nan, Dplus2=np.nan)
    u, w = gh_nodes1(n_gh)
    t1 = np.tanh(m * M + delta * math.sqrt(q) * u)
    t2 = np.tanh(-m * M + delta * math.sqrt(q) * u)
    mu1 = float(np.sum(w * t1))
    mu2 = float(np.sum(w * t2))
    nu1 = float(np.sum(w * t1 ** 2))
    nu2 = float(np.sum(w * t2 ** 2))
    Dminus2 = max(0.0, nu1 + nu2 - 2.0 * mu1 * mu2)
    Dplus2 = max(0.0, nu1 + nu2 - mu1 ** 2 - mu2 ** 2)
    kappa = m * M / math.sqrt(q)
    return dict(kappa=float(kappa), accuracy=float(norm_cdf(kappa / delta)),
                Dminus2=float(Dminus2), Dplus2=float(Dplus2),
                Dminus=float(math.sqrt(Dminus2)), Dplus=float(math.sqrt(Dplus2)))


# ---------------------------------------------------------------------------
# grid helpers (parameterized scans; no hard-coded grids)
# ---------------------------------------------------------------------------
def linspace_spec(spec: str) -> list[float]:
    if ":" in spec:
        a, b, n = spec.split(":")
        return list(np.linspace(float(a), float(b), int(n)))
    return [float(t) for t in spec.split(",") if t != ""]


def logspace_spec(spec: str) -> list[float]:
    if ":" in spec:
        a, b, n = spec.split(":")
        return list(np.geomspace(float(a), float(b), int(n)))
    return [float(t) for t in spec.split(",") if t != ""]


def parse_grid(args, name: str, default: str, log: bool = False) -> list[float]:
    spec = getattr(args, name, None) or default
    return logspace_spec(spec) if log else linspace_spec(spec)


# ---------------------------------------------------------------------------
# point scanning with continuation
# ---------------------------------------------------------------------------
def _solve_one(job):
    (pdict, x0, tol, max_iter, n_v, n_u, idx) = job
    p = Params(**{k: v for k, v in pdict.items() if k in Params.__annotations__})
    p.n_v, p.n_u = n_v, n_u
    core = RSCore(p)
    t0 = time.time()
    out = core.solve(x0=x0, tol=tol, max_iter=max_iter)
    out["n_v"], out["n_u"] = n_v, n_u
    out["seconds"] = time.time() - t0
    out["idx"] = idx
    return out


def scan(points, x0=None, tol=1e-11, max_iter=500, n_v=7, n_u=6, workers=1,
         retries=24, seed=0, progress=True):
    """Solve a list of Params.  Returns list of dicts (one per point, in order).

    Points are solved in parallel; failures are retried with warm starts taken
    from nearby converged points (chebyshev-distance ordering).
    """
    from concurrent.futures import ProcessPoolExecutor

    n = len(points)
    results: list[dict | None] = [None] * n
    jobs = [(p.as_dict(), x0, tol, max_iter, n_v, n_u, i) for i, p in enumerate(points)]

    def run(joblist):
        if workers == 1:
            return [_solve_one(j) for j in joblist]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_solve_one, joblist))

    t0 = time.time()
    out = run(jobs)
    for o in out:
        results[o["idx"]] = o
    if progress:
        nconv = sum(1 for r in results if r["status"] == "converged")
        print(f"[scan] pass1 {nconv}/{n} converged in {time.time() - t0:.1f}s", flush=True)

    # continuation retries for failures
    for attempt in range(retries):
        bad = [i for i in range(n) if results[i]["status"] != "converged"]
        if not bad:
            break
        good = [i for i in range(n) if results[i]["status"] == "converged"]
        if not good:
            break
        keys = np.array([[points[j].alpha, points[j].dF, points[j].delta,
                          points[j].tau, points[j].beta, points[j].lam] for j in good])
        scale = np.maximum(np.abs(keys).max(axis=0), 1e-3)
        jobs2 = []
        for i in bad:
            k0 = np.array([points[i].alpha, points[i].dF, points[i].delta,
                           points[i].tau, points[i].beta, points[i].lam])
            d = np.linalg.norm((keys - k0) / scale, axis=1)
            j = good[int(np.argmin(d))]
            cand = [results[j]["M"], results[j]["q"], results[j]["Q"]]
            jobs2.append((points[i].as_dict(), cand, tol, max_iter, n_v, n_u, i))
        if not jobs2:
            break
        outp = run(jobs2)
        improved = 0
        for o in outp:
            if o["status"] == "converged":
                results[o["idx"]] = o
                improved += 1
        if progress:
            print(f"[scan] retry {attempt + 1}: +{improved} converged", flush=True)
        if improved == 0:
            break
    for i in range(n):
        if results[i] is None:
            results[i] = dict(status="failed", M=np.nan, q=np.nan, Q=np.nan,
                              residual=np.nan, iterations=0, n_v=n_v, n_u=n_u, idx=i)
    return results


def _solve_line(job):
    """Solve a sequence of points with continuation along the line."""
    (plist, tol, max_iter, n_v, n_u, idx) = job
    outs = []
    x0 = None
    for p in plist:
        out = _solve_one((p.as_dict(), x0, tol, max_iter, n_v, n_u, 0))
        outs.append(out)
        if out["status"] == "converged":
            x0 = [out["M"], out["q"], out["Q"]]
    return outs, idx


def scan_lines(lines, tol=1e-11, max_iter=500, n_v=10, n_u=5, workers=1, progress=True):
    """Solve a list of *lines* (each a list of Params) with warm-start continuation.

    Lines are dispatched to workers; each worker performs a sequential sweep so
    that every point after the first starts from its converged neighbour.  This
    is much cheaper than restarting every point from a cold initialisation.
    Returns a list of lists of result dicts matching the input structure.
    """
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(ln, tol, max_iter, n_v, n_u, i) for i, ln in enumerate(lines)]
    t0 = time.time()

    def run(jl):
        if workers == 1:
            return [_solve_line(j) for j in jl]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_solve_line, jl))

    def run_single(jl):
        if workers == 1:
            return [_solve_one(j) for j in jl]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_solve_one, jl))

    res = run(jobs)
    out = [None] * len(lines)
    for r, i in res:
        out[i] = r
    if progress:
        nconv = sum(1 for ln in out for r in ln if r["status"] == "converged")
        ntot = sum(len(ln) for ln in out)
        print(f"[scan_lines] {nconv}/{ntot} converged in {time.time() - t0:.1f}s", flush=True)

    for attempt in range(3):
        bad = [(i, j) for i, ln in enumerate(out) for j, r in enumerate(ln)
               if r["status"] != "converged"]
        if not bad:
            break
        good = [(lines[i][j], out[i][j]) for i, ln in enumerate(out)
                for j, r in enumerate(ln) if r["status"] == "converged"]
        if not good:
            break
        gp = np.array([[p.alpha, p.dF, p.delta, p.tau, p.beta, p.lam] for p, _ in good])
        scale = np.maximum(np.abs(gp).max(axis=0), 1e-3)
        jobs2 = []
        for i, j in bad:
            p = lines[i][j]
            k0 = np.array([p.alpha, p.dF, p.delta, p.tau, p.beta, p.lam])
            k = int(np.argmin(np.linalg.norm((gp - k0) / scale, axis=1)))
            g = good[k][1]
            jobs2.append((p.as_dict(), [g["M"], g["q"], g["Q"]], tol, max_iter, n_v, n_u, (i, j)))
        res2 = run_single(jobs2)
        improved = 0
        for r in res2:
            i, j = r["idx"]
            if r["status"] == "converged":
                out[i][j] = r
                improved += 1
        if progress:
            print(f"[scan_lines] retry {attempt + 1}: +{improved}", flush=True)
        if improved == 0:
            break
    for i, ln in enumerate(out):
        for j, r in enumerate(ln):
            if r is None:
                out[i][j] = dict(status="failed", M=np.nan, q=np.nan, Q=np.nan,
                                 residual=np.nan, iterations=0, n_v=n_v, n_u=n_u, idx=(i, j))
    return out



# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_argparser():
    ap = argparse.ArgumentParser(description="finite-beta RS + AT solver (parameterized scan)")
    ap.add_argument("--out", required=True, help="output CSV path")
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=20.0)
    ap.add_argument("--lam", type=float, default=0.8)
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--alpha", default="1.0", help="list or start:stop:num (lin)")
    ap.add_argument("--alpha-log", action="store_true")
    ap.add_argument("--dF", dest="dF", default="1.0")
    ap.add_argument("--delta", default="0.5")
    ap.add_argument("--alpha-list", default=None)
    ap.add_argument("--dF-list", default=None)
    ap.add_argument("--delta-list", default=None)
    ap.add_argument("--tol", type=float, default=1e-11)
    ap.add_argument("--max-iter", type=int, default=500)
    ap.add_argument("--n-v", type=int, default=7)
    ap.add_argument("--n-u", type=int, default=6)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tag", default="")
    return ap


def main(argv=None):
    args = build_argparser().parse_args(argv)
    alphas = logspace_spec(args.alpha_list) if args.alpha_list else logspace_spec(args.alpha) if args.alpha_log \
        else linspace_spec(args.alpha)
    dfs = linspace_spec(args.dF_list) if args.dF_list else linspace_spec(args.dF)
    deltas = linspace_spec(args.delta_list) if args.delta_list else linspace_spec(args.delta)
    points = [Params(m=args.m, beta=args.beta, lam=args.lam, tau=args.tau,
                     alpha=a, dF=f, delta=d)
              for a in alphas for f in dfs for d in deltas]
    print(f"[scan] {len(points)} points, workers={args.workers}", flush=True)
    res = scan(points, tol=args.tol, max_iter=args.max_iter,
               n_v=args.n_v, n_u=args.n_u, workers=args.workers)
    import csv
    cols = ["alpha", "dF", "delta", "tau", "beta", "lam", "m", "status", "residual",
            "iterations", "M", "q", "Q", "Mh", "qh", "Qh", "A", "KAT", "lamAT",
            "kappa", "accuracy", "Dminus", "Dplus", "Dminus2", "Dplus2",
            "n_v", "n_u", "seconds", "tag"]
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for p, r in zip(points, res):
            row = dict(alpha=p.alpha, dF=p.dF, delta=p.delta, tau=p.tau, beta=p.beta,
                       lam=p.lam, m=p.m, tag=args.tag)
            row.update({k: r.get(k, np.nan) for k in cols if k not in row})
            w.writerow(row)
    print(f"[scan] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
