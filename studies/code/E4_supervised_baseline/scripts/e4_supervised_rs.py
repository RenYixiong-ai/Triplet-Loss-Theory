#!/usr/bin/env python3
"""Supervised ERM asymptotics for Gaussian-mixture classification (E4-1c).

Implements the exact high-dimensional result of Mignacco, Krzakala, Lu,
Urbani, Zdeborova, "The role of regularization in classification of
high-dimensional noisy Gaussian mixture", ICML 2020 (PMLR 119) --
reference [S4].  For

    min_w  sum_mu ell(y_mu w.x_mu) + (lam0/2) ||w||^2

on x_mu = y_mu (m/N) 1 + (Delta_s/sqrt(N)) xi_mu.  Mapping to [S4] units
(unit-norm teacher v*/sqrt(d), dimension d = N):

    x' = y u + (1/s) z,  u = 1/sqrt(N),  s = m/Delta_s,  noise Delta = 1/s^2
    w' = m w   (so that y w'.x'/sqrt(N) == y w.x)

    alpha = alpha_s,  Delta = Delta_s^2,  lam = lam0,  rho = 1/2,  b = 0
    order parameters: m_t = m M ,  q_t = Q   (h ~ N(m_t, Delta q_t))

Cells:  aggregated: alpha_s = alpha, Delta_s = Delta/sqrt(3)
        raw3p:      alpha_s = 3 alpha, Delta_s = Delta
"""
from __future__ import annotations

import csv
import math
import os

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PKG))  # studies

GH_NODES = 64


def gh_nodes(n=GH_NODES):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x.astype(np.float64), (w / np.sqrt(2.0 * np.pi)).astype(np.float64)


def ell_and_derivs(t, loss, tau_c, kappa):
    """Return ell(t), ell'(t), ell''(t)."""
    t = np.asarray(t, dtype=np.float64)
    if loss == "logistic":
        a = np.clip(t, -40.0, 40.0)
        ell = np.log1p(np.exp(-a))
        sig = 1.0 / (1.0 + np.exp(-a))
        return ell, sig - 1.0, sig * (1.0 - sig)
    if loss == "hinge":
        a = np.clip((kappa - t) / tau_c, -40.0, 40.0)
        ell = tau_c * (np.where(a > 0, a, 0.0) + np.log1p(np.exp(-np.abs(a))))
        sig = 1.0 / (1.0 + np.exp(-a))
        return ell, -sig, sig * (1.0 - sig) / tau_c
    raise ValueError(loss)


def prox_value(h, gamma, loss, tau_c, kappa):
    """v = argmin_omega (omega-h)^2/(2 gamma) + ell(omega)  (vectorized bisection).

    Optimality: G(w) = (w-h)/gamma + ell'(w) = 0 with G' = 1/gamma + ell'' >= 1/gamma > 0,
    so G is strictly increasing.  For both losses ell' in (-1, 0), hence
    G(h - gamma) < 0 < G(h + gamma): guaranteed bracket.  The label y enters
    only through the mean of h (h ~ N(m + y b, Delta q)); the prox loss is
    plain ell(omega) -- see [S4] eqs. (v_CDF)/(thresholding).
    """
    h = np.asarray(h, dtype=np.float64)
    lo = h - gamma
    hi = h + gamma
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if loss == "logistic":
            a = np.clip(mid, -40.0, 40.0)
            sig = 1.0 / (1.0 + np.exp(-a))
            ellp = sig - 1.0
        else:
            a = np.clip((kappa - mid) / tau_c, -40.0, 40.0)
            sig = 1.0 / (1.0 + np.exp(-a))
            ellp = -sig
        G = (mid - h) / gamma + ellp
        lo = np.where(G < 0, mid, lo)
        hi = np.where(G >= 0, mid, hi)
        if np.max(hi - lo) < 1e-14:
            break
    return 0.5 * (lo + hi)


class CellProblem:
    """[S4] Theorem-1 fixed point for one (alpha_s, Delta_s, loss) cell.

    Mapping to [S4] units (unit-norm teacher, dimension d = N):
        x' = y u + (1/s) z,  u = 1/sqrt(N),  s = m/Delta_s,  noise Delta = 1/s^2
        w' = m w   (so that y w'.x'/sqrt(N) == y w.x)
        alpha = alpha_s,  Delta = Delta_s^2,  lam = lam0,  rho = 1/2,  b = 0
        m_t = m M,  q_t = Q   (h ~ N(m_t, Delta q_t) = N(mM, Delta_s^2 Q))
    """

    def __init__(self, alpha_s, Delta_s, lam0, loss, tau_c=0.25, kappa=1.0,
                 z=None, wz=None):
        self.alpha = alpha_s
        self.Delta = Delta_s ** 2
        self.Delta_s = Delta_s
        self.lam = lam0
        self.loss = loss
        self.tau_c = tau_c
        self.kappa = kappa
        if z is None:
            z, wz = gh_nodes()
        self.z, self.wz = z, wz

    def _prox_grid(self, m, q, gamma):
        """v values for h ~ N(m, Delta q).  The loss argument is
        m + sqrt(Delta q) h + y b; with rho = 1/2 and b = 0 the label y
        enters only through the bias, so both classes share h ~ N(m, Delta q)."""
        s = math.sqrt(self.Delta * q)
        return prox_value(m + s * self.z, gamma, self.loss, self.tau_c, self.kappa)

    def E_ell(self, m, q, gamma):
        """E[ell(v_gamma)] over h ~ N(m, Delta q)."""
        vv = self._prox_grid(m, q, gamma)
        ell, _d, _dd = ell_and_derivs(vv, self.loss, self.tau_c, self.kappa)
        return float(np.sum(ell * self.wz))

    def E_ellp2(self, m, q, gamma):
        """E[ell'(v_gamma)^2] over h ~ N(m, Delta q)."""
        vv = self._prox_grid(m, q, gamma)
        _e, d, _dd = ell_and_derivs(vv, self.loss, self.tau_c, self.kappa)
        return float(np.sum(d * d * self.wz))

    def gamma_star(self, m, q):
        """gamma* > 0 solving alpha gamma^2 E[ell'(v_gamma)^2] = Delta (q - m^2).

        Returns gamma -> 0 when q = m^2 (boundary).  Raises ValueError when
        (m, q) is infeasible.
        """
        target = self.Delta * (q - m * m)
        if target <= 1e-12:
            return 1e-6
        def f(g):
            return self.alpha * g * g * self.E_ellp2(m, q, g) - target
        lo = 1e-6
        if f(lo) >= 0:
            return lo
        hi = max(1.0 / self.lam, 1e-2)
        while f(hi) < 0 and hi < 1e4:
            hi *= 2.0
        if f(hi) < 0:
            raise ValueError("infeasible (m,q)")
        return brentq(f, lo, hi, xtol=1e-12)

    def energy(self, x):
        m, s = abs(x[0]), abs(x[1])
        q = m * m + s * s
        try:
            g = self.gamma_star(m, q)
        except ValueError:
            return 1e6 + 0.5 * self.lam * q
        return self.alpha * self.E_ell(m, q, g) + 0.5 * self.lam * q

    def _averages(self, m, q, gamma):
        """Return E[v-h], E[(v-h)^2], E[d_h v] over h ~ N(m, Delta q)."""
        s = math.sqrt(self.Delta * q)
        h = m + s * self.z
        vv = prox_value(h, gamma, self.loss, self.tau_c, self.kappa)
        _e, _d, d2 = ell_and_derivs(vv, self.loss, self.tau_c, self.kappa)
        dv = 1.0 / (1.0 + gamma * d2)
        E1 = float(np.sum((vv - h) * self.wz))
        E2 = float(np.sum((vv - h) ** 2 * self.wz))
        E3 = float(np.sum(dv * self.wz))
        return E1, E2, E3

    def fixed_residuals(self, x):
        """[S4] Theorem-1 stationary equations in (m, q, gamma, ghat)."""
        m, q, gamma, ghat = abs(x[0]), abs(x[1]), abs(x[2]), x[3]
        if gamma <= 0 or q <= 0 or m * m > q:
            return np.array([1e3, 1e3, 1e3, 1e3])
        E1, E2, E3 = self._averages(m, q, gamma)
        mh = (self.alpha / gamma) * E1
        qh = (self.alpha * self.Delta / gamma ** 2) * E2
        r1 = gamma * (self.lam + ghat) - self.Delta
        r2 = ghat - (self.alpha * self.Delta / gamma) * (1.0 - E3)
        r3 = m * (self.lam + ghat) - mh
        r4 = q * (self.lam + ghat) ** 2 - (qh + mh ** 2)
        return np.array([r1, r2, r3, r4])

    def solve(self, m_grid=None, s_grid=None):
        """Global E_lam minimiser over (m, s), s = sqrt(q - m^2) >= 0:
        coarse energy grid + Nelder-Mead polish of the best grid points.
        (The Theorem-1 stationary equations are implemented in
        fixed_residuals as a consistency check only; E_lam may have spurious
        stationary points and its physical solution is the global minimum.)"""
        from scipy.optimize import minimize
        if m_grid is None:
            m_grid = np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
        if s_grid is None:
            s_grid = np.array([0.0, 0.02, 0.05, 0.12, 0.25, 0.5, 0.9])
        cand = []
        for m0 in m_grid:
            for s0 in s_grid:
                try:
                    cand.append((self.energy([m0, s0]), m0, s0))
                except Exception:
                    continue
        cand.sort(key=lambda t: t[0])
        best = None
        for _val, m0, s0 in cand[:3]:
            res = minimize(self.energy, np.array([m0, s0]),
                           method="Nelder-Mead",
                           options={"maxiter": 500, "xatol": 1e-11,
                                    "fatol": 1e-11})
            val = float(res.fun)
            if best is None or val < best[0]:
                best = (val, abs(res.x[0]), abs(res.x[1]))
        if best is None or best[0] > cand[0][0] + 1e-8:
            best = (cand[0][0], cand[0][1], cand[0][2])
        _val, m, s = best
        q = m * m + s * s
        g = self.gamma_star(m, q)
        return dict(m=m, q=q, gamma=g, energy=_val)


def acc_test(m_t, q_t, Delta):
    """Acc = Phi(m_t / (Delta sqrt(q_t))) on a test mixture with noise Delta."""
    return float(0.5 * (1.0 + erf(m_t / (Delta * math.sqrt(2.0 * q_t)))))


def dist_observables(M, Q, m, Delta, z=None, wz=None):
    """Embedding-geometry observables on the ORIGINAL test mixture (noise Delta).

    Test field h = y m M + Delta sqrt(Q) u, u ~ N(0,1); embedding f = tanh(h).
    mu = E_u tanh(mM + Delta sqrt(Q) u), nu = E_u tanh^2(...),
    D_-^2 = 2(nu + mu^2), D_+^2 = 2(nu - mu^2)   (manuscript convention,
    identical to the triplet-side definitions used in
    fig/gaussian_theory_experiment_comparison)."""
    if z is None:
        z, wz = gh_nodes()
    s = Delta * math.sqrt(Q)
    v = m * M + s * z
    mu = float(np.sum(np.tanh(v) * wz))
    nu = float(np.sum(np.tanh(v) ** 2 * wz))
    return 2.0 * (nu + mu * mu), 2.0 * (nu - mu * mu)


def main():
    out_dir = os.path.join(ROOT, "data", "processed", "E4_supervised_baseline",
                           "2026-11-18_main")
    os.makedirs(out_dir, exist_ok=True)
    z, wz = gh_nodes()
    rows = []
    params = [(alpha, Delta, enc, loss)
              for alpha in (0.3, 1.2) for Delta in (0.3, 0.6)
              for enc in ("aggregated", "raw3p") for loss in ("logistic", "hinge")]
    for alpha, Delta, enc, loss in params:
        if enc == "aggregated":
            alpha_s, Delta_s = alpha, Delta / math.sqrt(3.0)
        else:
            alpha_s, Delta_s = 3.0 * alpha, Delta
        prob = CellProblem(alpha_s, Delta_s, 0.8, loss)
        sol = prob.solve()
        M = sol["m"]
        Q = sol["q"]
        align = M / math.sqrt(Q)
        acc = acc_test(sol["m"], sol["q"], Delta)
        acc_agg = acc_test(sol["m"], sol["q"], Delta_s)
        dm2, dp2 = dist_observables(M, Q, 1.0, Delta, z, wz)
        rows.append(dict(alpha=alpha, Delta=Delta, encoding=enc, loss=loss,
                         M=M, Q=Q, align=align, Acc_orig=acc,
                         Acc_aggtest=acc_agg, Dm2=dm2, Dp2=dp2))
        print(f"  a{alpha} D{Delta} {enc} {loss}: M={M:.6f} Q={Q:.6f} "
              f"align={align:.4f} Acc={acc:.6f} Dm2={dm2:.5f} Dp2={dp2:.5f}")
    path = os.path.join(out_dir, "supervised_rs.csv")
    with open(path, "w", newline="") as fh:
        dw = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        dw.writeheader()
        dw.writerows(rows)
    rows_k = []
    for kappa in (0.5, 2.0):
        for enc in ("aggregated", "raw3p"):
            alpha, Delta = 0.3, 0.6
            alpha_s, Delta_s = ((alpha, Delta / math.sqrt(3.0)) if enc == "aggregated"
                                else (3.0 * alpha, Delta))
            prob = CellProblem(alpha_s, Delta_s, 0.8, "hinge", kappa=kappa)
            sol = prob.solve()
            M = sol["m"]
            Q = sol["q"]
            dm2, dp2 = dist_observables(M, Q, 1.0, Delta, z, wz)
            rows_k.append(dict(kappa=kappa, alpha=alpha, Delta=Delta, encoding=enc,
                               M=M, Q=Q, align=M / math.sqrt(Q),
                               Acc_orig=acc_test(sol["m"], sol["q"], Delta),
                               Acc_aggtest=acc_test(sol["m"], sol["q"], Delta_s),
                               Dm2=dm2, Dp2=dp2))
            print(f"  kappa={kappa} {enc}: M={M:.6f} Q={Q:.6f} "
                  f"Acc={acc_test(sol['m'], sol['q'], Delta):.6f} "
                  f"Dm2={dm2:.5f} Dp2={dp2:.5f}")
    path_k = os.path.join(out_dir, "supervised_rs_kappa.csv")
    with open(path_k, "w", newline="") as fh:
        dw = csv.DictWriter(fh, fieldnames=list(rows_k[0].keys()))
        dw.writeheader()
        dw.writerows(rows_k)
    print(f"[e4_supervised_rs] wrote {path} and {path_k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
