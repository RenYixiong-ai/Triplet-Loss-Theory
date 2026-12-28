"""Evaluate Gaussian and FGSM test-time attacks on the clean Delta=0.6 section.

Reads data/robustness_clean_delta0p6.npz (the validated training saddle) and, for
every accepted d_F, computes the attacked observables over the sigma and epsilon
grids WITHOUT re-training (M, Q, q are held fixed).  Formulas follow main.tex
Sec. 3.2 "Robustness of the RS solution":

  Gaussian (variance broadening):
    Delta_sigma = sqrt(Delta^2 + sigma^2)
    Acc_G   = Phi(kappa_beta / Delta_sigma)
    h_G(u)  = m M + Delta_sigma sqrt(Q) u
    mu_G = E tanh(h_G),  nu_G = E tanh^2(h_G)
    D_-,G^2 = 2(nu_G + mu_G^2),  D_+,G^2 = 2(nu_G - mu_G^2)

  FGSM (mean shift):
    Acc_FGSM = Phi((kappa_beta - eps gamma_1) / Delta)
    a_eps = m M - eps R_1,  h_F(u) = a_eps + Delta sqrt(Q) u
    mu_F = E tanh(h_F),  nu_F = E tanh^2(h_F)
    D_-,F^2 = 2(nu_F + mu_F^2),  D_+,F^2 = 2(nu_F - mu_F^2)

Threshold lines (analytic, only where the clean accuracy supports them):
    sigma_A = sqrt((kappa_beta / z_A)^2 - Delta^2),   z_A = Phi^{-1}(A)
    eps_A   = (kappa_beta - Delta z_A) / gamma_1
    eps_c   = kappa_beta / gamma_1 = m M / R_1        (Acc = 1/2, mean reversal)

Writes data/robustness_gaussian_delta0p6.npz and
data/robustness_fgsm_delta0p6.npz.  The one-dimensional Gaussian moments use
Gauss-Hermite quadrature (production order from config, default 256).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
from scipy.special import ndtri, erf  # Phi^{-1} and erf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.dont_write_bytecode = True
os.environ.setdefault("TMPDIR", os.path.join(ROOT, "tmp"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "tmp", "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(ROOT, "tmp", "cache"))

DATA = os.path.join(ROOT, "data")
CFG_PATH = os.path.join(ROOT, "config", "robustness.json")


def norm_cdf(x):
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))


def gh_1d(n):
    x, w = np.polynomial.hermite.hermgauss(n)
    return np.sqrt(2.0) * x, w / np.sqrt(np.pi)


def moments(a, b, nodes, weights):
    # a, b: (n_dF, n_axis) ; nodes: (n_gh,)
    z = a[:, :, None] + b[:, :, None] * nodes[None, None, :]
    t = np.tanh(z)
    mu = np.einsum("ijk,k->ij", t, weights)
    nu = np.einsum("ijk,k->ij", t * t, weights)
    return mu, nu


def main():
    with open(CFG_PATH) as fh:
        cfg = json.load(fh)
    clean = np.load(os.path.join(DATA, "robustness_clean_delta0p6.npz"))
    dF = clean["dF"]
    M = clean["M"]
    Q = clean["Q"]            # self-overlap
    kappa = clean["kappa"]
    R1 = clean["R1"]
    gamma1 = clean["gamma1"]
    conv = clean["converged"].astype(bool)

    Delta = cfg["Delta"]
    m = cfg["m"]

    sigma = np.round(np.linspace(cfg["sigma_min"], cfg["sigma_max"], cfg["sigma_n"]), 8)
    eps = np.round(np.linspace(cfg["eps_min"], cfg["eps_max"], cfg["eps_n"]), 8)
    n_gh = 256
    nodes, weights = gh_1d(n_gh)

    n = len(dF)
    mask = conv & (Q > 0) & np.isfinite(M)

    # ------------------- Gaussian -------------------
    Dsig = np.sqrt(Delta * Delta + sigma * sigma)          # (n_sig,)
    k = kappa.copy()
    k[~mask] = np.nan
    Acc_G = np.full((n, len(sigma)), np.nan)
    mu_G = np.full((n, len(sigma)), np.nan)
    nu_G = np.full((n, len(sigma)), np.nan)
    a = (m * M)[:, None]                                    # (n,1)
    b = np.sqrt(np.clip(Q, 0, None))[:, None] * Dsig[None, :]  # (n, n_sig)
    Acc_G = norm_cdf(k[:, None] / Dsig[None, :])
    mu_G, nu_G = moments(a, b, nodes, weights)
    Dm2_G = 2.0 * (nu_G + mu_G ** 2)
    Dp2_G = 2.0 * (nu_G - mu_G ** 2)
    # mask failed columns
    for i in range(n):
        if not mask[i]:
            Acc_G[i, :] = np.nan
            Dm2_G[i, :] = np.nan
            Dp2_G[i, :] = np.nan

    # analytic Gaussian thresholds
    def threshold_sigma(A):
        z = ndtri(A)
        out = np.full(n, np.nan)
        for i in range(n):
            if not mask[i]:
                continue
            r = kappa[i] / z
            if z > 0 and r * r > Delta * Delta and kappa[i] / Delta > z:
                out[i] = math.sqrt(r * r - Delta * Delta)
        return out

    sig085 = threshold_sigma(0.85)
    sig075 = threshold_sigma(0.75)

    # ------------------- FGSM -------------------
    Acc_F = norm_cdf((k[:, None] - eps[None, :] * gamma1[:, None]) / Delta)
    aF = (m * M)[:, None] - R1[:, None] * eps[None, :]
    bF = np.sqrt(np.clip(Q, 0, None))[:, None] * Delta * np.ones((1, len(eps)))
    mu_F, nu_F = moments(aF, bF, nodes, weights)
    Dm2_F = 2.0 * (nu_F + mu_F ** 2)
    Dp2_F = 2.0 * (nu_F - mu_F ** 2)
    for i in range(n):
        if not mask[i]:
            Acc_F[i, :] = np.nan
            Dm2_F[i, :] = np.nan
            Dp2_F[i, :] = np.nan

    def threshold_eps(A):
        z = ndtri(A)
        out = np.full(n, np.nan)
        for i in range(n):
            if not mask[i] or gamma1[i] <= 0:
                continue
            if kappa[i] > Delta * z:
                out[i] = (kappa[i] - Delta * z) / gamma1[i]
        return out

    eps085 = threshold_eps(0.85)
    eps075 = threshold_eps(0.75)
    with np.errstate(divide="ignore", invalid="ignore"):
        epsc = np.where(gamma1 > 0, kappa / gamma1, np.nan)
        epsc[~mask] = np.nan

    cfg_out = dict(cfg, n_gh=n_gh)

    np.savez_compressed(os.path.join(DATA, "robustness_gaussian_delta0p6.npz"),
                        dF=dF, sigma=sigma, Acc=Acc_G, Dm2=Dm2_G, Dp2=Dp2_G,
                        mu=mu_G, nu=nu_G, sigma_085=sig085, sigma_075=sig075,
                        mask=mask, cfg=json.dumps(cfg_out))
    np.savez_compressed(os.path.join(DATA, "robustness_fgsm_delta0p6.npz"),
                        dF=dF, eps=eps, Acc=Acc_F, Dm2=Dm2_F, Dp2=Dp2_F,
                        mu=mu_F, nu=nu_F, eps_085=eps085, eps_075=eps075,
                        eps_c=epsc, mask=mask, cfg=json.dumps(cfg_out))

    print(f"[compute_attacks] n_gh={n_gh}  n_dF={n}  n_sigma={len(sigma)}  n_eps={len(eps)}")
    print(f"[compute_attacks] clean Acc range {np.nanmin(Acc_G[:,0]):.6f} .. {np.nanmax(Acc_G[:,0]):.6f}")
    print(f"[compute_attacks] Acc_G at sigma=1.5: {np.nanmin(Acc_G[:,-1]):.4f} .. {np.nanmax(Acc_G[:,-1]):.4f}")
    print(f"[compute_attacks] Acc_F at eps=1.5: {np.nanmin(Acc_F[:,-1]):.4f} .. {np.nanmax(Acc_F[:,-1]):.4f}")
    print(f"[compute_attacks] Dm2_G range {np.nanmin(Dm2_G):.4f} .. {np.nanmax(Dm2_G):.4f}; Dp2_G {np.nanmin(Dp2_G):.4f} .. {np.nanmax(Dp2_G):.4f}")
    print(f"[compute_attacks] Dm2_F range {np.nanmin(Dm2_F):.4f} .. {np.nanmax(Dm2_F):.4f}; Dp2_F {np.nanmin(Dp2_F):.4f} .. {np.nanmax(Dp2_F):.4f}")
    print(f"[compute_attacks] eps_c range {np.nanmin(epsc):.4f} .. {np.nanmax(epsc):.4f}")
    print(f"[compute_attacks] sigma_0.85 count {int(np.isfinite(sig085).sum())}/{n}, eps_c count {int(np.isfinite(epsc).sum())}/{n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
