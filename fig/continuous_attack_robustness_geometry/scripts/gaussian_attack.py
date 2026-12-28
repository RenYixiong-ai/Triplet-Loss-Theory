#!/usr/bin/env python3
"""Gaussian attack sweeps (empirical), conditional analytic, and independent RS.

Three layers, per PLAN.md Sec. 3.2:
  1. empirical      -- evaluated on the reconstructed 20,000-sample test set;
  2. conditional    -- analytic test-distribution formulas fed with the ACTUAL
                       M, Q, R1 of each weight (not an independent RS claim);
  3. independent RS -- beta=20, tau=0.25 order parameters (M, Q) with R1 from
                       the Gaussian weight marginal.

Formulas (publication eq:gaussian_attack_accuracy / eq:gaussian_attack_distances
and eq:fgsm_attack_accuracy / eq:fgsm_attack_distances):

  FGSM:    b = m*M - eps*R1,   v = Delta^2 Q
  Gaussian:b = m*M,            v = (Delta^2 + sigma^2) Q
  Acc = Phi(b/sqrt(v))
  mu  = E[tanh(b + sqrt(v) u)], nu = E[tanh^2(b + sqrt(v) u)], u ~ N(0,1)
  D_+^2 = 2 (nu - mu^2),  D_-^2 = 2 (nu + mu^2),  gap = 4 mu^2
  eps_c = m*M / R1

All float64.  mean(y*tanh(h)) = mu, mean(y*h) = b.
"""
from __future__ import annotations

import math

import numpy as np

from gaussian_core import (gh_nodes, norm_cdf, distance_moments_scalar,
                           QUAD_U, QUAD_WPHI)


def analytic_observables(b, v, n_gh=512):
    """Return (Acc, mu, nu, Dplus2, Dminus2) for field b + sqrt(v) u.

    Uses the fixed uniform trapezoidal quadrature grid (gaussian_core.QUAD_*),
    accurate to ~1e-13 for the full sigma range v in [~0, 257].  The n_gh
    argument is kept for backward compatibility and is ignored.
    """
    b = float(b)
    v = float(v)
    if not np.isfinite(b) or not np.isfinite(v) or v <= 0.0:
        return dict(Acc=np.nan, mu=np.nan, nu=np.nan, Dplus2=np.nan, Dminus2=np.nan)
    Acc = norm_cdf(b / math.sqrt(v))
    sv = math.sqrt(v)
    t = np.tanh(b + sv * QUAD_U)
    mu = float(np.sum(QUAD_WPHI * t))
    nu = float(np.sum(QUAD_WPHI * t * t))
    Dplus2 = 2.0 * (nu - mu * mu)
    Dminus2 = 2.0 * (nu + mu * mu)
    return dict(Acc=Acc, mu=mu, nu=nu, Dplus2=Dplus2, Dminus2=Dminus2)


def rs_R1_from_marginal(M, Q):
    """R1 = E|w| for the Gaussian weight marginal w ~ N(M, Q-M^2)."""
    M = float(M); Q = float(Q)
    vw = Q - M * M
    if not np.isfinite(vw) or vw <= 1e-30:
        return abs(M)
    return (math.sqrt(2.0 * vw / math.pi) * math.exp(-M * M / (2.0 * vw))
            + M * math.erf(M / math.sqrt(2.0 * vw)))


def analytic_layer(M, Q, R1, Delta, m, eps_grid, sigma_grid, n_gh=512):
    """Conditional analytic curves for one weight's (M, Q, R1).

    Returns dict of arrays indexed by eps_grid / sigma_grid.
    """
    M = float(M); Q = float(Q); R1 = float(R1); Delta = float(Delta); m = float(m)
    eps = np.asarray(eps_grid, dtype=np.float64)
    sig = np.asarray(sigma_grid, dtype=np.float64)
    v_f = Delta * Delta * Q
    b_f = m * M - eps * R1
    fgsm = _obs_grid(b_f, np.full_like(eps, v_f), n_gh)
    b_g = m * M
    v_g = (Delta * Delta + sig * sig) * Q
    gauss = _obs_grid(np.full_like(sig, b_g), v_g, n_gh)
    eps_c = m * M / R1 if (np.isfinite(R1) and R1 > 0.0) else np.nan
    return dict(eps=eps, sigma=sig, fgsm=fgsm, gaussian=gauss,
                eps_c=float(eps_c), M=M, Q=Q, R1=R1, Delta=Delta, m=m)


def _obs_grid(b, v, n_gh):
    n = len(b)
    out = {k: np.full(n, np.nan) for k in
           ("Acc", "mu", "nu", "Dplus2", "Dminus2", "gap", "signed_field")}
    for i in range(n):
        o = analytic_observables(b[i], v[i], n_gh)
        out["Acc"][i] = o["Acc"]
        out["mu"][i] = o["mu"]
        out["nu"][i] = o["nu"]
        out["Dplus2"][i] = o["Dplus2"]
        out["Dminus2"][i] = o["Dminus2"]
        out["gap"][i] = o["Dminus2"] - o["Dplus2"]
        out["signed_field"][i] = b[i]
    return out


# ---------------------------------------------------------------------------
# Empirical sweeps
# ---------------------------------------------------------------------------

def empirical_fgsm(h, y, R1, eps_grid):
    """h: (n,) clean field; y: (+-1); returns per-eps metrics (float64)."""
    h = np.asarray(h, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    eps = np.asarray(eps_grid, dtype=np.float64)
    out = {k: np.empty(len(eps)) for k in
           ("Acc", "Dplus2", "Dminus2", "gap", "signed_embedding", "signed_field",
            "mu_plus", "mu_minus", "field_plus", "field_minus", "field_var")}
    for i, e in enumerate(eps):
        h_adv = h - y * e * R1
        emb = np.tanh(h_adv)
        out["Acc"][i] = float(np.mean((y * h_adv > 0.0).astype(float)))
        dp, dm = distance_moments_scalar(emb, y)
        out["Dplus2"][i] = dp
        out["Dminus2"][i] = dm
        out["gap"][i] = dm - dp
        out["signed_embedding"][i] = float(np.mean(y * emb))
        out["signed_field"][i] = float(np.mean(y * h_adv))
        plus = emb[y > 0]; minus = emb[y < 0]
        hp = h_adv[y > 0]; hm = h_adv[y < 0]
        out["mu_plus"][i] = float(plus.mean())
        out["mu_minus"][i] = float(minus.mean())
        out["field_plus"][i] = float(hp.mean())
        out["field_minus"][i] = float(hm.mean())
        out["field_var"][i] = float(np.var(h_adv, ddof=1))
    return out


def empirical_gaussian(h, y, proj, sigma_grid):
    """proj: (K, n) projections zeta_k . w; average K realisations."""
    h = np.asarray(h, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    proj = np.asarray(proj, dtype=np.float64)
    K = proj.shape[0]
    sig = np.asarray(sigma_grid, dtype=np.float64)
    keys = ("Acc", "Dplus2", "Dminus2", "gap", "signed_embedding", "signed_field",
            "field_var")
    out = {k: np.empty(len(sig)) for k in keys}
    out["per_Acc"] = np.empty((K, len(sig)))
    out["per_Dplus2"] = np.empty((K, len(sig)))
    out["per_Dminus2"] = np.empty((K, len(sig)))
    for j, s in enumerate(sig):
        accs = np.empty(K); dps = np.empty(K); dms = np.empty(K)
        se = np.empty(K); sf = np.empty(K); fv = np.empty(K)
        for k in range(K):
            h_adv = h + s * proj[k]
            emb = np.tanh(h_adv)
            accs[k] = float(np.mean((y * h_adv > 0.0).astype(float)))
            dp, dm = distance_moments_scalar(emb, y)
            dps[k] = dp; dms[k] = dm
            se[k] = float(np.mean(y * emb))
            sf[k] = float(np.mean(y * h_adv))
            fv[k] = float(np.var(h_adv, ddof=1))
        out["Acc"][j] = float(accs.mean())
        out["Dplus2"][j] = float(dps.mean())
        out["Dminus2"][j] = float(dms.mean())
        out["gap"][j] = out["Dminus2"][j] - out["Dplus2"][j]
        out["signed_embedding"][j] = float(se.mean())
        out["signed_field"][j] = float(sf.mean())
        out["field_var"][j] = float(fv.mean())
        out["per_Acc"][:, j] = accs
        out["per_Dplus2"][:, j] = dps
        out["per_Dminus2"][:, j] = dms
    return out


if __name__ == "__main__":
    print("gaussian_attack.py: import me")
