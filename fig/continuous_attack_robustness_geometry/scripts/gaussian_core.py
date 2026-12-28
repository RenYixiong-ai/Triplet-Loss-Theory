#!/usr/bin/env python3
"""Gaussian core: test-set reconstruction, weight loading and geometry.

The test-set generation below is a byte-for-byte reproduction of the sibling
task's data generator so the clean test set is shared across alpha (the test
seed uses alpha=0.0) and across margins, exactly as the original training run
used it.

Provenance (read-only source):
  fig/gaussian_theory_experiment_comparison/scripts/experiment.py
    functions: derive_seed, rng_for, sample_gaussian, make_test, evaluate
    (recorded SHA-256 in data/provenance/input_manifest.json)
"""
from __future__ import annotations

import hashlib
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Original seed base (must match the training task exactly).
_GAUSSIAN_SEED_BASE = "gaussian_theory_experiment_comparison_v1"

# Fixed Gaussian model constants (from config + PLAN).
M_ = 1.0
LAM_ = 0.8
TAU_ = 0.25
BETA_ = 20.0


def derive_seed(kind, alpha, Delta, N, repeat,
                base=_GAUSSIAN_SEED_BASE) -> int:
    s = base + "|" + kind + "|alpha=" + repr(alpha) + "|Delta=" + repr(Delta)
    s += "|N=" + repr(N) + "|repeat=" + repr(repeat)
    return int(hashlib.sha256(s.encode()).hexdigest()[:16], 16) % (2 ** 31)


def rng_for(kind, alpha, Delta, N, repeat):
    return np.random.default_rng(derive_seed(kind, alpha, Delta, N, repeat))


def sample_gaussian(labels, N, m, Delta, rng):
    y = labels.reshape(-1, 1).astype(np.float64)
    mean = (m * y / N) * np.ones((y.shape[0], N), dtype=np.float64)
    noise = (Delta / math.sqrt(N)) * rng.standard_normal((y.shape[0], N))
    return (mean + noise).astype(np.float64)


def make_test(Delta, N, repeat, n_per_class):
    rng = rng_for("test", 0.0, Delta, N, repeat)
    y = np.concatenate([np.ones(n_per_class), -np.ones(n_per_class)]).astype(np.float64)
    x = sample_gaussian(y, N, M_, Delta, rng)
    return x, y


def load_weights(runs_dir, alpha, Delta, N, repeat):
    """Return W (n_margins, N), dF (n_margins,), plus stored M_emp/Q_emp."""
    fn = f"a{alpha}_D{Delta}_N{N}_r{repeat}.npz"
    z = np.load(os.path.join(runs_dir, fn), allow_pickle=False)
    return dict(
        W=np.asarray(z["W"], dtype=np.float64),
        dF=np.asarray(z["dF"], dtype=np.float64),
        M_emp=np.asarray(z["M_emp"], dtype=np.float64),
        Q_emp=np.asarray(z["Q_emp"], dtype=np.float64),
        Acc_clean=np.asarray(z["Acc"], dtype=np.float64),
        Dplus2_clean=np.asarray(z["Dplus2"], dtype=np.float64),
        Dminus2_clean=np.asarray(z["Dminus2"], dtype=np.float64),
        alpha=float(z["alpha"]), Delta=float(z["Delta"]), N=int(z["N"]),
        repeat=int(z["repeat"]), meta=str(z["meta"]),
    )


def order_params(w):
    """M = mean(w), Q = mean(w^2), R1 = mean(|w|)."""
    w = np.asarray(w, dtype=np.float64)
    N = w.shape[0]
    M = float(w.mean())
    Q = float(w @ w / N)
    R1 = float(np.abs(w).mean())
    return M, Q, R1


# ---------------------------------------------------------------------------
# Embedding geometry (category moments, equal class weight, no self-pairs)
# ---------------------------------------------------------------------------

def distance_moments_scalar(emb, y):
    """D_+^2 (equal-weight within-class) and D_-^2 (equal-weight between the
    two classes, one unordered pair) for scalar embeddings in float64."""
    emb = np.asarray(emb, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    plus = emb[y > 0]
    minus = emb[y < 0]
    dplus2 = 0.5 * (2.0 * np.var(plus, ddof=1) + 2.0 * np.var(minus, ddof=1))
    dminus2 = (np.var(plus, ddof=0) + np.var(minus, ddof=0)
               + (plus.mean() - minus.mean()) ** 2)
    return float(dplus2), float(dminus2)


def distance_moments_general(Z, labels):
    """Category-moment squared distances for arbitrary n_classes / dim d.

    Returns D_+^2 (equal class weight, self-pairs excluded) and D_-^2 (equal
    weight over unordered class pairs).  float64 accumulation.
    """
    Z = np.asarray(Z, dtype=np.float64)
    labels = np.asarray(labels).ravel()
    classes = np.unique(labels)
    n_classes = len(classes)
    T, S, n = [], [], []
    within = np.zeros(n_classes)
    for i, c in enumerate(classes):
        Zc = Z[labels == c]
        nk = int(Zc.shape[0])
        if nk < 2:
            raise ValueError(f"class {c} has {nk} < 2 samples")
        Tk = Zc.sum(axis=0)
        Sk = float((Zc * Zc).sum())
        T.append(Tk); S.append(Sk); n.append(nk)
        within[i] = 2.0 * (nk * Sk - float((Tk * Tk).sum())) / (nk * (nk - 1))
    Dplus2 = float(np.mean(within))
    between = []
    for k in range(n_classes):
        for l in range(k + 1, n_classes):
            val = (S[k] / n[k] + S[l] / n[l]
                   - 2.0 * float(np.dot(T[k], T[l])) / (n[k] * n[l]))
            between.append(val)
    Dminus2 = float(np.mean(between))
    return Dplus2, Dminus2


# ---------------------------------------------------------------------------
# Gauss-Hermite quadrature for the analytic/RS layers
# ---------------------------------------------------------------------------

def gh_nodes(n):
    # scipy's roots_hermite is numerically stable for large n (numpy hermgauss
    # overflows around n~150).  Both give nodes/weights for the weight e^{-x^2}.
    import scipy.special as sp
    x, w = sp.roots_hermite(n)
    return math.sqrt(2.0) * x, w / math.sqrt(math.pi)


# Fixed uniform quadrature grid over u ~ N(0,1) for the tanh-moment integrals
#   mu = E[tanh(b + sqrt(v) u)],  nu = E[tanh^2(b + sqrt(v) u)].
# Composite trapezoidal is spectrally accurate here because the integrand
# tanh(b + sqrt(v) u) * phi(u) and all its derivatives vanish at +-QUAD_L.
# The fixed grid (unlike Gauss-Hermite, whose node spacing must scale as n >> v)
# resolves the tanh transition for the full Gaussian-sigma range v in [~0, 257]
# (sigma in [0, 10]) to ~1e-13; verified against scipy.integrate.quad.
QUAD_L = 8.0
QUAD_N = 2048
QUAD_U = np.linspace(-QUAD_L, QUAD_L, QUAD_N)
QUAD_H = QUAD_U[1] - QUAD_U[0]
QUAD_WPHI = np.full(QUAD_N, QUAD_H)
QUAD_WPHI[0] *= 0.5
QUAD_WPHI[-1] *= 0.5
QUAD_WPHI = QUAD_WPHI * np.exp(-QUAD_U * QUAD_U / 2.0) / math.sqrt(2.0 * math.pi)


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


if __name__ == "__main__":
    print("gaussian_core.py: import me")
