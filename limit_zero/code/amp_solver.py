"""Single-instance algorithms for the ORIGINAL hinge training objective

    L(w) = sum_mu max(g(z^mu), 0) + (lambda/2) ||w||^2 ,  z^mu = X^mu w ,

and their comparison with the zero-T RS saddle (PLAN.md Task 3).

Instance model (see zero_T_derivation.md Sec. 0):
    x^mu_{k,i} = (m y_i / N) + (Delta / sqrt(N)) xi^mu_{k,i},  y = (1, -1, 1)
    X: (P, 3, N), w: (N,)

Algorithms (all on the SAME objective, same regularization scale):

  gd_hinge        gradient descent with the a.e. subgradient Theta(g) grad_g
  amp_tap_raw     TAP iteration derived from the cavity marginal of the
                  ORIGINAL loss: at any fixed point it satisfies the original
                  KKT condition  lambda w = -sum Theta(g) grad_g . x  exactly
                  (the Onsager reaction cancels), so the original-objective
                  stationarity test passes by construction.
  amp_envelope    TAP iteration whose gradient/reaction are the zero-T
                  envelope (proximal) limit of the finite-beta cavity.  Its
                  state evolution matches the RS saddle equations exactly,
                  but its fixed point is the stationary point of the envelope
                  SURROGATE objective, not of L.  Kept only as a documented
                  baseline; not used for the PLAN Task-3 acceptance.

KKT residual of the original objective uses the correct subdifferential at
the hinge boundary (Theta_mu in [0,1] for g = 0, solved by a small convex
QP), so boundary samples are not judged by a one-sided gradient.

Usage:
    python amp_solver.py --N 500 --alpha 1.0 --Delta 0.3 --lambda 0.8 \
        --dF 5 --seed 2 --iters 500 --tol 1e-8
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from zero_T_core import g_of, grad_g, hess_g

ROOT = Path(__file__).resolve().parent


def make_instance(N: int, P: int, m: float, Delta: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yvec = np.array([1.0, -1.0, 1.0])
    X = (m / N) * yvec[None, :, None] \
        + (Delta / np.sqrt(N)) * rng.standard_normal((P, 3, N))
    return X


# ----------------------------------------------------------------------------
# original-objective quantities
# ----------------------------------------------------------------------------
def fields(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """X: (P, 3, N), w: (N,) -> z (P, 3)."""
    return np.einsum("pik,k->pi", X, w)


def hinge_grad_raw(X: np.ndarray, w: np.ndarray, dF: float,
                   lam: float) -> np.ndarray:
    """gradient of L with the a.e. subgradient choice Theta(g) grad_g."""
    z = fields(X, w)
    gg = g_of(z, dF)
    ggz = grad_g(z)
    gi = np.where(gg[:, None] > 0.0, ggz, 0.0)
    return np.einsum("pi,pik->k", gi, X) + lam * w


def hinge_value(X: np.ndarray, w: np.ndarray, dF: float, lam: float) -> float:
    z = fields(X, w)
    return float(np.maximum(g_of(z, dF), 0.0).sum()) + 0.5 * lam * np.dot(w, w)


def hinge_kkt_residual(X: np.ndarray, w: np.ndarray, dF: float, lam: float,
                       tol_g: float = 1e-8) -> dict:
    """KKT residual of L at w with the CORRECT subdifferential at the hinge
    boundary:  min_{Theta_mu in [0,1] for |g|<tol} || lam w + sum Theta grad_g x ||
    solved by projected gradient on the small convex QP.

    Returns dict(norm, rel, n_active, n_boundary).
    """
    z = fields(X, w)
    gg = g_of(z, dF)
    ggz = grad_g(z)
    N = X.shape[2]
    b = lam * w.copy()
    active = np.abs(gg) <= tol_g
    for mu in np.flatnonzero(~active):
        if gg[mu] > 0.0:
            b += np.einsum("i,ik->k", ggz[mu], X[mu])
    bidx = np.flatnonzero(active)
    if bidx.size == 0:
        nrm = np.linalg.norm(b)
        return dict(norm=nrm, rel=nrm / (1.0 + np.linalg.norm(w)),
                    n_active=int(np.sum(gg > 0.0)), n_boundary=0)
    A = np.stack([np.einsum("i,ik->k", ggz[mu], X[mu]) for mu in bidx], axis=1)
    theta = np.zeros(bidx.size)
    for _ in range(20000):
        grad_t = A.T @ (b + A @ theta)
        gn = np.linalg.norm(grad_t)
        if gn < 1e-12 * (1.0 + np.linalg.norm(b)):
            break
        theta = np.clip(theta - 0.5 * grad_t / max(1.0, gn), 0, 1)
    r = b + A @ theta
    nrm = float(np.linalg.norm(r))
    return dict(norm=nrm, rel=nrm / (1.0 + np.linalg.norm(w)),
                n_active=int(np.sum(gg > 0.0)), n_boundary=bidx.size)


# ----------------------------------------------------------------------------
# algorithms
# ----------------------------------------------------------------------------
def gd_hinge(X: np.ndarray, w0: np.ndarray, dF: float, lam: float,
             lr: float = 0.01, max_iter: int = 20000, tol: float = 1e-8):
    """Gradient descent on L (subgradient choice Theta(g) grad_g)."""
    w = w0.copy()
    for it in range(max_iter):
        g = hinge_grad_raw(X, w, dF, lam)
        w = w - lr * g
        if np.linalg.norm(g) < tol * (1.0 + np.linalg.norm(w)):
            return w, True, it + 1, np.linalg.norm(g)
    return w, False, max_iter, np.linalg.norm(g)


def amp_tap_raw(X: np.ndarray, w0: np.ndarray, dF: float, lam: float,
                max_iter: int = 500, tol: float = 1e-8, damping: float = 0.5):
    """TAP iteration for the ORIGINAL hinge loss.

    w_k <- [ -sum_mu ghat(z^mu).x^mu_k + r_k w_k ] / (lam + r_k)
    with ghat = Theta(g) grad_g and r_k = sum_mu Theta(g) x_k^T grad^2 g x_k.
    A fixed point satisfies lam w = -sum Theta(g) grad_g . x (the reaction
    cancels), i.e. the original KKT condition (a.e. subgradient).
    """
    N = X.shape[2]
    w = w0.copy()
    prev = np.full(N, np.inf)
    res = np.inf
    for it in range(max_iter):
        z = fields(X, w)
        gg = g_of(z, dF)
        ggz = grad_g(z)
        Hg = hess_g(z)
        active = gg > 0.0
        gi = np.where(active[:, None], ggz, 0.0)
        gsum = np.einsum("pi,pik->k", gi, X)                       # (N,)
        xHx = np.einsum("pik,pij,pjk->pk", X, Hg, X)               # (P, N)
        r = np.sum(np.where(active[:, None], xHx, 0.0), axis=0)    # (N,)
        w_new = (-gsum + r * w) / (lam + r)
        w = (1.0 - damping) * w + damping * w_new
        res = np.linalg.norm(w - prev) / (1.0 + np.linalg.norm(w))
        prev = w.copy()
        if res < tol:
            kkt = hinge_kkt_residual(X, w, dF, lam)
            return w, True, it + 1, res, kkt
    kkt = hinge_kkt_residual(X, w, dF, lam)
    return w, False, max_iter, res, kkt


def amp_envelope(X: np.ndarray, w0: np.ndarray, dF: float, lam: float,
                 chi: float, max_iter: int = 500, tol: float = 1e-8,
                 damping: float = 0.5):
    """TAP iteration for the ENVELOPE surrogate objective (documented
    baseline only): ghat = grad ell*, reaction from grad^2 ell*.
    ``chi`` must be the susceptibility with c = Delta^2 chi (the caller
    provides c directly as ``chi`` for API simplicity)."""
    from zero_T_core import envelope, envelope_hess
    N = X.shape[2]
    w = w0.copy()
    c = chi
    prev = np.full(N, np.inf)
    res = np.inf
    for it in range(max_iter):
        z = fields(X, w)
        env = envelope(z, dF, c, heavy=False)
        gi = env["ghat"]
        gsum = np.einsum("pi,pik->k", gi, X)
        He = envelope_hess(z, dF, c, env=env)
        xHx = np.einsum("pik,pij,pjk->pk", X, He, X)
        r = np.sum(xHx, axis=0)
        w_new = (-gsum + r * w) / (lam + r)
        w = (1.0 - damping) * w + damping * w_new
        res = np.linalg.norm(w - prev) / (1.0 + np.linalg.norm(w))
        prev = w.copy()
        if res < tol:
            kkt = hinge_kkt_residual(X, w, dF, lam)
            return w, True, it + 1, res, kkt
    kkt = hinge_kkt_residual(X, w, dF, lam)
    return w, False, max_iter, res, kkt


# ----------------------------------------------------------------------------
# observables
# ----------------------------------------------------------------------------
def instance_observables(X: np.ndarray, w: np.ndarray, dF: float,
                         lam: float) -> dict:
    z = fields(X, w)
    gg = g_of(z, dF)
    hinge = float(np.maximum(gg, 0.0).sum())
    reg = 0.5 * lam * np.dot(w, w)
    return dict(M=float(np.mean(w)), q=float(np.mean(w * w)),
                L=hinge + reg, hingeLoss=hinge, regTerm=reg,
                hingePerSample=hinge / X.shape[0])


# ----------------------------------------------------------------------------
# CLI / scan driver
# ----------------------------------------------------------------------------
def run_instance(N, P, Delta, dF, lam, m, seed, iters, tol, lr):
    X = make_instance(N, P, m, Delta, seed)
    rng = np.random.default_rng(seed)
    w0 = rng.normal(0, 0.3, N)

    base = dict(N=N, P=P, Delta=Delta, dF=dF, **{"lambda": lam}, m=m, seed=seed)

    wA, convA, itA, resA, kktA = amp_tap_raw(
        X, w0, dF, lam, max_iter=iters, tol=tol)
    outA = dict(base, method="amp_tap_raw", converged=int(convA), nIter=itA,
                residual=resA, kktNorm=kktA["norm"], kktRel=kktA["rel"])
    outA.update(instance_observables(X, wA, dF, lam))

    wG, convG, itG, resG = gd_hinge(X, w0, dF, lam, lr=lr,
                                    max_iter=4 * iters, tol=tol)
    kktG = hinge_kkt_residual(X, wG, dF, lam)
    outG = dict(base, method="gd_hinge", converged=int(convG), nIter=itG,
                residual=resG, kktNorm=kktG["norm"], kktRel=kktG["rel"])
    outG.update(instance_observables(X, wG, dF, lam))

    return outA, outG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--Delta", type=float, default=0.3)
    ap.add_argument("--lambda", dest="lam", type=float, default=0.8)
    ap.add_argument("--dF", type=float, default=5.0)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--out", type=str,
                    default=str(ROOT.parent / "data" / "amp_vs_gd_vs_rs.csv"))
    args = ap.parse_args()

    P = int(args.alpha * args.N)
    outA, outG = run_instance(
        args.N, P, args.Delta, args.dF, args.lam, args.m, args.seed,
        args.iters, args.tol, args.lr)

    print(f"N={args.N} P={P} Delta={args.Delta} dF={args.dF} lam={args.lam} "
          f"seed={args.seed}")
    for r in (outA, outG):
        print(f"  {r['method']}: conv={r['converged']} it={r['nIter']} "
              f"res={r['residual']:.2e} kktRel={r['kktRel']:.2e} "
              f"M={r['M']:.4f} q={r['q']:.4f} L={r['L']:.4f}")

    fpath = Path(args.out)
    fpath.parent.mkdir(parents=True, exist_ok=True)
    FIELDS = ["N", "P", "Delta", "dF", "lambda", "m", "seed", "method",
              "converged", "nIter", "residual", "kktNorm", "kktRel",
              "M", "q", "L", "hingeLoss", "regTerm"]
    new = not fpath.exists()
    with open(fpath, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for r in (outA, outG):
            wr.writerow({k: r[k] for k in FIELDS})
    print(f"appended to {fpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
