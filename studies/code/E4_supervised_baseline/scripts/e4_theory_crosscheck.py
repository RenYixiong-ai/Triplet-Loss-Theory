#!/usr/bin/env python3
"""Direct finite-N cross-check of the E4 supervised RS saddle point.

Computes the EXACT minimizer of the supervised ERM at finite N via
scipy.optimize (L-BFGS-B, gtol 1e-12) and compares the resulting (M, Q, Acc)
with the finite-beta RS saddle + beta->inf extrapolation of
e4_supervised_rs.py for all 8 cells (aggregated/raw3p x logistic/hinge),
plus two cells at N=2000 to gauge finite-size corrections.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e4_common as E  # noqa: E402
import e4_supervised_rs as RS  # noqa: E402


def exact_solve(alpha, Delta, N, encoding, loss, lam=0.8, tau_c=0.25, kappa=1.0,
                seed=12345):
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    P = int(round(alpha * N))
    ya = np.where(rng.random(P) > 0.5, 1.0, -1.0).astype(np.float64)
    xa = E.sample_gaussian(ya, N, 1.0, Delta, rng)
    xp = E.sample_gaussian(ya, N, 1.0, Delta, rng)
    xn = E.sample_gaussian(-ya, N, 1.0, Delta, rng)
    X, y, n = E.encode_dataset(encoding, xa, xp, xn, ya)
    w0 = np.zeros(N)

    def fun_and_jac(w):
        h = X @ w
        v = y * h
        if loss == "logistic":
            ell = E.softplus(-v, 1.0)
            d = -E.sigmoid(-v)
        else:
            g = kappa - v
            ell = E.softplus(g, tau_c)
            d = -E.sigmoid(g / tau_c)
        grad = (X.T @ (y * d)) / n + (lam / n) * w
        return float(ell.mean()) + lam * float(w @ w) / (2.0 * n), grad

    res = minimize(fun_and_jac, w0, method="L-BFGS-B", jac=True,
                   options={"maxiter": 20000, "gtol": 1e-12, "ftol": 1e-15,
                            "maxls": 60})
    w = res.x
    if np.sum(y * (X @ w)) < 0:
        w = -w
    M = float(w.mean())
    Q = float(w @ w / N)
    return M, Q, res


def norm_cdf(x):
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def main():
    cells = [(a, d, enc, loss, N)
             for a, d in ((0.3, 0.6), (1.2, 0.6), (0.3, 0.3), (1.2, 0.3))
             for enc in ("aggregated", "raw3p") for loss in ("logistic", "hinge")
             for N in ((500,))]
    cells += [(0.3, 0.6, "aggregated", "hinge", 2000),
              (1.2, 0.6, "raw3p", "hinge", 2000),
              (0.3, 0.6, "raw3p", "logistic", 2000)]
    ok = True
    print(f"{'cell':<44} {'M_num':>9} {'M_rs':>9} {'Q_num':>9} {'Q_rs':>9} {'|dAcc|':>8}")
    for alpha, Delta, enc, loss, N in cells:
        if enc == "aggregated":
            alpha_s, Delta_s = alpha, Delta / math.sqrt(3.0)
        else:
            alpha_s, Delta_s = 3.0 * alpha, Delta
        M_n, Q_n, _res = exact_solve(alpha, Delta, N, enc, loss, seed=12345)
        prob = RS.CellProblem(alpha_s, Delta_s, 0.8, loss)
        sol = prob.solve()
        M_r = sol["m"]
        Q_r = sol["q"]
        acc_n = norm_cdf(M_n / (Delta * math.sqrt(Q_n)))
        acc_r = norm_cdf(M_r / (Delta * math.sqrt(Q_r)))
        d = abs(acc_n - acc_r)
        tag = f"a{alpha}_D{Delta}_{enc}_{loss}_N{N}"
        print(f"{tag:<44} {M_n:9.5f} {M_r:9.5f} {Q_n:9.5f} {Q_r:9.5f} {d:8.2e}")
        if N == 500 and d > 5e-3:
            ok = False
    print("RESULT:", "OK" if ok else "MISMATCH (500-grid)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
