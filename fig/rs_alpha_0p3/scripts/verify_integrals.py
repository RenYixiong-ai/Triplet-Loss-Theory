"""Integral-precision and fixed-point cross-checks.

Two checks:
1. Quadrature refinement: solve the RS equations at representative points
   (one nontrivial, one trivial) for increasing Gauss-Hermite order and
   report the observables, so the quadrature error can be read off.
2. Monte-Carlo cross-check: at the production fixed point, re-evaluate the
   conjugate fields with a fixed-seed Monte Carlo estimate of the Gaussian
   averages and report the resulting normalized map residual.

Usage:
    python3 verify_integrals.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rs_solver import gh_grid_3d, solve_point, observables, rs_map  # noqa: E402

PARAMS = dict(m=1.0, alpha=0.3, beta=20.0, lam=0.8, tau=0.25,
              damp=0.3, tol=1e-12, max_iter=5000, method="picard")

REPRESENTATIVE = [
    # (Delta, dF, description)
    (0.5, 1.0, "nontrivial (learnable)"),
    (1.5, 1.0, "trivial (paramagnetic)"),
]


def quadrature_refinement():
    print("== 1. Quadrature refinement ==")
    for (Delta, dF, desc) in REPRESENTATIVE:
        print(f"-- Delta={Delta}, dF={dF} ({desc})")
        for (nv, nu) in [(8, 6), (10, 8), (12, 10)]:
            vn, vw = gh_grid_3d(nv)
            un, uw = gh_grid_3d(nu)
            sol = solve_point(**PARAMS, Delta=Delta, dF=dF,
                              v_nodes=vn, v_weights=vw, u_nodes=un,
                              u_weights=uw, M0=0.3, Q0=0.8, q0=0.4)
            obs = observables(PARAMS["m"], Delta, sol["M"], sol["Q"])
            print(f"  nv={nv:2d} nu={nu:2d}: M={sol['M']:.7f} Q={sol['Q']:.7f} "
                  f"q={sol['q']:.7f} Acc={obs['Acc']:.7f} "
                  f"Dm2={obs['Dm2']:.7f} Dp2={obs['Dp2']:.7f} "
                  f"res={sol['residual']:.1e}")


def mc_cross_check():
    print("== 2. Monte-Carlo cross-check (fixed seed) ==")
    rng = np.random.default_rng(20260920)
    nv = 2000
    nu = 2000
    for (Delta, dF, desc) in REPRESENTATIVE:
        vn, vw = gh_grid_3d(10)
        un, uw = gh_grid_3d(8)
        sol = solve_point(**PARAMS, Delta=Delta, dF=dF,
                          v_nodes=vn, v_weights=vw, u_nodes=un,
                          u_weights=uw, M0=0.3, Q0=0.8, q0=0.4)
        M, Q, q = sol["M"], sol["Q"], sol["q"]

        # MC estimate of the conjugate fields at the GH fixed point
        v = rng.standard_normal((nv, 3))
        u = rng.standard_normal((nu, 3))
        sq = Delta * np.sqrt(max(q, 0.0))
        sp = Delta * np.sqrt(max(Q - q, 0.0))
        mean = np.array([PARAMS["m"] * M, -PARAMS["m"] * M, PARAMS["m"] * M])
        z = {}
        t = {}
        d = {}
        dd = {}
        for i in range(3):
            zi = mean[i] + sq * v[:, i][:, None] + sp * u[:, i][None, :]
            z[i] = zi
            t[i] = np.tanh(zi)
            d[i] = 1.0 - t[i] ** 2
            dd[i] = -2.0 * t[i] * d[i]
        g = (t[0] - t[2]) ** 2 - (t[0] - t[1]) ** 2 + dF
        s = g / PARAMS["tau"]
        sig = 1.0 / (1.0 + np.exp(-s))
        ddp = sig * (1.0 - sig) / PARAMS["tau"]
        H = PARAMS["tau"] * np.logaddexp(0.0, s)

        g1 = 2.0 * d[0] * (t[1] - t[2])
        g2 = 2.0 * d[1] * (t[0] - t[1])
        g3 = -2.0 * d[2] * (t[0] - t[2])
        g11 = 2.0 * dd[0] * (t[1] - t[2])
        g22 = -2.0 * d[1] ** 2 + 2.0 * dd[1] * (t[0] - t[1])
        g33 = 2.0 * d[2] ** 2 - 2.0 * dd[2] * (t[0] - t[2])
        H1 = sig * g1
        H2 = sig * g2
        H3 = sig * g3
        H11 = ddp * g1 ** 2 + sig * g11
        H22 = ddp * g2 ** 2 + sig * g22
        H33 = ddp * g3 ** 2 + sig * g33

        logits = -PARAMS["beta"] * H
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(axis=1, keepdims=True)

        def th(B):
            return np.sum(B * w, axis=1)

        thH1, thH2, thH3 = th(H1), th(H2), th(H3)
        Mhat = -PARAMS["alpha"] * PARAMS["beta"] * PARAMS["m"] * np.mean(
            thH1 + thH3 - thH2)
        Qhat = (PARAMS["alpha"] * PARAMS["beta"] * Delta ** 2 / 2.0) * np.mean(
            th(H11) + th(H22) + th(H33)
            - PARAMS["beta"] * (th(H1 ** 2) + th(H2 ** 2) + th(H3 ** 2)))
        qhat = -PARAMS["alpha"] * PARAMS["beta"] ** 2 * Delta ** 2 * np.mean(
            thH1 ** 2 + thH2 ** 2 + thH3 ** 2)
        A = 2.0 * Qhat - qhat + PARAMS["beta"] * PARAMS["lam"]
        Mn = Mhat / A
        qn = (Mhat ** 2 - qhat) / A ** 2
        Qn = 1.0 / A + qn
        svec = np.array([M, Q, q])
        fvec = np.array([Mn, Qn, qn])
        res = np.linalg.norm(fvec - svec) / (1.0 + np.linalg.norm(svec))
        print(f"  Delta={Delta} dF={dF}: MC map residual = {res:.3e} "
              f"(GH residual = {sol['residual']:.1e})")


if __name__ == "__main__":
    quadrature_refinement()
    mc_cross_check()
