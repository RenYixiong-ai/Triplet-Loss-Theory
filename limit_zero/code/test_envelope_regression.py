"""Permanent regression suite for the exact Moreau envelope (revision P0-S2).

Checks against an INDEPENDENT global reference (scipy differential_evolution
+ multi-start BFGS) over the three regions, region transitions, saturated
tanh, zero field, small/large c and dF >= 4:

  * the two counterexamples from revision_requirements.md S2.1;
  * 120 random points in 8 (dF, c) settings;
  * acceptance: |ell - ref| <= 1e-6*(1+|ref|) and normalized KKT/constraint
    residuals <= 1e-6 (checked inside envelope's authoritative gate);
  * exit code 1 on any failure.

Run:  python test_envelope_regression.py
"""

import sys

import numpy as np
from scipy.optimize import differential_evolution, minimize

from zero_T_core import envelope, g_of, grad_g

RNG_SEED = 42
TOL = 1e-6


def true_obj(u, zb, dF, c):
    u = np.asarray(u, float)
    z = np.asarray(zb, float) + u
    return max(float(g_of(z[None, :], dF)[0]), 0.0) + float(np.dot(u, u) / (2.0 * c))


def reference(zb, dF, c):
    def f(u):
        return true_obj(u, zb, dF, c)

    best = np.inf
    g0 = grad_g(np.asarray(zb, float)[None, :])[0]
    for u0 in [np.zeros(3), -c * g0, c * g0, np.array([1., -1., 1.]),
               np.array([-1., 1., -1.]), np.array([0.5, 0.5, -0.5])]:
        r = minimize(f, u0, method="BFGS",
                     options={"gtol": 1e-13, "maxiter": 4000})
        best = min(best, r.fun)
    r = differential_evolution(f, [(-6, 6)] * 3, tol=1e-11, polish=True,
                               seed=1, maxiter=300, popsize=20)
    return min(best, r.fun)


def check_counterexamples():
    fails = 0
    z1 = np.array([[2.22119952, 2.15880103, -2.38852987]])
    e1 = envelope(z1, 2.0, 0.25, heavy=True)
    ref1 = reference(z1[0], 2.0, 0.25)
    d1 = abs(e1["ell"][0] - ref1)
    ok1 = e1["status"][0] == 0 and d1 <= TOL * (1.0 + abs(ref1))
    print(f"counterexample 1: status={e1['status'][0]} flag={e1['flag'][0]} "
          f"ell={e1['ell'][0]:.10f} ref={ref1:.10f} diff={d1:.2e} "
          f"{'PASS' if ok1 else 'FAIL'}")
    fails += 0 if ok1 else 1

    z2 = np.zeros((1, 3))
    e2 = envelope(z2, 2.0, 1.0, heavy=True)
    ref2 = reference(z2[0], 2.0, 1.0)
    d2 = abs(e2["ell"][0] - ref2)
    g2 = float(g_of(e2["zstar"], 2.0)[0])
    ok2 = (e2["status"][0] == 0 and d2 <= TOL * (1.0 + abs(ref2))
           and abs(g2) <= 1e-6)
    print(f"counterexample 2: status={e2['status'][0]} flag={e2['flag'][0]} "
          f"ell={e2['ell'][0]:.10f} ref={ref2:.10f} diff={d2:.2e} "
          f"g(z*)={g2:.2e} {'PASS' if ok2 else 'FAIL'}")
    fails += 0 if ok2 else 1
    return fails


def main():
    fails = check_counterexamples()

    rng = np.random.default_rng(RNG_SEED)
    cases = []
    for dF, scale, c in [(2, 1.5, 0.25), (2, 1.5, 1.0), (0, 1.5, 1.0),
                         (-2, 1.5, 1.0), (5, 2.0, 1.0), (5, 2.0, 4.0),
                         (2, 0.5, 0.25), (0, 0.0, 1.0)]:
        zb = rng.normal(0, scale, (15, 3))
        if scale == 0:
            zb = np.zeros((15, 3))
        cases.append((zb, dF, c))

    worst = 0.0
    n_tot = n_fail = n_miss = 0
    flags = [0, 0, 0]
    for zb, dF, c in cases:
        env = envelope(zb, dF, c, heavy=True)
        for i in range(len(zb)):
            n_tot += 1
            ref = reference(zb[i], dF, c)
            ell = env["ell"][i]
            if env["status"][i] != 0:
                n_fail += 1
                print(f"STATUS-FAIL dF={dF} c={c} zb={np.round(zb[i], 3)}")
                continue
            flags[env["flag"][i]] += 1
            d = abs(ell - ref)
            worst = max(worst, d)
            if d > TOL * (1.0 + abs(ref)):
                n_miss += 1
                print(f"MISS dF={dF} c={c} zb={np.round(zb[i], 3)} "
                      f"ell={ell:.8f} ref={ref:.8f}")
    print(f"grid: {n_tot} points, status-fail={n_fail}, miss={n_miss}, "
          f"flags(sat,int,bnd)={flags}, worst diff={worst:.3e}")
    fails += n_fail + n_miss
    print("OVERALL:", "PASS" if fails == 0 else "FAIL")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
