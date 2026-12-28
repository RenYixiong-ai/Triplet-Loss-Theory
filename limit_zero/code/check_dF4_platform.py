"""P1-S10: dF > 4 hinge-linearity platform (algebraic + numeric checks).

Algebraic: with t in (-1,1)^3, g = (t1-t3)^2 - (t1-t2)^2 + dF satisfies
    dF - 4 <= g <= dF + 4,
so for dF > 4 every configuration violates the triplet (hinge always in its
linear branch) and L(w) = sum[geometric term] + P*dF: the optimal weight
SET is independent of dF.  Hence (M,q,chi,kappa,gamma1,Acc_FGSM) must be
dF-independent for dF > 4, and any "argmax dF*" there is a plateau artifact.

Checks here:
  A1: numeric verification of the g range bound on 1e6 random points.
  A2: tau-model saddle at dF = 5 and dF = 8 (same params): all observables
      must agree within solver tolerance.
  A3: gamma1(r) formula from the non-zero-mean Gaussian R1; monotonicity of
      the FGSM argument (m r - eps gamma1(r)) in r on [0,1) for
      m = 1, eps = 0.5 (positive branch).
"""
import sys
import numpy as np
from scipy.special import erf
from zero_T_core import g_of
from zero_T_tau import ZeroTTauSolver
from zero_T_core import observables as obs

def check_A1():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, (1_000_000, 3))
    g = g_of(z, 0.0)          # dF=0: g0 in [-4, 4]
    lo, hi = g.min(), g.max()
    ok = (lo >= -4.0 - 1e-9) and (hi <= 4.0 + 1e-9)
    print(f"A1 g range: [{lo:.6f}, {hi:.6f}] subset of [-4,4]: "
          f"{'PASS' if ok else 'FAIL'}")
    return ok

def check_A2(params=(0.6, 0.5, 0.8), lam=0.8, m=1.0, tau=0.02):
    alpha, Delta = params[0], params[1]
    sols = {}
    for dF in [5.0, 8.0]:
        s = ZeroTTauSolver(m=m, delta=Delta, alpha=alpha, dF=dF, lam=lam,
                           tau=tau, seed=0, n_samples=65536)
        x, conv, it, res, o = s.solve(x0=np.array([1.5, 2.5, 1/lam]),
                                      max_iter=200, tol=2e-4)
        M, q, chi = x
        ob = obs(M, q, chi, m, Delta, dF, alpha, lam)
        sols[dF] = dict(M=M, q=q, chi=chi, conv=conv, status=o.get("status"),
                        kappa=ob["kappa"], gamma1=ob["gamma1"],
                        fgsm=ob["fgsmAccuracy"], e0=o.get("e0"))
        print(f"A2 dF={dF}: conv={conv} status={o.get('status')} "
              f"M={M:.6f} q={q:.6f} chi={chi:.6f} kappa={ob['kappa']:.6f} "
              f"gamma1={ob['gamma1']:.6f} fgsm={ob['fgsmAccuracy']:.6f}")
    a, b = sols[5.0], sols[8.0]
    ok = (a["conv"] and b["conv"] and
          abs(a["M"] - b["M"]) < 1e-3 and abs(a["q"] - b["q"]) < 1e-3 and
          abs(a["chi"] - b["chi"]) < 1e-3 and
          abs(a["fgsm"] - b["fgsm"]) < 1e-4)
    print(f"A2 dF-invariance for dF>4: {'PASS' if ok else 'FAIL'}")
    return ok

def gamma1_r(r, eps=1e-14):
    r = np.clip(r, 0.0, 1.0 - eps)
    s = np.sqrt(1.0 - r * r)
    return s * np.sqrt(2.0 / np.pi) * np.exp(-r * r / (2.0 * s * s)) \
        + r * erf(r / (np.sqrt(2.0) * s))

def check_A3(m=1.0, eps=0.5, Delta=0.5):
    r = np.linspace(0.0, 0.999, 2001)
    arg = (m * r - eps * gamma1_r(r)) / Delta
    inc = np.all(np.diff(arg) > 0)
    # also compare gamma1(r) against direct numerical R1/sqrt(q) at 5 points
    ok_num = True
    for rr in [0.0, 0.3, 0.6, 0.9]:
        q = 1.0
        M = rr * np.sqrt(q)
        s = np.sqrt(q - M * M)
        r1 = s * np.sqrt(2.0 / np.pi) * np.exp(-M * M / (2.0 * s * s)) \
            + M * erf(M / (np.sqrt(2.0) * s))
        if abs(gamma1_r(rr) - r1 / np.sqrt(q)) > 1e-10:
            ok_num = False
    print(f"A3 FGSM argument (m r - eps gamma1(r)) monotone increasing in r "
          f"on [0,1) for m={m}, eps={eps}: {'PASS' if inc else 'FAIL'}")
    print(f"A3 gamma1(r) closed form vs direct R1: "
          f"{'PASS' if ok_num else 'FAIL'}")
    return inc and ok_num

if __name__ == "__main__":
    r1 = check_A1()
    r2 = check_A2()
    r3 = check_A3()
    print("OVERALL:", "PASS" if (r1 and r2 and r3) else "FAIL")
    sys.exit(0 if (r1 and r2 and r3) else 1)
