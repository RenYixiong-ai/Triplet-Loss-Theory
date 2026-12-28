#!/usr/bin/env python3
"""E5 (R2-Q8) -- numerical verification of the d_F=0 lemmas (numpy only).

The file name keeps the work-package plan's placeholder
(`e5_verify_lemmas_sympy.py`), but the
implementation deliberately uses **numpy + scipy only** (no sympy), to avoid
dependency issues.  Environment: conda DMLP (python 3.10.18, numpy 2.0.1,
scipy 1.15.3).  Run with zero arguments:

    python3 e5_verify_lemmas_sympy.py        # or
    python e5_verify_lemmas_sympy.py

Checks performed (notation identical to ../main.tex):

  (a) On the grid s in [-10, 10] and tau in {0.01, 0.02, 0.05, 0.1, 0.25, 0.5}:
        0 <= phi_tau(s) - ReLU(s) <= tau*ln2   and   phi_tau(s) >= ReLU(s) >= 0,
      plus the identity  phi_tau(s) - ReLU(s) = tau*ln(1 + exp(-|s|/tau)).
      phi_tau(s) = tau*ln(1+exp(s/tau)),  ReLU(s) = max(0, s).   (Prop. 4)

  (b) Convexity of phi_tau: second differences >= 0 on the grid and matching
      the analytic curvature phi_tau''(s) = sigma(1-sigma)/tau > 0, plus the
      analytic values  phi_tau(0) = tau*ln2,  phi_tau'(0) = 1/2,
      phi_tau''(0) = 1/(4*tau)  matched numerically.                (Prop. 4)

  (c) Lemma 1 core (exact hinge, d_F = 0): for random N=100 data and several
      random w != 0 plus w = 0:
        ReLU(g^mu) >= 0 for every mu,  sum_mu ReLU(g^mu) >= 0,
        L0(w) >= lambda*||w||^2/2,  L0(0) == 0,
      and the gradient of d_+^mu and d_-^mu at w = 0 vanishes, so that
      0 is in the subdifferential of L0 at 0.                       (Lemma 1)

  (d) The embedding bounds: 0 <= d_+^mu, d_-^mu <= 4 for many random w and
      random data (mathematically < 4; float64 tanh saturation may hit 4.0).

  (e) Lemma 2 + Lemma 3 illustration: L-BFGS-B minimisation of the smooth
      objective at d_F = 0, N = 200, alpha = P/N = 0.3 (P = 60), lambda = 0.8,
      m = 1, Delta = 0.6, tau in {0.25, 0.02}.  Data generated as specified
      for this check:  x = y*m*1/sqrt(N) + Delta*xi/sqrt(N),  xi ~ N(0,I),
      y in {+-1} balanced (see remark in e5_dF0_lemmas.md: main.tex
      eq:data_model uses m/N on the mean term; the lemmas hold for any fixed
      training set, so this normalization choice does not affect them).
      For each tau the script verifies  Q = ||w*||^2/N <= 2*alpha*tau*ln2/lambda
      (descent from an init with L_tau(w0) ~= L_tau(0) makes this a rigorous
      certificate) and records  M/sqrt(Q)  with  M = (w.1)/sqrt(N)  and the
      accuracy estimates  Phi(m*M/(Delta*sqrt(Q)))  and a Monte-Carlo test
      accuracy, to show that the norm shrinks with tau while the accuracy
      need not drop toward the tie-rule value 1/2.                  (Lemmas 2-3)

Output goes to stdout only; no data files are written.  The random seed is
fixed by default and can be overridden via the environment variable
E5_LEMMAS_SEED (kept out of the source for isolation).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import scipy
from numpy import logaddexp
from scipy.optimize import minimize
from scipy.special import expit, ndtr

# ----------------------------------------------------------------------
# fixed parameters of the checks
# ----------------------------------------------------------------------
SEED = int(os.environ.get("E5_LEMMAS_SEED", "20261119"))

TAUS = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5]
S_LO, S_HI, N_S = -10.0, 10.0, 4001          # grid for checks (a)/(b)

# check (c): lemma 1 core
N_C = 100                                     # input dimension
P_C = 30                                      # number of triplets
LAM_C = 0.8
N_W_C = 5                                     # random w != 0 per data set
N_DATA_C = 3                                  # data realizations

# check (d): distance bounds
N_D = 100                                     # input dimension
N_W_D = 200                                   # random w draws
P_D = 50                                      # triplets per w

# check (e): smooth minimisation at d_F = 0
N_E = 200
ALPHA_E = 0.3
P_E = 60                                      # = ALPHA_E * N_E
LAM_E = 0.8
M_E = 1.0
DELTA_E = 0.6
DF_E = 0.0
TAUS_E = [0.25, 0.02]
N_TEST_MC = 20000                             # fresh test samples for MC accuracy

TOL = 1e-9                                    # generic tight tolerance

results: list[tuple[str, bool, str]] = []     # (label, passed, detail)


def record(label: str, ok: bool, detail: str = "") -> None:
    results.append((label, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


# ----------------------------------------------------------------------
# smooth hinge and its derivatives (stable in float64)
# ----------------------------------------------------------------------
def relu(s: np.ndarray) -> np.ndarray:
    return np.maximum(s, 0.0)


def phi(tau: float, s: np.ndarray) -> np.ndarray:
    """phi_tau(s) = tau*ln(1+exp(s/tau)); logaddexp avoids exp overflow."""
    return tau * logaddexp(0.0, s / tau)


def phi_err(tau: float, s: np.ndarray) -> np.ndarray:
    """phi_tau(s) - ReLU(s) = tau*ln(1+exp(-|s|/tau))  (Proposition 4)."""
    return tau * np.log1p(np.exp(-np.abs(s) / tau))


def phi_pp(tau: float, s: np.ndarray) -> np.ndarray:
    """phi_tau''(s) = sigma(1-sigma)/tau, sigma = logistic(s/tau)."""
    sig = expit(s / tau)
    return sig * (1.0 - sig) / tau


# ----------------------------------------------------------------------
# scalar tanh triplet model on an explicit training set
# ----------------------------------------------------------------------
def make_triplets(rng, N: int, P: int, m: float, Delta: float) -> tuple[np.ndarray, ...]:
    """Independent triplets, balanced labels.

    x_A = y*m*1/sqrt(N) + Delta*xi_A/sqrt(N),  same y for x_P,  -y for x_N.
    """
    ys = np.empty(P, dtype=float)
    ys[: P // 2] = 1.0
    ys[P // 2 :] = -1.0
    rng.shuffle(ys)
    ones = np.ones(N) / np.sqrt(N)
    XA = ys[:, None] * ones[None, :] * m + Delta * rng.standard_normal((P, N)) / np.sqrt(N)
    XP = ys[:, None] * ones[None, :] * m + Delta * rng.standard_normal((P, N)) / np.sqrt(N)
    XN = -ys[:, None] * ones[None, :] * m + Delta * rng.standard_normal((P, N)) / np.sqrt(N)
    return XA, XP, XN


def triplet_quantities(w: np.ndarray, XA, XP, XN, dF: float):
    """Per-triplet d_+, d_-, g = d_+ - d_- + dF, and the gradient of g."""
    fA = np.tanh(XA @ w)
    fP = np.tanh(XP @ w)
    fN = np.tanh(XN @ w)
    dp = (fA - fP) ** 2
    dm = (fA - fN) ** 2
    g = dp - dm + dF
    dA, dP, dN = 1.0 - fA**2, 1.0 - fP**2, 1.0 - fN**2
    # grad_w g^mu = 2(fA-fP)(dA xA - dP xP) - 2(fA-fN)(dA xA - dN xN)
    G = (2.0 * (fA - fP))[:, None] * (dA[:, None] * XA - dP[:, None] * XP) \
        - (2.0 * (fA - fN))[:, None] * (dA[:, None] * XA - dN[:, None] * XN)
    return dp, dm, g, G


def smooth_loss_grad(w: np.ndarray, XA, XP, XN, tau: float, lam: float, dF: float):
    """L_tau(w) and its exact gradient."""
    dp, dm, g, G = triplet_quantities(w, XA, XP, XN, dF)
    loss = float(np.sum(phi(tau, g))) + 0.5 * lam * float(w @ w)
    sig = expit(g / tau)
    grad = np.einsum("m,mn->n", sig, G) + lam * w
    return loss, grad


def exact_hinge_loss(w: np.ndarray, XA, XP, XN, lam: float, dF: float) -> float:
    """L0(w) = sum_mu ReLU(g^mu) + (lambda/2)||w||^2."""
    _, _, g, _ = triplet_quantities(w, XA, XP, XN, dF)
    return float(np.sum(relu(g))) + 0.5 * lam * float(w @ w)


# ======================================================================
# (a) smoothing error bound  |phi_tau - ReLU| <= tau*ln2,  phi >= ReLU >= 0
# ======================================================================
def check_a(rng: np.random.Generator) -> None:
    print("\n--- (a) Proposition 4: |phi_tau(s) - ReLU(s)| = tau*ln(1+e^{-|s|/tau}) <= tau*ln2 ---")
    ss = np.linspace(S_LO, S_HI, N_S)
    all_ok = True
    details = []
    for tau in TAUS:
        ph = phi(tau, ss)
        rl = relu(ss)
        err = ph - rl
        bound = tau * np.log(2.0)
        ident = phi_err(tau, ss)
        ok_lo = bool(np.all(err >= -TOL))
        ok_up = bool(np.all(err <= bound + TOL))
        ok_ge = bool(np.all(ph >= rl - TOL))
        ok_rl = bool(np.all(rl >= -TOL))
        ok_ident = bool(np.all(np.abs(err - ident) <= 1e-12))
        ok = ok_lo and ok_up and ok_ge and ok_rl and ok_ident
        all_ok &= ok
        details.append(
            f"tau={tau:4g}: max[phi-ReLU]={err.max():.6f} = tau*ln2={bound:.6f} "
            f"(attained at s=0), min={err.min():.3e}, identity ok={ok_ident}"
        )
    record("(a) bound and identity on grid", all_ok, "; ".join(details))


# ======================================================================
# (b) convexity: second differences > 0; phi(0)=tau ln2; phi'(0)=1/2; phi''(0)=1/(4 tau)
# ======================================================================
def check_b(rng: np.random.Generator) -> None:
    print("\n--- (b) Proposition 4: convexity and derivatives at s = 0 ---")
    ss = np.linspace(S_LO, S_HI, N_S)
    mask = np.abs(ss) <= 3.0
    h = 1e-3
    all_ok = True
    for tau in TAUS:
        ph_p = phi(tau, ss + h)
        ph_m = phi(tau, ss - h)
        ph_0 = phi(tau, ss)
        d2 = (ph_p - 2.0 * ph_0 + ph_m) / h**2
        pp = phi_pp(tau, ss[mask])
        d2m = d2[mask]
        # phi_tau''(s) = sigma(1-sigma)/tau > 0 for every s in exact arithmetic.
        # In float64 the second-difference numerator underflows/cancels in the
        # far tails (x = s/tau >~ 18), so we compare against the analytic
        # curvature with a 1e-8 absolute noise floor for that region.
        ok = (
            bool(np.all(d2m >= -1e-8))
            and bool(np.all(np.abs(d2m - pp) <= 5e-3 * pp + 1e-8))
            and bool(np.all(pp >= 0.0))
        )
        if not ok:
            print(f"      tau={tau}: min d2={d2m.min():.3e}, max|d2-phi''|={np.abs(d2m - pp).max():.3e}")
        all_ok &= ok
    record(
        "(b1) second differences match phi''=sigma(1-sigma)/tau>0 on |s|<=3 (convexity)",
        all_ok,
        "phi''>0 in exact arithmetic; float64 tail noise < 1e-8 floor",
    )

    hh = 1e-4
    all_ok = True
    det = []
    for tau in TAUS:
        p0 = float(phi(tau, np.array([0.0]))[0])
        d1 = float((phi(tau, np.array([hh]))[0] - phi(tau, np.array([-hh]))[0]) / (2.0 * hh))
        d2 = float(
            (phi(tau, np.array([hh]))[0] - 2.0 * p0 + phi(tau, np.array([-hh]))[0]) / hh**2
        )
        target_pp = 0.25 / tau
        ok = (
            abs(p0 - tau * np.log(2.0)) <= 1e-13
            and abs(d1 - 0.5) <= 1e-8
            and abs(d2 - target_pp) <= max(1e-3 * target_pp, 1e-9)
        )
        all_ok &= ok
        det.append(
            f"tau={tau:4g}: phi(0)={p0:.8g} (=tau ln2), phi'(0)={d1:.6f} (=1/2), "
            f"phi''(0)={d2:.6g} (=1/(4 tau)={target_pp:.6g})"
        )
    record("(b2) phi(0)=tau ln2, phi'(0)=1/2, phi''(0)=1/(4 tau)", all_ok, "; ".join(det))


# ======================================================================
# (c) Lemma 1 core: exact hinge at d_F = 0
# ======================================================================
def check_c(rng: np.random.Generator) -> None:
    print("\n--- (c) Lemma 1 core: L0(w) >= lambda||w||^2/2, L0(0)=0, subgradient 0 in dL0(0) ---")
    ok_all = True
    for rep in range(N_DATA_C):
        XA, XP, XN = make_triplets(rng, N_C, P_C, m=1.0, Delta=0.6)
        # fixed random w != 0 and w = 0
        for j in range(N_W_C):
            w = rng.standard_normal(N_C)
            dp, dm, g, _ = triplet_quantities(w, XA, XP, XN, dF=0.0)
            hinge = relu(g)
            L0 = exact_hinge_loss(w, XA, XP, XN, LAM_C, dF=0.0)
            lhs = L0 - 0.5 * LAM_C * float(w @ w)
            ok = (
                bool(np.all(hinge >= -TOL))
                and float(hinge.sum()) >= -TOL
                and lhs >= -TOL
                and L0 >= 0.5 * LAM_C * float(w @ w) - TOL
            )
            ok_all &= ok
            if not ok:
                print(f"      rep={rep}, w#{j}: sum hinge={hinge.sum():.3e}, L0-lam/2||w||^2={lhs:.3e}")
        # w = 0
        w0 = np.zeros(N_C)
        dp0, dm0, g0, G0 = triplet_quantities(w0, XA, XP, XN, dF=0.0)
        L00 = exact_hinge_loss(w0, XA, XP, XN, LAM_C, dF=0.0)
        ok0 = (
            float(np.max(np.abs(dp0))) == 0.0
            and float(np.max(np.abs(dm0))) == 0.0
            and float(np.max(np.abs(G0))) == 0.0
            and L00 == 0.0
        )
        ok_all &= ok0
        if not ok0:
            print(f"      rep={rep}: at w=0: max|d+|={np.abs(dp0).max()}, max|grad g|={np.abs(G0).max()}, L0={L00}")
    record(
        "(c) ReLU(g)>=0, sum>=0, L0(w)>=lam||w||^2/2, L0(0)=0, grad_w(d+,d-)(0)=0 => 0 in dL0(0)",
        ok_all,
        f"{N_DATA_C} data sets x {N_W_C} weights, N={N_C}, P={P_C}",
    )


# ======================================================================
# (d) embedding distance bounds d_+, d_- in [0, 4)
# ======================================================================
def check_d(rng: np.random.Generator) -> None:
    print("\n--- (d) squared tanh distances in [0, 4) ---")
    XA, XP, XN = make_triplets(rng, N_D, P_D, m=1.0, Delta=0.6)
    dmin = np.inf
    dmax = -np.inf
    for _ in range(N_W_D):
        # log-uniform norms from ~1e-3 to ~1e3 to probe the tanh saturation
        w = rng.standard_normal(N_D)
        w *= 10.0 ** rng.uniform(-3.0, 3.0) / np.sqrt(N_D)
        dp, dm, _, _ = triplet_quantities(w, XA, XP, XN, dF=0.0)
        dmin = min(dmin, float(dp.min()), float(dm.min()))
        dmax = max(dmax, float(dp.max()), float(dm.max()))
    ok = dmin >= -TOL and dmax <= 4.0 + TOL
    record(
        "(d) 0 <= d_+, d_- <= 4 (strictly < 4 in exact arithmetic)",
        ok,
        f"min={dmin:.3e}, max={dmax:.6f} over {N_W_D} weights x {P_D} triplets (float64 tanh saturation may touch 4.0)",
    )


# ======================================================================
# (e) smooth minimisation at d_F = 0: lemma 2 bound + lemma 3 illustration
# ======================================================================
def check_e(rng: np.random.Generator) -> None:
    print("\n--- (e) L-BFGS-B on L_tau at d_F=0: Q <= 2 alpha tau ln2/lambda; lemma 3 demo ---")
    bound_const = 2.0 * ALPHA_E * np.log(2.0) / LAM_E  # = 0.51986...
    print(f"      N={N_E}, P={P_E}, alpha={ALPHA_E}, lambda={LAM_E}, m={M_E}, Delta={DELTA_E}, d_F={DF_E}")
    print(f"      bound: Q <= {bound_const:.6f} * tau")

    XA, XP, XN = make_triplets(rng, N_E, P_E, m=M_E, Delta=DELTA_E)
    ones = np.ones(N_E) / np.sqrt(N_E)

    # gradient self-check (central finite differences) at a random w for both tau
    def fd_grad(fun, w, h=1e-6):
        g = np.empty_like(w)
        for i in range(w.size):
            wp = w.copy()
            wm = w.copy()
            wp[i] += h
            wm[i] -= h
            g[i] = (fun(wp) - fun(wm)) / (2.0 * h)
        return g

    for tau in TAUS_E:
        w_chk = 0.3 * rng.standard_normal(N_E)
        L_chk = lambda w: smooth_loss_grad(w, XA, XP, XN, tau, LAM_E, DF_E)[0]
        G_chk = lambda w: smooth_loss_grad(w, XA, XP, XN, tau, LAM_E, DF_E)[1]
        g_an = G_chk(w_chk)
        g_fd = fd_grad(L_chk, w_chk)
        err = float(np.linalg.norm(g_an - g_fd) / (np.linalg.norm(g_an) + 1e-12))
        record(f"(e-grad) analytic vs central finite-difference gradient, tau={tau}", err < 1e-6, f"rel err = {err:.3e}")

    demo = {}
    all_bound_ok = True
    for tau in TAUS_E:
        L0_val = P_E * tau * np.log(2.0)
        bound_Q = bound_const * tau

        # Primary run: descent from a tiny init so that L_tau(w0) ~= L_tau(0).
        # Line-search descent then certifies L_tau(w_prim) <= L_tau(w0) ~= P*tau*ln2,
        # and since every phi_tau >= 0, Q_prim = ||w_prim||^2/N <= 2 L_tau(w0)/(lambda N)
        # ~= 2 alpha tau ln2 / lambda.  This is a certificate on a point that the
        # global optimum can only beat, so the bound applies to the global optimum.
        w0 = 1e-6 * rng.standard_normal(N_E)
        L_w0, _ = smooth_loss_grad(w0, XA, XP, XN, tau, LAM_E, DF_E)
        slack0 = L_w0 - L0_val

        fun = lambda w: smooth_loss_grad(w, XA, XP, XN, tau, LAM_E, DF_E)
        res_prim = minimize(
            fun,
            w0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 50000, "maxfun": 100000, "ftol": 1e-15, "gtol": 1e-12, "maxls": 40},
        )
        w_prim = res_prim.x
        L_prim, _ = smooth_loss_grad(w_prim, XA, XP, XN, tau, LAM_E, DF_E)
        Q_prim = float(w_prim @ w_prim) / N_E

        # Demo point for the lemma-3 illustration: if the primary run parked at
        # (near-)zero weight, restart once from a larger init so the reported
        # M/sqrt(Q) and accuracies describe a meaningful nontrivial solution.
        retry_note = ""
        w_demo = w_prim
        L_demo = L_prim
        if Q_prim < 1e-8:
            w0b = 0.01 * rng.standard_normal(N_E)
            res_demo = minimize(
                fun, w0b, jac=True, method="L-BFGS-B",
                options={"maxiter": 50000, "maxfun": 100000, "ftol": 1e-15, "gtol": 1e-12, "maxls": 40},
            )
            w_demo = res_demo.x
            L_demo, _ = smooth_loss_grad(w_demo, XA, XP, XN, tau, LAM_E, DF_E)
            retry_note = " (demo restarted from larger init)"

        Q_demo = float(w_demo @ w_demo) / N_E

        # orientation convention of main.tex L227: branch aligned with class-mean
        w_show = w_demo.copy()
        Mhat = float(w_show @ ones)          # M = (w.1)/sqrt(N) under this data model
        if Mhat < 0.0:
            w_show = -w_show
            Mhat = -Mhat
        ratio = Mhat / np.sqrt(Q_demo) if Q_demo > 0 else 0.0
        acc_formula = float(ndtr(M_E * ratio / DELTA_E))

        # Monte-Carlo test accuracy with fresh data from the same distribution
        yt = np.empty(N_TEST_MC)
        yt[: N_TEST_MC // 2] = 1.0
        yt[N_TEST_MC // 2 :] = -1.0
        rng.shuffle(yt)
        Xt = yt[:, None] * ones[None, :] * M_E + DELTA_E * rng.standard_normal((N_TEST_MC, N_E)) / np.sqrt(N_E)
        pred = Xt @ w_show
        acc_mc = float(np.mean((yt * pred > 0) + 0.5 * (yt * pred == 0)))

        ok_bound = Q_prim <= bound_Q * (1.0 + 1e-6) and L_prim <= L_w0 + 1e-9
        all_bound_ok &= ok_bound
        record(
            f"(e) tau={tau}: Q<=bound and descent from L(w0)~=L(0)",
            ok_bound,
            f"Q_prim={Q_prim:.6e} (bound {bound_Q:.6e}), L(w*)/L(0)={L_prim / L0_val:.6f}, "
            f"L(0)=P tau ln2={L0_val:.6f}, L(w0)-L(0)={slack0:+.3e}, "
            f"demo: Q={Q_demo:.6e}, M/sqrt(Q)={ratio:.6f}, Phi(mM/(Delta sqrt Q))={acc_formula:.6f}, "
            f"MC test acc={acc_mc:.6f}{retry_note}",
        )
        demo[tau] = dict(Q=Q_demo, ratio=ratio, acc_formula=acc_formula, acc_mc=acc_mc, bound=bound_Q)

    t_hi, t_lo = TAUS_E[0], TAUS_E[1]
    q_drop = demo[t_hi]["Q"] / demo[t_lo]["Q"] if demo[t_lo]["Q"] > 0 else float("inf")
    print("\n      Lemma 3 illustration (non-consistency):")
    print(
        f"        tau {t_hi:5g} -> {t_lo:5g}:  Q {demo[t_hi]['Q']:.3e} -> {demo[t_lo]['Q']:.3e} "
        f"(drop x{q_drop:.1f}),  bound {demo[t_hi]['bound']:.3e} -> {demo[t_lo]['bound']:.3e}"
    )
    print(
        f"        accuracies: formula {demo[t_hi]['acc_formula']:.6f} -> {demo[t_lo]['acc_formula']:.6f}, "
        f"MC {demo[t_hi]['acc_mc']:.6f} -> {demo[t_lo]['acc_mc']:.6f}   (tie-rule value at w=0 is 1/2)"
    )
    print(
        "        => the norm Q shrinks with tau (bound ~0.52 tau), while the accuracy is set by the"
    )
    print("           direction M/sqrt(Q) and need not decrease toward 1/2.")
    record("(e) lemma 2 bound holds for both tau", all_bound_ok)


# ======================================================================
def main() -> None:
    print("E5 (R2-Q8) lemma verification -- numpy/scipy only (file name kept as 'sympy' per plan)")
    print(f"numpy {np.__version__}, scipy {scipy.__version__}, seed = {SEED}")
    rng = np.random.default_rng(SEED)

    check_a(rng)
    check_b(rng)
    check_c(rng)
    check_d(rng)
    check_e(rng)

    n_pass = sum(1 for _, ok, _ in results if ok)
    n_fail = len(results) - n_pass
    print("\n" + "=" * 72)
    print(f"SUMMARY: {n_pass} PASS, {n_fail} FAIL  (of {len(results)} checks)")
    if n_fail:
        for label, ok, _ in results:
            if not ok:
                print(f"  FAILED: {label}")
    print("=" * 72)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
