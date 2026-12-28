"""Python side of the Mathematica numerical cross-check (AGENTS.md 2.4,
revision 14.4 protocol).

Three-stage protocol (driver: logs/numerical_check_driver.sh or manual):

  1. `python3 compare_numerical_check.py --prep`
       computes the 3 fixed test points and the 3 damped fixed points with
       the SHARED mirror map (see below) and writes
       mathematica/mma_input.csv.
  2. `wolframscript -file zero_T_numerical_check.wl` (from mathematica/)
       reads mma_input.csv, evaluates ITS mirror map at the test points and
       at the Python fixed points, computes its own equation residuals, and
       writes mathematica/zero_T_numerical_check_out.csv.
  3. `python3 compare_numerical_check.py` (no flag)
       cross-checks every quantity with independent algorithms and exits 1
       on ANY failure (every indicator enters the exit code).

Shared mirror map (revision 14.4: "双方真正相同的目标、求积节点、全局最小值
选择和固定点分支"): both languages implement the IDENTICAL deterministic
specification:

  * objective    softplus_tau(g(zbar+u)) + ||u||^2/(2c), same g/softplus;
  * quadrature   same Gauss-Hermite-7 v-grid and weights;
  * starts       0, +-c*grad_g(zbar), +-c*e_i (i=1..3), and +-c*d with
                 d in {(1,1,1)/sqrt3, (1,-1,1)/sqrt3}   (13 deterministic
                 starts, no RNG -> byte-identical selection);
  * solver       damped Newton with the SAME per-start loop (freeze at
                 ||grad|| < 1e-10(1+||u||), 25 iters, 10-step backtracking
                 with acceptance psi_new <= psi + 1e-12 max(1,|psi|), LM
                 fallback u -= c/2 * grad), acceptance rn < 3e-8 (relative),
                 min-eigenvalue > -1e-10, finite; best = smallest psi with
                 tie tolerance 1e-12 max(1,|psi|);
  * failure rule failed nodes (no acceptable start) are masked with their
                 weights and the remaining weights renormalized; the count
                 n_fail is reported on BOTH sides and must agree exactly.

The production envelope (zero_T_tau.envelope_tau) additionally uses 10
random restarts and an exact-ReLU warm-start fallback (a superset heuristic
whose correctness is certified by the 120-point exact-envelope regression);
the mirror map strips those extras so the cross-language check is exact.

Checks performed in stage 3 (all enter the exit code):
  integral     : MMA adaptive NIntegrate (with its own error estimate)
                 vs Python GH-24 deterministic + chunked MC with SE.
  envelope     : MMA multi-start FindMinimum (independent algorithm) vs
                 Python production envelope_tau at the same field points;
                 exact-ReLU envelope vs independent scipy global search.
  map@test-pt  : MMA mirror map vs Python mirror map, rel err < 1e-8.
  fixed point  : a genuine fixed point of the mirror map is found by
                 scipy.optimize.root (hybr, deterministic); MMA evaluates
                 ITS OWN map at that point and reports its residual;
                 residuals must agree < 1e-8 and the fixed point itself
                 must have residual < 1e-4 (both reported separately, no
                 min()).  The damped-iteration cycle average (production
                 final-state protocol) is printed as a diagnostic.

Exit status 1 on any failure.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import root

import zero_T_tau as ztt
from zero_T_core import _gh_nodes3, g_of, grad_g, hess_g, _batched_solve3
from zero_T_tau import _sigmoid, _softplus

ROOT = Path(__file__).resolve().parent
CSV = ROOT.parent / "mathematica" / "zero_T_numerical_check_out.csv"
MMA_IN = ROOT.parent / "mathematica" / "mma_input.csv"

BETA = 20.0
TAU = 0.25
C0 = 0.55
LAM = 0.8
N_NODES = 7

CASES = {1: (0.6, 0.7, 1.3), 2: (1.0, 0.5, 2.1), 3: (0.4, 1.2, 1.7)}
TEST_PTS = {1: np.array([0.5, 0.6, 1.0]),
            2: np.array([1.0, 1.5, 0.9]),
            3: np.array([0.3, 0.4, 1.2])}
FP_START = np.array([1.5, 2.5, 1.25])
FP_ITERS = 400
FP_DAMP = 0.5
FP_TAIL = 100

# 10 deterministic unit directions (identical list in the .wl)
UNIT_STARTS = [np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]),
               np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0]),
               np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]),
               np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0),
               np.array([-1.0, -1.0, -1.0]) / np.sqrt(3.0),
               np.array([1.0, -1.0, 1.0]) / np.sqrt(3.0),
               np.array([-1.0, 1.0, -1.0]) / np.sqrt(3.0)]


def gh3(n):
    nodes, weights = np.polynomial.hermite.hermgauss(n)
    nodes = np.sqrt(2.0) * nodes
    weights = weights / np.sqrt(np.pi)
    grid = np.array(np.meshgrid(nodes, nodes, nodes, indexing="ij")).reshape(3, -1).T
    w = np.prod(np.array(np.meshgrid(weights, weights, weights, indexing="ij"))
                .reshape(3, -1).T, axis=1)
    return grid, w


def softplus(g, tau):
    a = g / tau
    return tau * np.where(a > 0, a + np.log1p(np.exp(-a)), np.log1p(np.exp(a)))


def integral_gh(zbar, dF, c, tau, beta, n=24):
    """Deterministic Gauss-Hermite quadrature of the beta-integral."""
    grid, w = gh3(n)
    eps = np.sqrt(c / beta)
    z = zbar[None, :] + eps * grid
    g = g_of(z, dF)
    return float(np.sum(w * np.exp(-beta * softplus(g, tau))))


def integral_mc(zbar, dF, c, tau, beta, n_chunks=40, chunk=2_000_000):
    """Pseudo-random Monte Carlo of the same integral, with SE estimate."""
    eps = np.sqrt(c / beta)
    rng = np.random.default_rng(12345)
    means = np.empty(n_chunks)
    for k in range(n_chunks):
        u = rng.standard_normal((chunk, 3))
        z = zbar[None, :] + eps * u
        g = g_of(z, dF)
        means[k] = np.mean(np.exp(-beta * softplus(g, tau)))
    return float(means.mean()), float(means.std(ddof=1) / np.sqrt(n_chunks))


def mirror_envelope_tau(zbar, dF, c, tau):
    """The SHARED deterministic multi-start damped Newton (no RNG, no
    exact-ReLU fallback) — byte-identical to the .wl implementation."""
    n = zbar.shape[0]
    best_u = np.zeros((n, 3), dtype=zbar.dtype)
    best_psi = np.full(n, np.inf, dtype=zbar.dtype)
    grad0 = grad_g(zbar)
    starts = [np.zeros_like(best_u), -c * grad0, c * grad0] \
        + [c * d[None, :].astype(zbar.dtype) for d in UNIT_STARTS]
    for uinit in starts:
        uk = uinit.copy()
        cv = np.zeros(n, dtype=bool)
        for _ in range(25):
            z = zbar + uk
            g = g_of(z, dF)
            lam = _sigmoid(g, tau)
            gr = grad_g(z)
            Hg = hess_g(z)
            psi_grad = lam[:, None] * gr + uk / c
            rn = np.linalg.norm(psi_grad, axis=1)
            cv = rn < 1e-10 * (1.0 + np.linalg.norm(uk, axis=1))
            if np.all(cv):
                break
            psi_hess = (lam[:, None, None] * Hg
                        + (lam * (1.0 - lam) / tau)[:, None, None]
                        * gr[:, :, None] * gr[:, None, :]
                        + np.eye(3, dtype=z.dtype)[None] / c)
            du = -_batched_solve3(psi_hess, psi_grad)
            if not np.all(np.isfinite(du)):
                bad = ~np.all(np.isfinite(du), axis=1)
                du[bad] = -psi_grad[bad] * 0.5 * c
            active = ~cv
            step = np.ones(n)
            cur = softplus(g, tau) + np.sum(uk * uk, axis=1) / (2.0 * c)
            accept = np.zeros(n, dtype=bool)
            for _ in range(10):
                pending = active & ~accept
                if not np.any(pending):
                    break
                unew = uk + step[:, None] * du
                gnew = g_of(zbar + unew, dF)
                pnew = softplus(gnew, tau) + np.sum(unew * unew, axis=1) / (2.0 * c)
                decr = pnew <= cur + 1e-12 * np.maximum(1.0, np.abs(cur))
                step_ok = decr & pending
                accept |= step_ok
                uk = np.where(step_ok[:, None], unew, uk)
                cur = np.where(step_ok, pnew, cur)
                step = np.where(pending & ~decr, 0.5 * step, step)
            no_move = active & ~accept
            if np.any(no_move):
                uk = np.where(no_move[:, None], uk - 0.5 * c * psi_grad, uk)
        z = zbar + uk
        g = g_of(z, dF)
        lam = _sigmoid(g, tau)
        gr = grad_g(z)
        Hg = hess_g(z)
        psi = softplus(g, tau) + np.sum(uk * uk, axis=1) / (2.0 * c)
        psi_grad = lam[:, None] * gr + uk / c
        rn = np.linalg.norm(psi_grad, axis=1) / (1.0 + np.linalg.norm(uk, axis=1))
        psi_hess = (lam[:, None, None] * Hg
                    + (lam * (1.0 - lam) / tau)[:, None, None]
                    * gr[:, :, None] * gr[:, None, :]
                    + np.eye(3, dtype=z.dtype)[None] / c)
        eig = np.full(n, np.inf)
        finite_rows = np.all(np.isfinite(psi_hess.reshape(n, -1)), axis=1)
        if np.any(finite_rows):
            eig[finite_rows] = np.linalg.eigvalsh(psi_hess[finite_rows])[:, 0]
        ok = (rn < 3e-8) & (eig > -1e-10) & np.all(np.isfinite(uk), axis=1)
        better = ok & (psi <= best_psi + 1e-12 * np.maximum(1.0, np.abs(best_psi)))
        best_u = np.where(better[:, None], uk, best_u)
        best_psi = np.where(better, psi, best_psi)

    status = np.zeros(n, dtype=np.int8)
    failed = ~np.isfinite(best_psi)
    status[failed] = 1
    best_u[failed] = np.nan
    best_psi[failed] = np.nan
    zstar = zbar + best_u
    g = g_of(zstar, dF)
    lam = _sigmoid(g, tau)
    ghat = lam[:, None] * grad_g(zstar)
    ghat[failed] = np.nan
    return dict(ell=best_psi, u=best_u, zstar=zstar, ghat=ghat, status=status)


def mirror_saddle_map(x, Delta, alpha, dF, grid, w):
    """Zero-T tau saddle map with the SHARED mirror envelope; returns
    (F, n_fail).  Failed nodes (status != 0) are masked with their weights
    and the remaining weights renormalized — identical rule in the .wl."""
    M, q, chi = x
    c = Delta ** 2 * chi
    sq = np.sqrt(max(q, 1e-12))
    y = np.array([1.0, -1.0, 1.0])
    zbar = 1.0 * y[None, :] * M + Delta * sq * grid
    env = mirror_envelope_tau(zbar, dF, c, TAU)
    ok = env["status"] == 0
    n_fail = int(np.sum(~ok))
    ghat = np.where(ok[:, None], env["ghat"], 0.0)
    uu = np.where(ok[:, None], env["u"], 0.0)
    ww = w * ok
    if np.any(ok) and n_fail > 0:
        ww = ww / np.sum(ww)
    termM = float(np.sum(ww * (ghat[:, 0] + ghat[:, 2] - ghat[:, 1])))
    termQ = float(np.sum(ww * np.sum(grid * ghat, axis=1)))
    termChi = float(np.sum(ww * np.sum(uu ** 2, axis=1)))
    M_new = -alpha * 1.0 * chi * termM
    denom = LAM + (alpha * Delta / sq) * termQ
    chi_new = 1.0 / denom if denom > 0 else np.nan
    q_new = M_new ** 2 + (alpha / Delta ** 2) * termChi
    return np.array([M_new, q_new, chi_new]), n_fail


def iterate_fixed_point(Delta, alpha, dF, grid, w):
    """Shared fixed-point protocol: a GENUINE fixed point of the mirror map
    found by scipy.optimize.root (hybr, deterministic, x0 = FP_START).  The
    damped-iteration cycle-average is reported as a diagnostic only (at
    limit-cycle points it can differ from the true root; both sides then
    verify the ROOT).  Returns (fp, residual)."""
    def G(x):
        F, _ = mirror_saddle_map(np.asarray(x, float), Delta, alpha, dF,
                                 grid, w)
        return F - np.asarray(x, float)

    sol = root(G, FP_START, method="hybr",
               options={"maxfev": 300, "xtol": 1e-12})
    fp = np.asarray(sol.x, float)
    if not sol.success:
        return fp, np.inf
    F_at, _ = mirror_saddle_map(fp, Delta, alpha, dF, grid, w)
    res = np.linalg.norm(F_at - fp) / max(np.linalg.norm(fp), 1e-10)
    # diagnostic: damped-iteration cycle average and its residual (the
    # production final-state protocol), reported but not decisive here
    x = FP_START.copy()
    tail = []
    for it in range(FP_ITERS):
        F, _ = mirror_saddle_map(x, Delta, alpha, dF, grid, w)
        x = FP_DAMP * x + (1.0 - FP_DAMP) * F
        if it >= FP_ITERS - FP_TAIL:
            tail.append(x.copy())
    xc = np.mean(tail, axis=0)
    Fc, _ = mirror_saddle_map(xc, Delta, alpha, dF, grid, w)
    resc = np.linalg.norm(Fc - xc) / max(np.linalg.norm(xc), 1e-10)
    print(f"    diag: cycle-avg {np.round(xc, 4)} residual={resc:.2e} "
          f"(production protocol; root used for the cross-check)")
    return fp, res


def test_map_order():
    """Unit test: the production map must return (M, q, chi) in the stated
    order."""
    grid, w = _gh_nodes3(7)
    x = np.array([0.4, 0.5, 1.0])
    F, _ = mirror_saddle_map(x, 0.6, 0.7, 1.3, grid, w)
    assert F.shape == (3,), F.shape
    assert np.all(np.isfinite(F)), F
    c = 0.6 ** 2 * x[2]
    env = ztt.envelope_tau(1.0 * np.array([1.0, -1.0, 1.0])[None, :] * x[0]
                           + 0.6 * np.sqrt(x[1]) * grid, 1.3, c, TAU,
                           single_start=True)
    ok = env["status"] == 0
    ww = w * ok
    ww = ww / np.sum(ww)
    ghat = np.where(ok[:, None], env["ghat"], 0.0)
    termQ = float(np.sum(ww * np.sum(grid * ghat, axis=1)))
    denom = LAM + (0.6 * 0.7 / np.sqrt(x[1])) * termQ
    assert np.isclose(F[2], 1.0 / denom, rtol=1e-12), (F[2], 1.0 / denom)
    assert F[1] >= F[0] ** 2 - 1e-12, (F, "q >= M^2 violated: component order?")
    print("test_map_order: PASS (returns (M, q, chi))")


def prep():
    """Stage 1: write mma_input.csv (test points + Python fixed points)."""
    grid, w = _gh_nodes3(N_NODES)
    rows = []
    for ci in sorted(CASES):
        Delta, alpha, dF = CASES[ci]
        fp, res = iterate_fixed_point(Delta, alpha, dF, grid, w)
        t = TEST_PTS[ci]
        rows.append(dict(case=ci, Delta=Delta, alpha=alpha, dF=dF, tau=TAU,
                         testM=t[0], testQ=t[1], testChi=t[2],
                         fpM=fp[0], fpQ=fp[1], fpChi=fp[2],
                         pyResidual=res))
        print(f"case {ci}: fixed pt = {np.round(fp, 4)} residual={res:.2e}")
    with open(MMA_IN, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print("wrote", MMA_IN)
    return 0


def f_or_nan(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


def i_or_minus(s):
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return -1


def main():
    test_map_order()
    if not CSV.exists():
        print(f"FAIL: {CSV} not found (run zero_T_numerical_check.wl first)")
        return 1
    rows = list(csv.DictReader(open(CSV)))
    # hard guard: an empty/unparseable CSV must FAIL, never pass silently
    # (revision 14.4: the framework must reject wrong/absent evidence)
    if len(rows) != 3:
        print(f"FAIL: expected 3 case rows in {CSV}, got {len(rows)} "
              f"(parse problem? Export quoting bug?)")
        return 1
    ok = True
    grid, w = _gh_nodes3(N_NODES)

    for r in rows:
        ci = int(float(r["case"]))
        Delta = float(r["Delta"])
        alpha = float(r["alpha"])
        dF = float(r["dF"])
        tau = float(r["tau"])
        zbar = np.array([float(r["zbar1"]), float(r["zbar2"]), float(r["zbar3"])])
        int_mma = f_or_nan(r["integral"])
        int_err = f_or_nan(r.get("integralErr") or "inf")
        env_mma = f_or_nan(r["envelope"])
        mma_map = np.array([f_or_nan(r["mapM"]), f_or_nan(r["mapQ"]),
                            f_or_nan(r["mapChi"])])
        n_fail_test = i_or_minus(r.get("nFailAtTest") or -1)
        mma_at_py = np.array([f_or_nan(r["mapAtPyM"]), f_or_nan(r["mapAtPyQ"]),
                              f_or_nan(r["mapAtPyChi"])])
        n_fail_py = i_or_minus(r.get("nFailAtPy") or -1)
        res_mma = f_or_nan(r.get("mmaMapResidualAtPy") or "nan")

        # ---- integral: GH (deterministic) and MC (independent, with SE);
        # near-zero rule: relative 1e-6 where |I| >= 1e-6, else absolute
        # 1e-9 (both reported).  MMA's own NIntegrate error estimate must
        # be bounded. ----
        int_gh = integral_gh(zbar, dF, C0, tau, BETA)
        int_mc, int_se = integral_mc(zbar, dF, C0, tau, BETA)
        e_gh = abs(int_gh - int_mma)
        e_mc = abs(int_mc - int_mma)
        thr = max(1e-6 * abs(int_mma), 1e-9)
        gh_ok = e_gh <= thr
        mc_ok = e_mc <= 3.0 * int_se + thr
        err_ok = np.isfinite(int_err) and int_err <= max(1e-6 * abs(int_mma), 1e-9)
        print(f"case {ci}: integral mma={int_mma:.10e} (mmaErr {int_err:.2e}) "
              f"pyGH={int_gh:.10e} (abs {e_gh:.2e})  pyMC={int_mc:.10e} "
              f"+/- {int_se:.1e} (abs {e_mc:.2e})  thr={thr:.2e}  "
              f"gh_ok={gh_ok} mc_ok={mc_ok} err_ok={err_ok}")
        ok &= gh_ok and mc_ok and err_ok

        # ---- envelope: MMA multi-start FindMinimum (independent algorithm)
        # vs Python PRODUCTION envelope_tau at the same field points ----
        env_py = float(ztt.envelope_tau(zbar[None, :], dF, C0, tau)["ell"][0])
        e_env = abs(env_py - env_mma)
        print(f"        envelope mma={env_mma:.10e}  py={env_py:.10e} "
              f"(abs {e_env:.2e}, rel {e_env / max(abs(env_mma), 1e-30):.2e})")
        ok &= e_env <= 1e-6 * (1.0 + abs(env_mma))

        # ---- exact-ReLU envelope vs independent scipy global reference ----
        from zero_T_core import envelope as envelope_exact
        from scipy.optimize import differential_evolution, minimize
        c_ex = C0

        def true_obj(u):
            z = zbar + np.asarray(u)
            return max(float(g_of(z[None, :], dF)[0]), 0.0) \
                + float(np.dot(u, u) / (2.0 * c_ex))

        best = np.inf
        for u0 in [np.zeros(3), np.array([1.0, -1.0, 1.0]),
                   np.array([-1.0, 1.0, -1.0])]:
            rr = minimize(true_obj, u0, method="BFGS",
                          options={"gtol": 1e-13, "maxiter": 4000})
            best = min(best, rr.fun)
        de = differential_evolution(true_obj, [(-6, 6)] * 3, tol=1e-11,
                                    polish=True, seed=1, maxiter=250,
                                    popsize=15)
        ref_ex = min(best, de.fun)
        env_ex = envelope_exact(zbar[None, :], dF, c_ex, heavy=True)
        e_ex = abs(env_ex["ell"][0] - ref_ex) if env_ex["status"][0] == 0 else np.inf
        print(f"        exact-ReLU envelope py={env_ex['ell'][0]:.10e} "
              f"scipy-global={ref_ex:.10e} (abs {e_ex:.2e}) "
              f"[status {env_ex['status'][0]}]")
        ok &= np.isfinite(e_ex) and e_ex <= 1e-6 * (1.0 + abs(ref_ex))

        # ---- map at the fixed test point: IDENTICAL mirror map on both
        # sides (same objective/nodes/start set/acceptance rule) ----
        t = TEST_PTS[ci]
        py_map, nf_test_py = mirror_saddle_map(t, Delta, alpha, dF, grid, w)
        e_map = np.linalg.norm(py_map - mma_map) / max(np.linalg.norm(mma_map), 1e-10)
        map_ok = np.isfinite(e_map) and (e_map < 1e-8) \
            and nf_test_py == n_fail_test
        print(f"        map@test-pt: py={np.round(py_map, 6)} "
              f"mma={np.round(mma_map, 6)} rel={e_map:.2e} (thr 1e-8) "
              f"n_fail py/mma={nf_test_py}/{n_fail_test} "
              f"{'PASS' if map_ok else 'FAIL'}")
        ok &= map_ok

        # ---- fixed point (revision 14.4): a genuine root of the mirror
        # map (scipy hybr, deterministic); MMA evaluates ITS map at the
        # same point; both residuals are reported separately, must agree,
        # and the fixed point itself must be genuine (< 1e-4). ----
        fp, res_py = iterate_fixed_point(Delta, alpha, dF, grid, w)
        py_at_py, nf_py_py = mirror_saddle_map(fp, Delta, alpha, dF, grid, w)
        e_at_py = np.linalg.norm(py_at_py - mma_at_py) \
            / max(np.linalg.norm(mma_at_py), 1e-10)
        res_py2 = np.linalg.norm(py_at_py - fp) / max(np.linalg.norm(fp), 1e-10)
        resid_agree = np.isfinite(res_mma) and abs(res_py2 - res_mma) < 1e-8
        fp_ok = np.isfinite(e_at_py) and (e_at_py < 1e-8) and resid_agree \
            and (res_py2 < 1e-4) and (res_mma < 1e-4) \
            and nf_py_py == n_fail_py
        print(f"        fixed pt (root): {np.round(fp, 6)} "
              f"residual_py={res_py2:.2e} residual_mma={res_mma:.2e} "
              f"agree={resid_agree}  map@fp rel={e_at_py:.2e} "
              f"n_fail py/mma={nf_py_py}/{n_fail_py} "
              f"{'PASS' if fp_ok else 'FAIL'}")
        ok &= fp_ok

    print("OVERALL:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--prep" in sys.argv:
        sys.exit(prep())
    sys.exit(main())
