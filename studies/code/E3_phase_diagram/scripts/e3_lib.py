"""e3_lib.py -- E3 (R1-M2) zero-temperature phase-diagram library.

Reuses the shared tau=0.25 zero-T solver in code/common (zt_core / zt_quad)
WITHOUT modifying those files (they are verbatim copies per common/PROVENANCE.md).
All E3-specific logic lives here:

  * M=0 (trivial) branch: pin M=0 and solve the (q,chi) subsystem; then the
    alignment stability lambda_align = dF_M/dM|_{M=0} is computed from the
    envelope Hessian H_env = d^2 ell*/d zbar^2 (Schur complement of the inner
    Hessian).  lambda_align = 1 is the threshold above which alignment appears
    spontaneously (equivalently d^2 e0/dM^2 = 0).
  * zero-T energy density  e0 = alpha E[ell*] + lam q/2 - (q-M^2)/(2 chi)
    (main.tex eq:zeroT_energy).
  * aligned-branch enumeration via multi-start + clustering.

Notation (current manuscript): q = self-overlap (paper Q), chi = beta(Q-q) limit,
M = alignment, tau = 0.25 fixed.
"""
from __future__ import annotations

import math

import numpy as np

from zt_core import (ZeroTSolver, zeroT_observables, g_of, grad_g, hess_g,
                     sigmoid_stable, norm_cdf)
from zt_quad import make_nodes, envelope_fast

Y3 = np.array([1.0, -1.0, 1.0])
I3 = np.eye(3)


# ---------------------------------------------------------------------------
# M = 0 branch: pin M, solve (q, chi)
# ---------------------------------------------------------------------------
def m0_map(q, chi, alpha, delta, dF, lam, tau, v, w, env_seed=0, env_kw=None):
    """One evaluation of the M=0 2-D map (q, chi) -> (q', chi') + observables."""
    env_kw = dict(env_kw or {})
    c = delta ** 2 * chi
    if not (q > 1e-14 and chi > 1e-10 and np.isfinite(c)):
        return np.nan, np.nan, dict(status="invalid_state")
    zbar = delta * math.sqrt(q) * v  # m*y*M = 0 exactly
    env = envelope_fast(zbar, dF, c, tau, seed=env_seed, **env_kw)
    if env["n_fail"]:
        return np.nan, np.nan, dict(status="integration_failed",
                                    n_fail=int(env["n_fail"]),
                                    fail_mass=float(np.sum(w[env["status"] != 0])))
    gh = env["ghat"]
    termM = float(np.sum(w * (gh[:, 0] + gh[:, 2] - gh[:, 1])))  # ~0 at M=0
    termQ = float(np.sum(w * np.sum(v * gh, axis=1)))
    termChi = float(np.sum(w * np.sum(env["u"] ** 2, axis=1)))
    ell = float(np.sum(w * env["psi"]))
    q_new = (alpha / delta ** 2) * termChi
    denom = lam + (alpha * delta / math.sqrt(q)) * termQ
    chi_new = 1.0 / denom if denom > 0.0 else np.nan
    e0 = alpha * ell + lam * q / 2.0 - q / (2.0 * chi)  # M=0
    return q_new, chi_new, dict(status="ok", termM=termM, termQ=termQ,
                                termChi=termChi, ell=ell, e0=e0,
                                n_fail=0, fail_mass=0.0)


def solve_m0(alpha, delta, dF, lam, tau, v, w, q0=1.0, chi0=1.0 / 0.8,
             max_iter=400, tol=1e-10, damping=0.7, anderson=8,
             anderson_from=0.05, eta_floor=0.5, env_seed=0, env_kw=None,
             fp_cap=40, soft_tol=None):
    """Solve the M=0 2-D fixed point with damped + Anderson iteration.

    Convergence is decided only by the full-map residual recomputed at the final
    state (same discipline as zt_core.ZeroTSolver.solve).  Anderson acceleration
    is engaged in the polishing phase (res < anderson_from) to handle the slow
    convergence near the M=0 instability threshold.
    """
    x = np.array([float(q0), float(chi0)])
    accept = soft_tol if soft_tol is not None else tol
    res_hist = []
    eta = damping
    x_prev = r_prev = None
    DX, DR = [], []
    res_prev = np.inf
    best_res = np.inf
    stall_count = 0
    for it in range(max_iter):
        qn, cn, obs = m0_map(x[0], x[1], alpha, delta, dF, lam, tau, v, w,
                             env_seed, env_kw)
        if not (np.isfinite(qn) and np.isfinite(cn)):
            return dict(converged=False, q=np.nan, chi=np.nan, status=obs.get("status"),
                        residual=np.inf, n_iter=it + 1, obs=obs)
        r = np.array([qn - x[0], cn - x[1]])
        res = float(np.linalg.norm(r) / (1.0 + np.linalg.norm(x)))
        res_hist.append(res)
        # hard cap on the fixed-point phase: critical slowing (res ~0.99/iter)
        # would otherwise burn max_iter; switch to Newton after fp_cap iterations.
        if it >= fp_cap - 1:
            break
        # Anderson acceleration in the polishing phase (mirrors ZeroTSolver.solve)
        x_and = None
        if (anderson and res < anderson_from and r_prev is not None
                and np.all(np.isfinite(x_prev))):
            DX.append(x - x_prev)
            DR.append(r - r_prev)
            if len(DX) > anderson:
                DX.pop(0)
                DR.pop(0)
            Rmat = np.stack(DR, axis=1)
            Xmat = np.stack(DX, axis=1)
            try:
                Qm, Rp = np.linalg.qr(Rmat)
                if Rp.shape[1] and abs(Rp[-1, -1]) > 1e-12:
                    gam = np.linalg.solve(Rp, Qm.T @ r)
                    cand = x + r - (Xmat + Rmat) @ gam
                    if (np.all(np.isfinite(cand))
                            and np.linalg.norm(cand - x) < 10.0 * (1.0 + np.linalg.norm(x))):
                        x_and = cand
            except np.linalg.LinAlgError:
                x_and = None
        if x_and is not None:
            x_new = (1.0 - eta) * x + eta * x_and
        else:
            x_new = x + eta * r
        if not np.all(np.isfinite(x_new)):
            return dict(converged=False, q=np.nan, chi=np.nan, status="diverge",
                        residual=res, n_iter=it + 1, obs=obs)
        # adaptive damping (mirrors ZeroTSolver.solve)
        if res > 2.0 * res_prev:
            eta = max(0.2, eta * 0.5)
        elif res > 1.10 * res_prev:
            eta = max(eta_floor, eta * 0.8)
        else:
            eta = min(damping, eta * 1.1)
        x_prev, r_prev, res_prev = x.copy(), r.copy(), res
        x = x_new
        if x[1] <= 0.0:
            return dict(converged=False, q=float(x[0]), chi=float(x[1]),
                        status="chi_nonpositive", residual=res, n_iter=it + 1, obs=obs)
        if res < accept:
            break
    qn, cn, obs = m0_map(x[0], x[1], alpha, delta, dF, lam, tau, v, w,
                         env_seed, env_kw)
    if np.isfinite(qn) and np.isfinite(cn):
        res_final = float(np.linalg.norm([qn - x[0], cn - x[1]]) / (1.0 + np.linalg.norm(x)))
    else:
        res_final = np.inf
    accept = soft_tol if soft_tol is not None else tol
    conv = bool(res_final < accept and obs.get("n_fail", 0) == 0 and x[1] > 0 and x[0] > 0)
    soft = conv and soft_tol is not None and res_final >= tol
    # Newton fallback: some points (critical slowing in the (q,chi) direction)
    # stall the damped/Anderson iteration; scipy's hybr converges in ~40 evals.
    if not conv:
        # Robust fallback (secondary-bifurcation / high-dF hard points): the
        # damped/Anderson sweep stalls there, and the finite-difference hybr root
        # also fails; scipy least_squares with Levenberg-Marquardt is much more
        # robust (converges in ~40-60 evals where hybr diverges).
        try:
            from scipy.optimize import least_squares as _ls
            from scipy.optimize import root as _root
            def _resid(z):
                qz, cz = float(z[0]), float(z[1])
                qn2, cn2, o2 = m0_map(qz, cz, alpha, delta, dF, lam, tau, v, w,
                                      env_seed, env_kw)
                return np.array([qn2 - qz, cn2 - cz])
            starts = [x, np.array([1.0, 1.25]), np.array([0.5, 1.0]),
                      np.array([0.2, 2.0]), np.array([1.5, 1.0])]
            seen = set()
            for x0g in starts:
                if not np.all(np.isfinite(x0g)):
                    continue
                key = tuple(round(float(z), 3) for z in x0g)
                if key in seen:
                    continue
                seen.add(key)
                sol = None
                try:
                    r = _ls(_resid, x0g, method="lm", max_nfev=120)
                    if r.success:
                        sol = r.x
                except Exception:
                    pass
                if sol is None:
                    try:
                        r = _root(_resid, x0g, method="hybr", options={"maxfev": 80})
                        if r.success:
                            sol = r.x
                    except Exception:
                        pass
                if sol is None:
                    continue
                qn2, cn2, o2 = m0_map(sol[0], sol[1], alpha, delta, dF, lam,
                                      tau, v, w, env_seed, env_kw)
                rf = np.linalg.norm([qn2 - sol[0], cn2 - sol[1]]) / (1.0 + np.linalg.norm(sol))
                if np.isfinite(rf) and rf < accept and sol[1] > 0 and sol[0] > 0:
                    return dict(converged=True, q=float(sol[0]), chi=float(sol[1]),
                                status=("soft" if (soft_tol is not None and rf >= tol)
                                        else o2.get("status", "least_squares")),
                                residual=float(rf), n_iter=it + 1, obs=o2)
        except Exception:
            pass
    return dict(converged=conv, q=float(x[0]), chi=float(x[1]),
                status=("soft" if soft else obs.get("status", "ok")),
                residual=res_final, n_iter=it + 1, obs=obs)


# ---------------------------------------------------------------------------
# envelope Hessian H_env = d^2 ell*/d zbar^2 and the M=0 alignment stability
# ---------------------------------------------------------------------------
def env_hessian_at(zbar, dF, c, tau, env_seed, env_kw):
    """Run the envelope and recompute H_env (the envelope-value Hessian).

    H_env = h' - h' (h' + I/c)^{-1} h'  (Schur complement), with
    h' = lam Hess g + (lam(1-lam)/tau) grad g grad g^T at z* = zbar + u*.
    Returns (H_env [n,3,3], env dict).
    """
    env_kw = dict(env_kw or {})
    env = envelope_fast(zbar, dF, c, tau, seed=env_seed, **env_kw)
    zstar = env["zstar"]
    g = g_of(zstar, dF)
    lam = sigmoid_stable(g, tau)
    gr = grad_g(zstar)
    Hg = hess_g(zstar)
    hp = (lam[:, None, None] * Hg
          + (lam * (1.0 - lam) / tau)[:, None, None]
          * gr[:, :, None] * gr[:, None, :])
    hess = hp + I3[None] / c
    try:
        inv = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(hess)
    Henv = hp - np.einsum("nij,njk,nkl->nil", hp, inv, hp)
    return Henv, env


def lambda_align_at_m0(alpha, delta, dF, lam, tau, q, chi, v, w, m=1.0,
                       env_seed=0, env_kw=None):
    """Alignment stability of M=0: lambda_align = dF_M/dM|_{M=0}.

    lambda_align = - alpha m^2 chi E_v[ sum_ij y_i y_j H_env_ij ],
    y = (1,-1,1).  M=0 is linearly stable iff lambda_align < 1 (equivalently
    d^2 e0/dM^2 = (1 - lambda_align)/chi > 0).
    """
    c = delta ** 2 * chi
    zbar = delta * math.sqrt(q) * v
    Henv, env = env_hessian_at(zbar, dF, c, tau, env_seed, env_kw)
    if env["n_fail"]:
        return np.nan, env
    # per-node y^T H_env y
    qv = np.einsum("i,nij,j->n", Y3, Henv, Y3)
    lam_align = -alpha * m * m * chi * float(np.sum(w * qv))
    return lam_align, env


# ---------------------------------------------------------------------------
# zero-T energy density
# ---------------------------------------------------------------------------
def e0_of(alpha, lam, M, q, chi, ell_mean):
    return alpha * ell_mean + lam * q / 2.0 - (q - M * M) / (2.0 * chi)


# ---------------------------------------------------------------------------
# aligned-branch enumeration
# ---------------------------------------------------------------------------
def initial_states(alpha, delta, dF, ref):
    """Same init scheme as E2 (e2_zeroT_scan.initial_states), for continuity."""
    out = []
    r = ref.get((round(float(alpha), 4), round(float(delta), 4), round(float(dF), 4)))
    if r is not None and r.get("converged"):
        chi20 = 20.0 * (r["Q"] - r["q"])
        if chi20 > 1e-8:
            out.append(("beta20_mapped", (r["M"], r["Q"], chi20)))
    out.append(("generic", (1.5, 2.5, 1.0 / 0.8)))
    out.append(("small", (0.3, 0.8, 0.10)))
    out.append(("large", (2.0, 4.5, 0.75)))
    out.append(("near_trivial", (0.02, 0.05, 2.0)))
    seen, uniq = set(), []
    for lbl, x0 in out:
        k = tuple(round(v, 10) for v in x0)
        if k in seen:
            continue
        seen.add(k)
        uniq.append((lbl, x0))
    return uniq


def solve_aligned(alpha, delta, dF, lam, tau, v, w, ref, env_seed=0, env_kw=None,
                  outer=None, early_break=True, trivial_M_tol=1e-4,
                  extra_init=None, extra_inits=None,
                  newton_only=False, newton_maxfev=None, soft_tol=None):
    """Enumerate aligned fixed points from several starts.

    With early_break=True (default), stops once a converged NON-trivial
    (aligned) fixed point is found -- sufficient for the coarse phase diagram
    (existence + energy of the aligned branch).  Set early_break=False to
    enumerate all branches at diagnostic points.

    ``extra_init`` / ``extra_inits``: optional (M, q, chi) warm starts tried
    FIRST (parameter-line continuation / E1 zero-T reference), which massively
    improve the aligned-branch hit rate near the spinodal.
    """
    outer = dict(outer or {})
    solver = ZeroTSolver(m=1.0, delta=delta, alpha=alpha, dF=dF, lam=lam,
                         tau=tau, v=v, w=w, env_impl="fast", env_seed=env_seed,
                         env_kw=env_kw)
    rows = []
    inits = list(initial_states(alpha, delta, dF, ref))
    warm = []
    if extra_init is not None:
        warm.append(extra_init)
    if extra_inits:
        warm.extend(extra_inits)
    for i, x0 in enumerate(reversed(warm)):
        if np.all(np.isfinite(np.asarray(x0, dtype=float))):
            lab = "warm" if (extra_init is not None and i == len(warm) - 1
                             and not extra_inits) else "warm%d" % i
            inits.insert(0, (lab, tuple(float(z) for z in x0)))

    # ---- 1) Newton (scipy hybr) from the warm starts first: fast (~12 evals)
    #         and robust where the damped iteration stalls at moderate/high alpha
    tol = float(outer.get("tol", 1e-10))
    accept = soft_tol if soft_tol is not None else tol
    newton_done = False
    n_newton = 0
    try:
        from scipy.optimize import root as _root
        def _resid(x):
            F, o = solver.saddle_map(np.asarray(x, dtype=float))
            return np.asarray(F) - np.asarray(x, dtype=float)
        for lbl, x0 in inits:
            if n_newton >= 3:      # cap the number of Newton starts
                break
            n_newton += 1
            try:
                r = _root(_resid, np.asarray(x0, dtype=float), method="hybr",
                          options={"maxfev": int(newton_maxfev or 120)})
            except Exception:
                continue
            if not r.success:
                continue
            try:
                F2, o2 = solver.saddle_map(np.asarray(r.x, dtype=float))
                rf = float(np.linalg.norm(np.asarray(F2) - r.x) / (1.0 + np.linalg.norm(r.x)))
            except Exception:
                continue
            M, q, chi = (float(r.x[0]), float(r.x[1]), float(r.x[2]))
            if rf < accept and q > 0 and chi > 0:
                rows.append(dict(init=lbl + "+newton", converged=True, M=M, q=q,
                                 chi=chi, residual=rf,
                                 status=o2.get("status", "newton"),
                                 ell_mean=o2.get("ell_mean", np.nan)))
                if early_break and abs(M) >= trivial_M_tol:
                    newton_done = True
                    break
    except Exception:
        pass
    if newton_done:
        return rows
    if newton_only:
        # fail-fast mode: skip the expensive fixed-point enumeration + Newton
        # fallback; hard points are simply reported as "aligned not found".
        return rows

    # ---- 2) damped/Anderson fixed point (handles branch-switching regions)
    for lbl, x0 in inits:
        try:
            rec = solver.solve(x0=x0, tol=float(outer.get("tol", 1e-10)),
                               max_iter=int(outer.get("max_iter", 400)),
                               damping=float(outer.get("damping", 1.0)),
                               anderson=int(outer.get("anderson", 8)),
                               anderson_from=float(outer.get("anderson_from", 0.05)),
                               eta_floor=float(outer.get("eta_floor", 0.5)))
        except Exception as exc:
            rows.append(dict(init=lbl, converged=False, M=np.nan, q=np.nan,
                             chi=np.nan, residual=np.inf, status="EXC:" + str(exc)[:80]))
            continue
        obs = rec.get("obs") or {}
        M, q, chi = rec["x"]
        conv_rec = bool(rec["converged"]) or rec["residual"] < accept
        rows.append(dict(init=lbl, converged=conv_rec, M=M, q=q,
                         chi=chi, residual=rec["residual"],
                         status=("soft" if (conv_rec and not rec["converged"])
                                 else obs.get("status", "unknown")),
                         ell_mean=obs.get("ell_mean", np.nan)))
        if early_break and conv_rec and np.isfinite(M) and abs(M) >= trivial_M_tol:
            break
    # Newton fallback: the 3-D fixed point (M,q,chi) can have a small basin of
    # attraction at moderate/high alpha, where the damped iteration stalls even
    # from a good warm start.  scipy's hybr converges in ~12-15 evaluations.
    have_aligned = any(r["converged"] and np.isfinite(r["M"])
                       and abs(r["M"]) >= trivial_M_tol for r in rows)
    if not have_aligned:
        try:
            from scipy.optimize import root as _root
            def _resid(x):
                F, o = solver.saddle_map(np.asarray(x, dtype=float))
                return np.asarray(F) - np.asarray(x, dtype=float)
            cands = []
            for lbl, x0 in inits:
                cands.append((lbl, np.asarray(x0, dtype=float)))
                if len(cands) >= 3:
                    break
            for lbl, x0 in cands:
                try:
                    r = _root(_resid, x0, method="hybr", options={"maxfev": int(newton_maxfev or 120)})
                except Exception:
                    continue
                if not r.success:
                    continue
                try:
                    F2, o2 = solver.saddle_map(np.asarray(r.x, dtype=float))
                    rf = float(np.linalg.norm(np.asarray(F2) - r.x) / (1.0 + np.linalg.norm(r.x)))
                except Exception:
                    continue
                M, q, chi = (float(r.x[0]), float(r.x[1]), float(r.x[2]))
                if rf < accept and q > 0 and chi > 0:
                    rows.append(dict(init=lbl + "+newton", converged=True, M=M, q=q,
                                     chi=chi, residual=rf,
                                     status=o2.get("status", "newton"),
                                     ell_mean=o2.get("ell_mean", np.nan)))
                    if abs(M) >= trivial_M_tol:
                        break
        except Exception:
            pass
    return rows


def cluster_branches(rows, trivial_M_tol=1e-4, M_atol=5e-3, q_rtol=0.05, chi_rtol=0.05):
    """Group converged rows into branches; label trivial = |M| < tol."""
    conv = [r for r in rows if r["converged"] and np.isfinite(r["M"])]
    clusters = []
    for r in conv:
        if abs(r["M"]) < trivial_M_tol:
            lbl = "trivial"
        else:
            lbl = "aligned"
        placed = False
        for c in clusters:
            if c["label"] != lbl:
                continue
            if (abs(c["M"] - r["M"]) <= M_atol
                    and abs(c["q"] - r["q"]) <= q_rtol * max(abs(c["q"]), 1e-6)
                    and abs(c["chi"] - r["chi"]) <= chi_rtol * max(abs(c["chi"]), 1e-6)):
                c["members"].append(r)
                placed = True
                break
        if not placed:
            clusters.append(dict(label=lbl, M=r["M"], q=r["q"], chi=r["chi"],
                                 members=[r]))
    return clusters
