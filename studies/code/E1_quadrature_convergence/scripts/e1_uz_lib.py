"""E1-UZ library: numerical-method battery primitives for the ZERO-T AT region.

Companion to ``e1_unstable_zerot.py`` (R1-M5, zero-temperature AT unstable
region).  Imports the read-only common modules (``code/common/zt_core.py``,
``code/common/zt_quad.py``) and the production zero-T core
(``e1_zt_at.py``) but does not modify any of them.

Everything here is additive and traceable:

* ``solve_saddle``   -- damped/Anderson fixed-point solve of the zero-T map on a
  FROZEN node set, with configurable cold starts / damping / Anderson schedule,
  optional warm start (continuation) and a hard per-solve wall-clock cap.
* ``at_eval``        -- same-tau AT replicon  lambda_AT0 = 1/chi^2 - alpha D^4 K_AT0
  with (i) the analytic Hessian of g, (ii) the long-double compensated sums and
  (iii) an optional finite-difference Hessian of g; per-node contribution
  statistics for the cancellation budget.
* ``envelope_alt``   -- extra certified envelope minima at nodes with multiple
  local minima (branch-choice sensitivity of K_AT0) plus a flag for a *better*
  minimum than the one the production envelope returned.
* ``envelope_diag``  -- which envelope starts / implementations rescue the
  failing nodes at a given state (failure diagnosis).
* ``continuation_path`` -- warm-started stepping in (alpha, dF, Delta) from a
  resolved neighbour into a hard point.
* ``hess_g_fd``      -- central-difference Hessian of g.
"""

from __future__ import annotations

import math
import signal
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3]                     # studies/
COMMON = ROOT / "code" / "common"
SCRIPTS = _HERE.parent
for _p in (str(COMMON), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from zt_core import (ZeroTSolver, g_of, grad_g, hess_g, envelope_tau,   # noqa: E402
                     sigmoid_stable)
from zt_quad import (envelope_fast, nodes_gh, nodes_mc, nodes_sobol,    # noqa: E402
                     _newton_fast, _certify_fast)
import e1_zt_at as prod                                                 # noqa: E402

Y3 = np.array([1.0, -1.0, 1.0])
NAN = float("nan")
INF = float("inf")

# production cold starts (same order as e1_zt_at.solve_point)
PROD_STARTS = ((1.5, 2.5, 1.0 / 0.8), (0.5, 1.2, 0.2), (1.2, 1.6, 0.4))
# extra cold starts for the multistart solver variant
EXTRA_STARTS = ((0.2, 0.5, 0.5), (1.0, 3.0, 0.8), (0.1, 0.3, 1.5),
                (1.8, 1.0, 0.3), (0.5, 2.0, 1.2), (0.05, 0.1, 2.0),
                (2.2, 2.0, 0.6))

_NODE_CACHE: dict = {}


class SolveTimeout(Exception):
    pass


def _alarm(signum, frame):          # noqa: ARG001
    raise SolveTimeout()


def get_nodes(kind: str, n: int, seed: int = 0):
    """Frozen 3-D Gaussian node set (cached per worker process)."""
    key = (str(kind), int(n), int(seed))
    if key not in _NODE_CACHE:
        _NODE_CACHE[key] = prod.make_nodes(kind, n, seed)
    return _NODE_CACHE[key]


def node_label(kind: str, n: int, seed: int) -> str:
    return f"{kind}{int(n)}_s{int(seed)}"


# ---------------------------------------------------------------------------
# finite-difference Hessian of g
# ---------------------------------------------------------------------------
def hess_g_fd(z: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """Central-difference d2g/dz_i dz_j, symmetrised.  z: (n, 3)."""
    n = z.shape[0]
    H = np.empty((n, 3, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        gp = grad_g(z + e[None, :])
        gm = grad_g(z - e[None, :])
        H[:, :, j] = (gp - gm) / (2.0 * h)
    return 0.5 * (H + H.transpose(0, 2, 1))


# ---------------------------------------------------------------------------
# zero-T saddle solve (frozen node set)
# ---------------------------------------------------------------------------
def _solve_row(best, attempts, wall_s, label=""):
    M, q, chi = (float(best["x"][0]), float(best["x"][1]), float(best["x"][2]))
    obs = best.get("obs") or {}
    row = dict(
        label=label,
        status=("ok" if best.get("converged") else "saddle_not_converged"),
        M=M, q=q, chi=chi,
        residual=float(best.get("residual", NAN)),
        n_iter=int(best.get("n_iter", 0)),
        n_eval=int(obs.get("n_eval", 0)),
        wall_s=float(wall_s),
        start_id=int(best.get("_start", -1)),
        damping_used=float(best.get("_damping", NAN)),
        warm=bool(best.get("_start", -1) == -1),
        map_status=str(obs.get("status", "")),
        n_fail=int(obs.get("n_fail", 0)),
        fail_mass=float(obs.get("fail_mass", 0.0)),
        res_recheck=float(obs.get("res_recheck", NAN)),
        n_attempts=len(attempts),
        n_converged=int(sum(1 for a in attempts if a.get("converged"))),
        res_hist_tail=[float(v) for v in obs.get("res_history_tail", [])],
    )
    row["_attempts"] = [dict(converged=bool(a.get("converged")),
                             status=str(a.get("status", "")),
                             residual=float(a.get("residual", NAN)),
                             n_iter=int(a.get("n_iter", 0)),
                             start=int(a.get("_start", -1)),
                             damping=float(a.get("_damping", NAN)),
                             timeout=bool(a.get("_timeout", False)))
                        for a in attempts]
    return row


def solve_saddle(alpha, dF, delta, v, w, *, m=1.0, lam=0.8, tau=0.25,
                 starts=PROD_STARTS, damping=None, anderson=8, tol=1e-7,
                 max_iter=200, env_seed=0, env_impl="fast", env_kw=None,
                 warm_start=None, selection="first", timeout=0.0,
                 label=""):
    """Solve the zero-T saddle map on the FROZEN node set (v, w).

    ``damping=None`` reproduces the production schedule
    ((1.0, 0.5) for the first start, (1.0,) for the others) and
    ``selection='first'`` reproduces the production first-converged rule.

    Returns ``(row, env_best)`` where ``env_best`` is the envelope dict at the
    FINAL returned state (None if the solve never produced an envelope).
    """
    t0 = time.time()
    s = ZeroTSolver(m=m, delta=delta, alpha=alpha, dF=dF, lam=lam, tau=tau,
                    v=v, w=w, env_impl=env_impl, env_seed=env_seed,
                    env_kw=dict(env_kw or {}))
    starts = tuple(tuple(float(y) for y in x) for x in (starts or ()))

    # per-start damping schedule
    if damping is None:
        dls = ((1.0, 0.5), (1.0,), (1.0,))
    elif isinstance(damping, (int, float)):
        dls = ((float(damping),),) * max(1, len(starts))
    else:
        dls = tuple(((float(d),) if isinstance(d, (int, float)) else tuple(float(x) for x in d))
                    for d in damping)
    sched = []
    if warm_start is not None:
        sched.append((tuple(float(x) for x in warm_start), 1.0, -1))
    for si, x0 in enumerate(starts):
        for d in dls[si % len(dls)]:
            sched.append((x0, float(d), si))

    attempts = []
    for (x0, d, si) in sched:
        rr = None
        timed = False
        if timeout and timeout > 0:
            try:
                signal.signal(signal.SIGALRM, _alarm)
                signal.alarm(max(1, int(timeout)))
            except (ValueError, OSError):
                timeout = 0.0       # not the main thread: no cap available
        try:
            rr = s.solve(x0=np.array(x0, dtype=float), max_iter=max_iter,
                         tol=tol, damping=d, anderson=anderson)
            rr["_env"] = s.last_env
        except SolveTimeout:
            timed = True
            rr = dict(x=(NAN, NAN, NAN), converged=False, status="timeout",
                      residual=INF, n_iter=0, obs={})
        except Exception as exc:                      # a crash is data too
            rr = dict(x=(NAN, NAN, NAN), converged=False,
                      status=f"exception:{type(exc).__name__}", residual=INF,
                      n_iter=0, obs={})
        finally:
            if timeout and timeout > 0:
                try:
                    signal.alarm(0)
                except (ValueError, OSError):
                    pass
        rr["_start"] = si
        rr["_damping"] = d
        rr["_timeout"] = timed
        attempts.append(rr)
        if selection == "first" and rr.get("converged"):
            break

    if selection == "first":
        best = attempts[0]
        for a in attempts:
            if a.get("converged"):
                best = a
                break
    else:   # best_residual: prefer converged, then smallest residual
        def _key(a):
            conv = bool(a.get("converged"))
            return (0 if conv else 1, float(a.get("residual", INF)))
        best = min(attempts, key=_key)

    row = _solve_row(best, attempts, time.time() - t0, label=label)
    env = best.get("_env") if isinstance(best.get("_env"), dict) else None
    return row, env


# ---------------------------------------------------------------------------
# AT replicon at a fixed state
# ---------------------------------------------------------------------------
def _envelope_for_state(M, q, chi, dF, delta, v, tau, env_seed, env_impl,
                        env_kw):
    c = delta ** 2 * max(chi, 1e-14)
    zbar = Y3[None, :] * M + delta * math.sqrt(max(q, 1e-14)) * v
    if env_impl == "fast":
        return envelope_fast(zbar, dF, c, tau, seed=env_seed, **env_kw), zbar, c
    return envelope_tau(zbar, dF, c, tau, seed=env_seed, **env_kw), zbar, c


def at_eval(alpha, dF, delta, v, w, M, q, chi, *, env=None, lam=0.8, tau=0.25,
            env_seed=0, env_impl="fast", env_kw=None, fd_hess=False,
            fd_h=1e-5, label=""):
    """lambda_AT^0 = 1/chi^2 - alpha*Delta^4*K_AT^0 at the state (M, q, chi).

    Adds the long-double compensated terms, per-node contribution statistics
    (cancellation / heavy-tail budget) and optionally the finite-difference
    Hessian variant.  Failed envelope nodes are reported, never dropped.
    """
    out = dict(label=label, status="invalid_state", lamAT0=NAN, KAT=NAN,
               term1=NAN, term2=NAN, KAT_fd=NAN, lamAT0_fd=NAN,
               KAT_ld=NAN, term1_ld=NAN, term2_ld=NAN, lamAT0_ld=NAN,
               KAT_sum_fsum=NAN, n_fail=0, fail_mass=0.0,
               frac_divergent=0.0, kat_se_mc=NAN, max_node_frac=NAN,
               top1pct_mass=NAN, n_neg_G=0, env_n_fallback=0)
    if not (np.all(np.isfinite([M, q, chi])) and q > 1e-14 and chi > 1e-12):
        return out
    if env is None:
        env, zbar, c = _envelope_for_state(M, q, chi, dF, delta, v, tau,
                                           env_seed, env_impl, env_kw or {})
    else:
        c = delta ** 2 * chi
    n_fail = int(env["n_fail"])
    out["n_fail"] = n_fail
    out["fail_mass"] = float(np.sum(w[env["status"] != 0])) if n_fail else 0.0
    out["env_n_fallback"] = int(env.get("n_fallback", 0))
    if n_fail:
        out["status"] = "integration_failed"
        return out

    z = env["zstar"]
    g = g_of(z, dF)
    lamv = sigmoid_stable(g, tau)
    gr = grad_g(z)
    hg = hess_g(z)
    htau = lamv[:, None, None] * hg \
        + (lamv * (1.0 - lamv) / tau)[:, None, None] * gr[:, :, None] * gr[:, None, :]
    eye = np.eye(3)[None]
    try:
        inv = np.linalg.inv(eye + c * htau)
    except np.linalg.LinAlgError:
        out["status"] = "singular_response"
        return out
    G = -(htau @ inv)
    trG2 = np.sum(G * G, axis=(1, 2))
    fin = np.isfinite(trG2)
    out["frac_divergent"] = float(np.sum(w[~fin]))
    if not np.all(fin):
        out["status"] = "divergent_curvature"
        return out
    out["n_neg_G"] = int(np.sum(trG2 < 0))

    wl = w * trG2
    kat = float(np.sum(wl))
    kat_ld = float(np.sum(wl.astype(np.longdouble), dtype=np.longdouble))
    kat_fsum = float(math.fsum(wl.tolist()))
    chi_ld = np.longdouble(float(chi))
    term1_ld = np.longdouble(1.0) / (chi_ld * chi_ld)
    term2_ld = (np.longdouble(float(alpha)) * np.longdouble(float(delta)) ** 4
                * np.longdouble(kat_ld))
    lam_ld = float(term1_ld - term2_ld)
    term1 = 1.0 / float(chi) ** 2
    term2 = float(alpha) * float(delta) ** 4 * kat
    out.update(status="ok", lamAT0=term1 - term2, KAT=kat, term1=term1,
               term2=term2, KAT_ld=kat_ld, term1_ld=float(term1_ld),
               term2_ld=float(term2_ld), lamAT0_ld=lam_ld,
               KAT_sum_fsum=kat_fsum,
               max_node_frac=float(np.max(wl) / kat) if kat != 0 else NAN,
               top1pct_mass=float(np.sum(np.sort(wl)[-max(1, len(wl) // 100):]) / kat)
               if kat != 0 else NAN)
    nn = int(len(wl))
    if nn > 2:
        var = float(np.var(trG2, ddof=1))
        # (1/n) weight -> SE under independent sampling (conservative for QMC)
        out["kat_se_mc"] = float(math.sqrt(max(0.0, var) / nn))

    if fd_hess:
        hg_fd = hess_g_fd(z, fd_h)
        htau_fd = lamv[:, None, None] * hg_fd \
            + (lamv * (1.0 - lamv) / tau)[:, None, None] * gr[:, :, None] * gr[:, None, :]
        try:
            inv_fd = np.linalg.inv(eye + c * htau_fd)
            G_fd = -(htau_fd @ inv_fd)
            trG2_fd = np.sum(G_fd * G_fd, axis=(1, 2))
            if np.all(np.isfinite(trG2_fd)):
                kat_fd = float(np.sum(w * trG2_fd))
                out["KAT_fd"] = kat_fd
                out["lamAT0_fd"] = term1 - float(alpha) * float(delta) ** 4 * kat_fd
        except np.linalg.LinAlgError:
            pass
    return out


# ---------------------------------------------------------------------------
# envelope branch sensitivity
# ---------------------------------------------------------------------------
def envelope_alt(zbar, dF, c, tau, best_env, *, seed=0, gap=1e-6,
                 n_extra=6, radii=(0.5, 1.0, 2.0, 4.0), max_newton=25):
    """Look for (i) a *better* certified envelope minimum than ``best_env`` and
    (ii) alternative certified minima at nodes with several local minima.

    Returns K_AT0 evaluated with the alternative branch and with the better
    branch, if any, plus counts.  Never replaces silently: the caller compares.
    """
    n = zbar.shape[0]
    grad0 = grad_g(zbar)
    rng = np.random.default_rng(int(seed))
    starts = [np.zeros((n, 3)), -c * grad0, c * grad0]
    for k in range(int(n_extra)):
        d = rng.normal(size=(n, 3))
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        starts.append(c * radii[k % len(radii)] * d)

    best_u = best_env["u"].copy()
    best_psi = best_env["psi"].copy()
    best_ok = best_env["status"] == 0
    alt_u = best_u.copy()
    alt_found = np.zeros(n, dtype=bool)
    better_u = best_u.copy()
    better_found = np.zeros(n, dtype=bool)
    best_psi_f = np.where(np.isfinite(best_psi), best_psi, INF)
    for u0 in starts:
        uk = _newton_fast(zbar, u0, dF, c, tau, max_iter=max_newton)
        psi, rn, eig, ok, g, lamv, gr = _certify_fast(zbar, dF, c, tau, uk)
        psi = np.where(ok, psi, INF)
        # better than the production envelope minimum
        isb = ok & (psi < best_psi_f - 1e-9 * np.maximum(1.0, np.abs(best_psi_f)))
        better_found |= isb
        better_u = np.where(isb[:, None], uk, better_u)
        # alternative but not better: distinct minimiser within 'gap' of best
        dist = np.linalg.norm(uk - best_u, axis=1)
        isalt = ok & (~isb) & (dist > 1e-3) & \
            (psi - best_psi_f < gap) & (psi >= best_psi_f - 1e-9 * np.maximum(1.0, np.abs(best_psi_f)))
        alt_found |= isalt
        alt_u = np.where(isalt[:, None], uk, alt_u)

    out = dict(n_alt=int(np.sum(alt_found)), n_better=int(np.sum(better_found)),
               alt_mass=float(np.mean(alt_found)), KAT_alt=NAN, lamAT0_alt=NAN,
               KAT_better=NAN, lamAT0_better=NAN, best_ok=bool(np.all(best_ok)))
    eye = np.eye(3)[None]

    def _kat(uu):
        z = zbar + uu
        g = g_of(z, dF)
        lamv = sigmoid_stable(g, tau)
        gr = grad_g(z)
        hg = hess_g(z)
        htau = lamv[:, None, None] * hg \
            + (lamv * (1.0 - lamv) / tau)[:, None, None] * gr[:, :, None] * gr[:, None, :]
        try:
            inv = np.linalg.inv(eye + c * htau)
        except np.linalg.LinAlgError:
            return NAN
        G = -(htau @ inv)
        trG2 = np.sum(G * G, axis=(1, 2))
        if not np.all(np.isfinite(trG2)):
            return NAN
        return float(np.sum(1.0 / n * trG2))

    if np.any(alt_found):
        out["KAT_alt"] = _kat(alt_u)
    if np.any(better_found):
        out["KAT_better"] = _kat(better_u)
    return out


# ---------------------------------------------------------------------------
# envelope failure diagnosis
# ---------------------------------------------------------------------------
def envelope_diag(zbar, dF, c, tau, w, *, seed=0, timeout=120.0):
    """Try every envelope implementation/start level at a fixed state and report
    which nodes fail and which variant rescues them.
    """
    out = {}
    variants = [
        ("fast_n20", "fast", dict(n_random=20, seed=seed)),
        ("fast_n40", "fast", dict(n_random=40, seed=seed)),
        ("fast_n40_s1", "fast", dict(n_random=40, seed=seed + 1)),
        ("fast_n40_s2", "fast", dict(n_random=40, seed=seed + 2)),
        ("heavy_n10", "heavy", dict(n_random=10, seed=seed)),
        ("heavy_n40", "heavy", dict(n_random=40, seed=seed)),
    ]
    for name, impl, kw in variants:
        t0 = time.time()
        timed = False
        try:
            if timeout and timeout > 0:
                signal.signal(signal.SIGALRM, _alarm)
                signal.alarm(max(1, int(timeout)))
            tkw = dict(kw)
            if impl == "fast":
                env = envelope_fast(zbar, dF, c, tau, **tkw)
            else:
                env = envelope_tau(zbar, dF, c, tau, **tkw)
        except SolveTimeout:
            timed = True
            env = None
        except Exception as exc:                    # noqa: BLE001
            timed = True
            env = dict(status=None, _exc=str(exc))
        finally:
            if timeout and timeout > 0:
                try:
                    signal.alarm(0)
                except (ValueError, OSError):
                    pass
        if env is None or env.get("status") is None:
            out[name] = dict(status="timeout", n_fail=-1, fail_mass=NAN,
                             wall_s=time.time() - t0,
                             exc=env.get("_exc") if isinstance(env, dict) else "")
            continue
        st = np.asarray(env["status"])
        idx = np.flatnonzero(st != 0)
        d = dict(status=("ok" if idx.size == 0 else "integration_failed"),
                 n_fail=int(idx.size),
                 fail_mass=float(np.sum(w[idx])) if idx.size else 0.0,
                 n_fallback=int(env.get("n_fallback", 0)),
                 wall_s=round(time.time() - t0, 3))
        if idx.size:
            d.update(fail_wmax=float(np.max(w[idx])),
                     fail_idx_head=idx[:20].tolist())
            kkt = np.asarray(env["kkt_res"])[idx]
            d["fail_kkt_med"] = float(np.nanmedian(kkt)) if np.any(np.isfinite(kkt)) else NAN
        out[name] = d
    return out


# ---------------------------------------------------------------------------
# continuation
# ---------------------------------------------------------------------------
def continuation_path(alpha1, dF1, delta1, x_seed, alpha0, dF0, delta0, v, w,
                      *, n_steps=4, tol=1e-7, max_iter=200, env_seed=0,
                      env_impl="fast", env_kw=None, m=1.0, lam=0.8, tau=0.25,
                      timeout=180.0, label=""):
    """Warm-started stepping from the resolved neighbour (subscript 0) to the
    hard point (subscript 1).  Returns (path_rows, final_row, final_env)."""
    prev = tuple(float(x) for x in x_seed)
    rows, final, final_env = [], None, None
    ts = np.linspace(0.0, 1.0, int(n_steps) + 1)[1:]
    for t in ts:
        a = alpha0 + (alpha1 - alpha0) * t
        dF = dF0 + (dF1 - dF0) * t
        D = delta0 + (delta1 - delta0) * t
        row, env = solve_saddle(a, dF, D, v, w, m=m, lam=lam, tau=tau,
                                starts=(), warm_start=prev, anderson=8, tol=tol,
                                max_iter=max_iter, env_seed=env_seed,
                                env_impl=env_impl, env_kw=env_kw,
                                selection="first", timeout=timeout,
                                label=label)
        row.update(t=float(t), alpha=float(a), dF=float(dF), Delta=float(D))
        rows.append(row)
        if row["status"] != "ok":
            break
        prev = (row["M"], row["q"], row["chi"])
        final, final_env = row, env
    return rows, final, final_env


# ---------------------------------------------------------------------------
# Newton/root polish of the fixed point (the damped map can be very stiff:
# measured dF/dx eigenvalue ~ -2.2e2 at the failing large-Delta states, so the
# plain damped iteration stalls at residual 1e-4..1e-3 even though a fixed
# point exists).  A 3-D scipy root (hybr / broyden1) handles that stiffness.
# ---------------------------------------------------------------------------
def root_polish(alpha, dF, delta, v, w, x0, *, m=1.0, lam=0.8, tau=0.25,
                env_impl="fast", env_seed=0, env_kw=None, method="hybr",
                maxfev=100, tol=1e-7, timeout=240.0, label=""):
    """Solve F(x)=x with scipy.optimize.root on the frozen-node map.

    Returns ``(row, env_final, info)``; ``row`` has the same keys as a
    ``solve_saddle`` row so it can be recorded by the same table code.
    """
    t0 = time.time()
    s = ZeroTSolver(m=m, delta=delta, alpha=alpha, dF=dF, lam=lam, tau=tau,
                    v=v, w=w, env_impl=env_impl, env_seed=env_seed,
                    env_kw=dict(env_kw or {}))
    n_eval = [0]

    def f(x):
        n_eval[0] += 1
        F, _ = s.saddle_map(np.asarray(x, dtype=float))
        return F - np.asarray(x, dtype=float)

    timed = False
    sol = None
    try:
        if timeout and timeout > 0:
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(max(1, int(timeout)))
        if method == "hybr":
            sol = __import__("scipy.optimize", fromlist=["root"]).root(
                f, np.asarray(x0, dtype=float), method="hybr",
                options=dict(maxfev=int(maxfev)))
        else:
            sol = __import__("scipy.optimize", fromlist=["root"]).root(
                f, np.asarray(x0, dtype=float), method="broyden1",
                options=dict(maxiter=int(maxfev), fatol=1e-9, xatol=1e-9))
    except SolveTimeout:
        timed = True
    except Exception as exc:                            # noqa: BLE001
        timed = True
        sol = dict(x=np.full(3, NAN), success=False,
                   message=f"exception:{type(exc).__name__}:{exc}", nfev=0)
    finally:
        if timeout and timeout > 0:
            signal.alarm(0)

    if isinstance(sol, dict):
        x = np.asarray(sol.get("x", np.full(3, NAN)), dtype=float)
        _success = bool(sol.get("success", False))
        _message = str(sol.get("message", ""))
        _nfev = int(sol.get("nfev", 0) or 0)
    else:
        x = np.asarray(getattr(sol, "x", np.full(3, NAN)), dtype=float)
        _success = bool(getattr(sol, "success", False))
        _message = str(getattr(sol, "message", ""))
        _nfev = int(getattr(sol, "nfev", 0) or 0)
    res = NAN
    diag = {}
    if np.all(np.isfinite(x)):
        F2, diag = s.saddle_map(x)
        if np.all(np.isfinite(F2)):
            res = float(np.linalg.norm(F2 - x) / (1.0 + np.linalg.norm(x)))
    ok = bool(np.isfinite(res) and res < tol and x[2] > 0.0 and x[1] > 0.0)
    row = dict(label=label,
               status=("ok" if ok else ("timeout" if timed else "saddle_not_converged")),
               M=float(x[0]), q=float(x[1]), chi=float(x[2]),
               residual=float(res), n_iter=_nfev,
               n_eval=int(n_eval[0]), wall_s=float(time.time() - t0),
               start_id=-2, damping_used=NAN, warm=True,
               map_status=str(diag.get("status", "")),
               n_fail=int(diag.get("n_fail", 0)),
               fail_mass=float(diag.get("fail_mass", 0.0)),
               res_recheck=float(res), n_attempts=1, n_converged=int(ok),
               res_hist_tail=[])
    info = dict(method=method, success=_success,
                message=_message[:120],
                maxfev=int(maxfev), env_impl=env_impl, env_seed=int(env_seed),
                env_kw=dict(env_kw or {}))
    env = s.last_env if isinstance(s.last_env, dict) else None
    return row, env, info


def envelope_start_spread(alpha, dF, delta, M, q, chi, v, w, *,
                          m=1.0, lam=0.8, tau=0.25,
                          configs=(("n20s0", "fast", dict(n_random=20), 0),
                                   ("n20s1", "fast", dict(n_random=20), 1),
                                   ("n40s0", "fast", dict(n_random=40), 0),
                                   ("n40s1", "fast", dict(n_random=40), 1),
                                   ("n80s0", "fast", dict(n_random=80), 0))):
    """Map values F(x) under different envelope start configurations.

    A start-converged envelope gives pairwise differences at the 1e-12 level;
    an under-sampled one is an outlier (measured 5.6e-4 at a failing state).
    """
    x = np.array([M, q, chi], dtype=float)
    Fs, out = {}, {}
    for nm, impl, kw, seed in configs:
        s = ZeroTSolver(m=m, delta=delta, alpha=alpha, dF=dF, lam=lam, tau=tau,
                        v=v, w=w, env_impl=impl, env_seed=seed, env_kw=dict(kw))
        F, diag = s.saddle_map(x)
        Fs[nm] = F
        out[nm] = dict(F=F.tolist(), n_fail=int(diag.get("n_fail", 0)))
    names = list(Fs)
    diffs = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            diffs[f"{a}|{b}"] = float(np.linalg.norm(Fs[a] - Fs[b]))
    out["pairwise"] = diffs
    out["max_pairwise"] = max(diffs.values()) if diffs else NAN
    return out
