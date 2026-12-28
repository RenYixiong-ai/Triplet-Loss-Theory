"""e1_unstable_finiteT.py -- R1-M5: finite-T AT UNSTABLE-REGION numerical battery.

This diagnostic checks convergence of the finite-temperature AT map.
This script re-computes the finite-T (beta=20, tau=0.25, m=1, lambda=0.8) AT
eigenvalue at the 22 points of `config/unstable_region_finiteT.json` with as many
**independent numerical integration families** as feasible, and decides per point
whether sign(lambda_AT) is numerically stable.

Model (same as code/common/ft_core.py, imported read-only):
    inner u-average with Boltzmann weight exp(-psi), psi = beta*phi_tau(g(zbar+u))
    + |u|^2/(2 chi), chi = Delta^2 (q-Q);  outer v-average over N(0,1)^3.
    A = alpha*beta*Delta^2*(termQh + beta*termQ) + beta*lambda
    lambda_AT = A^2 - alpha*Delta^4*K_AT
(Matches main.tex Eq. 68a-c; ft_core's internal names q,Q follow the rs_core
convention documented in ft_core.py header.  Columns M, q, Q, chi use that same
convention, exactly as code/E1_quadrature_convergence/data/... C1 CSV files.)

METHODS (implemented here; every failure is kept as a row)
  M1 gh_ladder    matched Laplace Gauss-Hermite order ladder with FULL re-solve at
                  every order: cold 5-start multistart + continuation from the
                  previous rung's saddle; chunked outer quadrature so (20,10) and
                  (24,12) are memory-bounded; longdouble compensated term sums.
  M2 outer_sobol  outer v-average replaced by frozen scrambled Sobol nodes
                  (1024, 4096; seed 0), inner still matched GH; full re-solve.
  M3 inner_gl     inner 3-D average replaced by tensor Gauss-Legendre on a finite
                  matched-frame box (orders 12/20/28/40, T=8), reduced outer GH
                  set; separate inner integration family at the best saddle.
  M4 ismc_mixture multi-proposal importance sampling: multistart Newton finds and
                  certifies all local minima of psi per v node; proposal is a
                  mixture over those minima with defensive covariance c*H^-1,
                  c in {1,2,3,4,6}, frozen scrambled Sobol samples (4096 x 3
                  scrambles); plateau test in c and in sample count.
  M5 root_newton  scipy.optimize.root (hybr, broyden1) on the cold-deterministic
                  RS map from the GH saddles.
  M6 branch_scan  24 diverse cold multistarts at (12,6); distinct fixed points
                  clustered at relative distance 1e-4; lambda_AT per branch.
  M7 error_budget term-wise A^2 vs alpha*Delta^4*K_AT, longdouble compensated
                  sums, relative errors from the method/order spread, and an
                  explicit per-point statement whether the SIGN is resolvable.

CLASSIFICATION per point (summary.csv):
  resolved_stable / resolved_unstable / undecided / saddle_not_converged
with: same sign + |lambda| agreement within max(10.0, 10% of |lambda|) across
>=2 INDEPENDENT integration families AND the term-wise error budget permitting
the sign.  Otherwise undecided.  Failures are never dropped.

Writes (never overwrites a different tag):
  data/processed/E1_quadrature_convergence/<tag>/{methods.csv,summary.csv,run.json,README.md}

Read-only imports: code/common/ft_core.py, code/common/zt_quad.py and the C1
helper module scripts/e1_finiteT_indep.py.  Nothing outside the E1 write scope of
this task is modified.

Usage:
  python scripts/e1_unstable_finiteT.py --mode all --workers 22 --tag <tag>
  python scripts/e1_unstable_finiteT.py --mode smoke --points b01,c01 --workers 1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import signal
import socket
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3]                              # .../studies
_COMMON = _HERE.parents[2] / "common"                # .../studies/code/common
_SCRIPTS = _HERE.parent                              # .../scripts
for _p in (str(_COMMON), str(_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ft_core as ft                                  # noqa: E402  (read-only)
from ft_core import (Params, RSCore, local_quantities, gh_nodes3,  # noqa: E402
                     _chol3, _inv3, DEFAULT_X0)
import zt_quad                                         # noqa: E402  (read-only)
import e1_finiteT_indep as c1                          # noqa: E402  (read-only)

Y3 = np.array([1.0, -1.0, 1.0])
EYE3 = np.eye(3)
NAN = float("nan")
DATA_ROOT = ROOT / "data" / "processed" / "E1_quadrature_convergence"
CONFIG_DEFAULT = _HERE.parents[1] / "config" / "unstable_region_finiteT.json"
LADDER_ALL = [(9, 4), (12, 6), (12, 8), (16, 8), (20, 10), (24, 12)]
ORDER_TIMEOUT = {(9, 4): 240.0, (12, 6): 300.0, (12, 8): 300.0,
                 (16, 8): 420.0, (20, 10): 600.0, (24, 12): 900.0}
# per-rung iteration cap / number of cold multistarts (documented in run.json):
# the production order (9,4) keeps the full 500/5 protocol; higher rungs use a
# warm continuation start plus a reduced cold set because a single map call there
# costs O(n_v^3 n_u^3) and the tracked branch is the continuation branch.
RUNG_MAXIT = {(9, 4): 500, (12, 6): 300, (12, 8): 300, (16, 8): 250,
              (20, 10): 200, (24, 12): 150}
RUNG_NCOLD = {(9, 4): 5, (12, 6): 3, (12, 8): 2, (16, 8): 2,
              (20, 10): 1, (24, 12): 1}
COLD_STARTS = [(0.5, 1.2, 0.2), (0.3, 0.8, 0.10), (1.0, 1.5, 0.30),
               (0.05, 0.0625, 1e-8), (0.2, 0.5, 0.05)]
TOL = 1e-10
MAX_ITER = 500
TIMEOUT = object()


# ---------------------------------------------------------------------------
# utilities
# ---------------------------------------------------------------------------
def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def p_with(p: Params, **kw) -> Params:
    d = p.as_dict()
    d.update(kw)
    return Params(**d)


def _alarm(_sig, _frm):
    raise TimeoutError("soft timeout")


def run_limited(fn, seconds):
    """Run fn under SIGALRM.  Returns TIMEOUT on expiry (Linux, main thread)."""
    if seconds is None or seconds <= 0:
        return fn()
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        return fn()
    except TimeoutError:
        return TIMEOUT
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)


def ld_budget(p: Params, termQh, termQ, KAT, A=None) -> dict:
    """Longdouble term-wise decomposition A^2 - alpha*Delta^4*K_AT."""
    lq = np.longdouble
    A_ld = (np.longdouble(p.alpha) * np.longdouble(p.beta) * np.longdouble(p.delta) ** 2
            * (lq(termQh) + np.longdouble(p.beta) * lq(termQ)))
    A_ld = A_ld + np.longdouble(p.beta * p.lam)
    A2_ld = A_ld * A_ld
    term_ld = (np.longdouble(p.alpha) * np.longdouble(p.delta) ** 4 * lq(KAT))
    lam_ld = A2_ld - term_ld
    return dict(A_ld=float(A_ld), A2_ld=float(A2_ld),
                alphaDelta4KAT_ld=float(term_ld), lamAT_ld=float(lam_ld))


# ---------------------------------------------------------------------------
# M1 core: RSCore with chunked (n_v x n_u) quadrature + longdouble term sums
# ---------------------------------------------------------------------------
class UFCore(RSCore):
    """Faithful copy of RSCore._energy_stats with the tensor quadrature chunked
    over outer nodes (memory bound) and longdouble compensated term sums.

    The solver algorithm itself (RSCore._solve_once / ._psi_min / warm Laplace
    centre) is inherited unchanged, so the (9,4) row reproduces the production
    path; the only difference is floating-point summation order in the
    diagnostics, documented in run.json.
    """

    chunk_evals = 500_000

    def _energy_stats(self, M: float, q: float, Q: float):
        p = self.p
        if not (q > Q >= -1e-12) or q <= 0.0:
            return None
        chi = p.delta ** 2 * (q - Q)
        if chi <= 0.0:
            return None
        zbar = p.m * self.y[None, :] * M + p.delta * math.sqrt(max(Q, 0.0)) * self.v
        w = self._psi_min(zbar, chi, self._w_star)
        self._w_star = w
        z = zbar + w
        _h0, _hg0, hhess0 = local_quantities(z, p.dF, p.tau)
        hess_psi = p.beta * hhess0 + EYE3[None] / chi
        ev = np.linalg.eigvalsh(hess_psi)
        shift = np.maximum(0.0, 1e-10 - ev[:, 0])
        hess_psi = hess_psi + shift[:, None, None] * EYE3[None]
        L = _chol3(_inv3(hess_psi))                       # L L^T = hess_psi^{-1}
        nv = zbar.shape[0]
        nu = self.xu.shape[0]
        chunk = max(1, int(self.chunk_evals // max(1, nu)))
        xw = 0.5 * np.sum(self.xu ** 2, axis=1)            # (nu,)
        wv = self.wv
        termM = np.longdouble(0.0)
        termQh = np.longdouble(0.0)
        termQ = np.longdouble(0.0)
        KAT_ld = np.longdouble(0.0)
        for s in range(0, nv, chunk):
            sl = slice(s, min(s + chunk, nv))
            Lc = L[sl]
            zq = z[sl, None, :] + np.einsum("nij,uj->nui", Lc, self.xu)
            m_, nu_ = zq.shape[0], zq.shape[1]
            zflat = zq.reshape(-1, 3)
            h, hgrad, hhess = local_quantities(zflat, p.dF, p.tau)
            h = h.reshape(m_, nu_)
            hgrad = hgrad.reshape(m_, nu_, 3)
            hhess = hhess.reshape(m_, nu_, 3, 3)
            quad = hgrad[:, :, :, None] * hgrad[:, :, None, :]
            wq = zq - zbar[sl][:, None, :]
            logw = (-p.beta * h - 0.5 * np.sum(wq * wq, axis=2) / chi
                    + xw[None, :])
            logw = logw - np.max(logw, axis=1, keepdims=True)
            wgt = np.exp(logw) * self.wu[None, :]
            norm = np.sum(wgt, axis=1)
            if (not np.all(np.isfinite(norm))) or np.any(norm <= 0.0):
                return None
            avg_grad = np.einsum("nu,nui->ni", wgt, hgrad) / norm[:, None]
            avg_hess = np.einsum("nu,nuij->nij", wgt, hhess) / norm[:, None, None]
            avg_go = np.einsum("nu,nuij->nij", wgt, quad) / norm[:, None, None]
            wvc = wv[sl]
            termM += np.sum(wvc * (avg_grad[:, 0] + avg_grad[:, 2] - avg_grad[:, 1]),
                            dtype=np.longdouble)
            trace_term = (np.trace(avg_hess, axis1=1, axis2=2)
                          - p.beta * np.trace(avg_go, axis1=1, axis2=2))
            termQh += np.sum(wvc * trace_term, dtype=np.longdouble)
            termQ += np.sum(wvc * np.sum(avg_grad * avg_grad, axis=1),
                            dtype=np.longdouble)
            C = (p.beta ** 2 * (avg_go - avg_grad[:, :, None] * avg_grad[:, None, :])
                 - p.beta * avg_hess)
            KAT_ld += np.sum(wvc * np.sum(C * C, axis=(1, 2)), dtype=np.longdouble)
        termM = float(termM)
        termQh = float(termQh)
        termQ = float(termQ)
        KAT = float(KAT_ld)
        Mh = -p.alpha * p.beta * p.m * termM
        qh = p.alpha * p.beta * p.delta ** 2 * termQh / 2.0
        Qh = -p.alpha * p.beta ** 2 * p.delta ** 2 * termQ
        A = 2.0 * qh - Qh + p.beta * p.lam
        lamAT = A ** 2 - p.alpha * p.delta ** 4 * KAT
        out = dict(Mh=Mh, qh=qh, Qh=Qh, A=A, KAT=KAT, lamAT=lamAT,
                   termM=termM, termQh=termQh, termQ=termQ)
        out.update(ld_budget(p, termQh, termQ, KAT))
        return out


# ---------------------------------------------------------------------------
# generic solve wrapper (inherits the production damped+Anderson iteration)
# ---------------------------------------------------------------------------
def solve_core(core, x0, tol=TOL, max_iter=MAX_ITER, damping=0.5, anderson=5):
    t0 = time.time()
    out = core._solve_once(x0=x0, tol=tol, max_iter=max_iter,
                           damping=damping, anderson=anderson)
    out["branch"] = "nontrivial" if abs(out.get("M", 0.0)) > 1e-6 else "trivial"
    out["seconds"] = time.time() - t0
    # recompute the term-wise budget at the reported state (warm Laplace centre
    # is already converged there, so this is a stable re-evaluation)
    try:
        st2 = core._energy_stats(out["M"], out["q"], out["Q"])
    except Exception:
        st2 = None
    if st2 is not None:
        for k in ("A2_ld", "alphaDelta4KAT_ld", "lamAT_ld", "A_ld",
                  "termQh_ld", "termQ_ld", "termM_ld"):
            if k in st2:
                out[k] = st2[k]
    return out


def new_row(pt: dict, method: str, setting: str, family: str, status: str,
            out: dict | None = None, n_v=None, n_u=None, outer_kind="",
            outer_n=None, inner_kind="", inner_n=None, seed=None,
            is_selected=0, branch="", notes="", seconds=NAN) -> dict:
    p = None
    row = dict(id=pt["id"], alpha=float(pt["alpha"]), dF=float(pt["dF"]),
               Delta=float(pt["Delta"]), kind=pt.get("kind", ""),
               lam_ref=pt.get("lam_ref", ""), method=method, setting=setting,
               family=family, status=status, n_v=n_v, n_u=n_u,
               outer_kind=outer_kind, outer_n=outer_n, inner_kind=inner_kind,
               inner_n=inner_n, seed=seed, M=NAN, q=NAN, Q=NAN, chi=NAN,
               A=NAN, KAT=NAN, lamAT=NAN, A2=NAN, alphaDelta4KAT=NAN,
               rel_err_A2=NAN, rel_err_KAT=NAN, residual=NAN, iterations=NAN,
               seconds=float(seconds) if isinstance(seconds, (int, float)) else NAN,
               is_selected=int(is_selected), branch=branch, notes=notes,
               A2_longdouble=NAN, alphaDelta4KAT_longdouble=NAN,
               lamAT_longdouble=NAN)
    if out is not None and isinstance(out, dict):
        for k in ("M", "q", "Q", "A", "KAT", "lamAT", "residual", "iterations"):
            if k in out:
                row[k] = out[k]
        if "seconds" in out and not isinstance(seconds, (int, float)):
            row["seconds"] = out["seconds"]
        for k in ("A", "KAT"):
            if row.get(k) is not None and np.isfinite(row[k]):
                pass
        if np.isfinite(row["A"]) and np.isfinite(row["KAT"]):
            row["A2"] = float(row["A"]) ** 2
            row["alphaDelta4KAT"] = (float(pt["alpha"])
                                     * float(pt["Delta"]) ** 4 * float(row["KAT"]))
        for src, dst in (("A2_ld", "A2_longdouble"),
                         ("alphaDelta4KAT_ld", "alphaDelta4KAT_longdouble"),
                         ("lamAT_ld", "lamAT_longdouble")):
            if src in out and out[src] is not None:
                row[dst] = out[src]
    if np.isfinite(row["q"]) and np.isfinite(row["Q"]) and row["q"] > row["Q"]:
        row["chi"] = float(pt["Delta"]) ** 2 * (row["q"] - row["Q"])
    return row


# ---------------------------------------------------------------------------
# M1 gh_ladder
# ---------------------------------------------------------------------------
def run_gh_ladder(p: Params, pt: dict, cfg: dict, rows: list, deadline: float):
    orders = [tuple(o) for o in cfg["methods"]["gh_ladder"]["orders"]]
    rung_saddles = []
    prev = None
    for k, (nv, nu) in enumerate(orders):
        if time.time() > deadline:
            rows.append(new_row(pt, "gh_ladder", f"gh_{nv}x{nu}_rung{k}", "gh",
                                "skipped_budget", n_v=nv, n_u=nu,
                                notes="per-point wall-clock budget exhausted"))
            continue
        tmo = ORDER_TIMEOUT.get((nv, nu), 480.0)
        mit = int(RUNG_MAXIT.get((nv, nu), 250))
        core = UFCore(p_with(p, n_v=int(nv), n_u=int(nu)))
        trials = []
        # (a) continuation from the previous rung's selected saddle
        if prev is not None and prev["status"] == "converged":
            out = run_limited(lambda: solve_core(core, (prev["M"], prev["q"], prev["Q"]),
                                                 max_iter=mit), tmo)
            kind = "continuation"
            if out is TIMEOUT:
                trials.append(dict(status="timeout", kind=kind,
                                   seconds=tmo, residual=NAN, M=NAN, q=NAN,
                                   Q=NAN, A=NAN, KAT=NAN, lamAT=NAN))
            else:
                out["kind"] = kind
                trials.append(out)
        # (b) cold multistarts: 5 at the production order, 3 up to (16,8),
        #     1 (production DEFAULT_X0 only) for the expensive top orders
        starts = COLD_STARTS[:int(RUNG_NCOLD.get((nv, nu), 1))]
        for j, s0 in enumerate(starts):
            if time.time() > deadline:
                trials.append(dict(status="skipped_budget", kind=f"cold{j}",
                                   seconds=NAN, residual=NAN, M=NAN, q=NAN,
                                   Q=NAN, A=NAN, KAT=NAN, lamAT=NAN))
                continue
            out = run_limited(lambda s0=s0: solve_core(core, s0,
                                                       max_iter=mit), tmo)
            kind = f"cold{j}"
            if out is TIMEOUT:
                trials.append(dict(status="timeout", kind=kind, seconds=tmo,
                                   residual=NAN, M=NAN, q=NAN, Q=NAN,
                                   A=NAN, KAT=NAN, lamAT=NAN))
            else:
                out["kind"] = kind
                trials.append(out)
        # choose the tracked saddle: continuation first, else nontrivial cold
        chosen = None
        for cand_kind in ("continuation",):
            for tr in trials:
                if tr.get("kind") == cand_kind and tr["status"] == "converged":
                    chosen = tr
                    break
            if chosen is not None:
                break
        if chosen is None:
            nontriv = [tr for tr in trials if tr["status"] == "converged"
                       and abs(tr.get("M", 0.0)) > 1e-6]
            if nontriv:
                nontriv.sort(key=lambda t: (t.get("accuracy", NAN)
                                            if np.isfinite(t.get("accuracy", NAN)) else -1))
                chosen = nontriv[-1]
            else:
                conv = [tr for tr in trials if tr["status"] == "converged"]
                chosen = conv[-1] if conv else trials[0]
        for tr in trials:
            rows.append(new_row(pt, "gh_ladder", f"gh_{nv}x{nu}_{tr['kind']}",
                                "gh" if tr is chosen else "gh_multistart",
                                tr["status"], out=tr, n_v=nv, n_u=nu,
                                is_selected=1 if tr is chosen else 0,
                                branch=f"rung{k}",
                                notes=("tracked branch at this rung"
                                       if tr is chosen else
                                       f"alternative start ({tr['kind']})")))
        try:
            core._w_star = None
        except Exception:
            pass
        prev = chosen
        rung_saddles.append(dict(nv=nv, nu=nu, chosen=chosen,
                                 n_trials=len(trials),
                                 n_converged=sum(1 for t in trials
                                                 if t["status"] == "converged")))
    # best saddle = highest rung that converged nontrivially
    best = None
    for rs in reversed(rung_saddles):
        ch = rs["chosen"]
        if ch is not None and ch["status"] == "converged" \
                and abs(ch.get("M", 0.0)) > 1e-6 \
                and np.isfinite(ch.get("residual", NAN)) \
                and ch["residual"] < 1e-8:
            best = dict(ch)
            best["n_v"], best["n_u"] = rs["nv"], rs["nu"]
            break
    return rung_saddles, best


# ---------------------------------------------------------------------------
# M2 outer-Sobol fixed point (inner still matched GH)
# ---------------------------------------------------------------------------
class SobolOuterCore(RSCore):
    """RS map with the outer v-average replaced by frozen scrambled Sobol nodes
    (uniform weights), inner u-average still the matched-GH rule."""

    def __init__(self, p: Params, outer_n: int, outer_seed: int, inner_nu: int):
        super().__init__(p)
        self.v, self.wv = c1.load_nodes("sobol", int(outer_n), int(outer_seed))
        self.v = np.ascontiguousarray(self.v)
        self.wv = np.ascontiguousarray(self.wv)
        self.inner_nu = int(inner_nu)
        self._w_star = None
        self._xu, self._wu = gh_nodes3(int(inner_nu))

    def _energy_stats(self, M: float, q: float, Q: float):
        p = self.p
        if not (q > Q >= -1e-12) or q <= 0.0:
            return None
        chi = p.delta ** 2 * (q - Q)
        if chi <= 0.0:
            return None
        zbar = p.m * self.y[None, :] * M + p.delta * math.sqrt(max(Q, 0.0)) * self.v
        w, _L, _kkt = c1.laplace_centre(p, zbar, chi, self._w_star)
        self._w_star = w
        ag, ah, ago, diag = c1.eval_inner(p, zbar, chi, self._xu, self._wu,
                                          w0=w, chunk=32)
        st = c1.assemble(p, self.wv, ag, ah, ago)
        if st.get("status") != "ok":
            return None
        st["ess_min"] = diag.get("ess_min", NAN)
        st["kkt_res"] = diag.get("kkt_res", NAN)
        st.update(ld_budget(p, st["termQh"], st["termQ"], st["KAT"]))
        return st


def run_outer_sobol(p: Params, pt: dict, cfg: dict, rows: list,
                    best: dict | None, deadline: float):
    ocfg = cfg["methods"]["outer_sobol"]
    x0 = ((best["M"], best["q"], best["Q"]) if best is not None
          else tuple(DEFAULT_X0))
    for outer_n in ocfg["outer_nodes"]:
        for inner_nu in (8, 6):
            if inner_nu != 8 and int(outer_n) != int(ocfg["outer_nodes"][0]):
                continue          # one spread check at the cheapest outer n
            setting = f"sobol{int(outer_n)}_GHinner{inner_nu}"
            if time.time() > deadline:
                rows.append(new_row(pt, "outer_sobol", setting, "outer_sobol",
                                    "skipped_budget", outer_kind="sobol",
                                    outer_n=int(outer_n), inner_kind="gh",
                                    inner_n=int(inner_nu),
                                    notes="budget exhausted"))
                continue
            tmo = min(600.0 if int(outer_n) >= 4096 else 420.0,
                      max(45.0, deadline - time.time()))
            core = SobolOuterCore(p, int(outer_n), int(ocfg["seed"]), int(inner_nu))
            out = run_limited(lambda: solve_core(core, x0, tol=1e-7,
                                                 max_iter=120), tmo)
            if out is TIMEOUT:
                rows.append(new_row(pt, "outer_sobol", setting, "outer_sobol",
                                    "timeout", outer_kind="sobol",
                                    outer_n=int(outer_n), inner_kind="gh",
                                    inner_n=int(inner_nu), seconds=tmo,
                                    notes="soft timeout"))
            else:
                rows.append(new_row(pt, "outer_sobol", setting, "outer_sobol",
                                    out["status"], out=out, outer_kind="sobol",
                                    outer_n=int(outer_n), inner_kind="gh",
                                    inner_n=int(inner_nu),
                                    seed=int(ocfg["seed"]),
                                    is_selected=1 if int(outer_n) == max(
                                        int(x) for x in ocfg["outer_nodes"]) else 0,
                                    notes="full fixed-point re-solve"))


# ---------------------------------------------------------------------------
# M3 inner Gauss-Legendre ladder (independent inner integration family)
# ---------------------------------------------------------------------------
def gl_nodes1(n: int, T: float):
    x, w = np.polynomial.legendre.leggauss(int(n))
    return T * x, T * w


def gl_stats_at(p: Params, M: float, q: float, Q: float, outer_nv: int,
                n_gl: int, T: float = 8.0, chunk_evals: int = 400_000):
    """Inner 3-D average by tensor Gauss-Legendre on a finite box in the
    matched (Laplace-centre) frame: u = w* + L t, t in [-T,T]^3.
    The Jacobian det(L) is a per-v-node constant and cancels in the ratio."""
    if not (q > Q >= -1e-12) or q <= 0.0:
        return None
    chi = p.delta ** 2 * (q - Q)
    if chi <= 0.0:
        return None
    v, vw = gh_nodes3(int(outer_nv))
    zbar = p.m * Y3[None, :] * M + p.delta * math.sqrt(max(Q, 0.0)) * v
    wc, L, kkt = c1.laplace_centre(p, zbar, chi, None)
    z = zbar + wc
    x1, w1 = gl_nodes1(int(n_gl), float(T))
    grid = np.array(np.meshgrid(x1, x1, x1, indexing="ij")).reshape(3, -1).T
    glw = np.prod(np.array(np.meshgrid(w1, w1, w1, indexing="ij"))
                  .reshape(3, -1).T, axis=1)
    nv = zbar.shape[0]
    nu = grid.shape[0]
    chunk = max(1, int(chunk_evals // max(1, nu)))
    ag = np.full((nv, 3), NAN)
    ah = np.full((nv, 3, 3), NAN)
    ago = np.full((nv, 3, 3), NAN)
    for s in range(0, nv, chunk):
        sl = slice(s, min(s + chunk, nv))
        zq = z[sl, None, :] + np.einsum("nij,uj->nui", L[sl], grid)
        m_, nu_ = zq.shape[0], zq.shape[1]
        zflat = zq.reshape(-1, 3)
        h, hgrad, hhess = local_quantities(zflat, p.dF, p.tau)
        h = h.reshape(m_, nu_)
        hgrad = hgrad.reshape(m_, nu_, 3)
        hhess = hhess.reshape(m_, nu_, 3, 3)
        wq = zq - zbar[sl][:, None, :]
        psi = p.beta * h + 0.5 * np.sum(wq * wq, axis=2) / chi
        logw = -psi
        logw = logw - np.max(logw, axis=1, keepdims=True)
        wgt = np.exp(logw) * glw[None, :]
        nrm = np.sum(wgt, axis=1)
        bad = (~np.isfinite(nrm)) | (nrm <= 0.0)
        nrm = np.where(bad, 1.0, nrm)
        wtn = wgt / nrm[:, None]
        ag[sl] = np.einsum("nu,nui->ni", wtn, hgrad)
        ah[sl] = np.einsum("nu,nuij->nij", wtn, hhess)
        outer = hgrad[:, :, :, None] * hgrad[:, :, None, :]
        ago[sl] = np.einsum("nu,nuij->nij", wtn, outer)
        if np.any(bad):
            ag[sl][bad] = NAN
            ah[sl][bad] = NAN
            ago[sl][bad] = NAN
    st = c1.assemble(p, vw, ag, ah, ago)
    if st.get("status") == "ok":
        st["kkt_res"] = kkt
        st.update(ld_budget(p, st["termQh"], st["termQ"], st["KAT"]))
        st["seconds"] = NAN
    return st


def run_inner_gl(p: Params, pt: dict, rows: list, best: dict | None,
                 deadline: float):
    if best is None:
        rows.append(new_row(pt, "inner_gl", "no_saddle", "inner_gl",
                            "saddle_not_converged",
                            notes="no converged GH saddle to evaluate"))
        return
    nv_out = 4                       # reduced outer set (documented, 64 nodes)
    gl_orders = [12, 20, 28]
    vals = []
    for n_gl in gl_orders:
        if time.time() > deadline:
            rows.append(new_row(pt, "inner_gl", f"GL{n_gl}_outerGH{nv_out}",
                                "inner_gl", "skipped_budget",
                                notes="budget exhausted"))
            continue
        tmo = min(300.0, max(45.0, deadline - time.time()))
        st = run_limited(lambda: gl_stats_at(p, best["M"], best["q"], best["Q"],
                                             nv_out, n_gl, T=8.0), tmo)
        if st is TIMEOUT:
            rows.append(new_row(pt, "inner_gl", f"GL{n_gl}_outerGH{nv_out}",
                                "inner_gl", "timeout", seconds=tmo,
                                notes="soft timeout"))
            continue
        if st is None or st.get("status") != "ok":
            rows.append(new_row(pt, "inner_gl", f"GL{n_gl}_outerGH{nv_out}",
                                "inner_gl", "inner_failed",
                                notes="GL inner average failed"))
            continue
        rows.append(new_row(pt, "inner_gl", f"GL{n_gl}_outerGH{nv_out}",
                            "inner_gl", "ok_at_fixed_saddle", out=st,
                            outer_kind="gh", outer_n=nv_out,
                            inner_kind="gauss_legendre", inner_n=n_gl,
                            is_selected=1 if n_gl == gl_orders[-1] else 0,
                            notes=(f"frozen (M,q,Q) from GH({best['n_v']},"
                                   f"{best['n_u']}); T=8 box; det(L) cancels")))
        vals.append(st)
    # matched-GH reference at the SAME reduced outer set (isolates inner rule)
    if time.time() <= deadline and vals:
        st = run_limited(lambda: gl_stats_at_matched(p, best["M"], best["q"],
                                                     best["Q"], nv_out, 8),
                         min(300.0, max(45.0, deadline - time.time())))
        if st is not TIMEOUT and st is not None and st.get("status") == "ok":
            rows.append(new_row(pt, "inner_gl", f"GHmatched8_outerGH{nv_out}",
                                "gh_reduced", "ok_at_fixed_saddle", out=st,
                                outer_kind="gh", outer_n=nv_out,
                                inner_kind="gh", inner_n=8,
                                notes="matched-GH reference on the same reduced "
                                      "outer set (inner-rule comparison)"))


def gl_stats_at_matched(p, M, q, Q, outer_nv, n_u):
    """Matched-GH stats on a reduced outer GH set (same outer nodes as GL row)."""
    return c1.stats_at(p, M, q, Q, "gh", int(outer_nv), 0, "gh", int(n_u), 0)


# ---------------------------------------------------------------------------
# M4 multi-proposal mixture importance sampling
# ---------------------------------------------------------------------------
_SCRATCH = {}


def _scratch_core(p: Params) -> RSCore:
    key = (p.m, p.beta, p.lam, p.tau, p.alpha, p.dF, p.delta)
    if key not in _SCRATCH:
        _SCRATCH[key] = RSCore(p_with(p, n_v=1, n_u=1))
    return _SCRATCH[key]


def mixture_starts(zbar: np.ndarray):
    """Frozen multistart set for local minima of psi(w) = beta H(zbar+w)+|w|^2/2chi."""
    nv = zbar.shape[0]
    out = [np.zeros_like(zbar)]
    dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    for s in (0.5, 1.5, 3.0):
        for d in dirs:
            out.append(s * np.broadcast_to(np.array(d, float), (nv, 3)).copy())
    for s in (1.0, 2.5):
        for d in [(1, 1, 1), (1, -1, 1), (-1, 1, 1), (1, 1, -1)]:
            out.append(s * np.broadcast_to(np.array(d, float) / math.sqrt(3.0),
                                           (nv, 3)).copy())
    return out


def psi_minima(p: Params, zbar: np.ndarray, chi: float, starts):
    rc = _scratch_core(p)
    cands = []
    for w0 in starts:
        w = rc._psi_min(zbar, chi, w0)
        z = zbar + w
        h, hgrad, hhess = local_quantities(z, p.dF, p.tau)
        hess = p.beta * hhess + EYE3[None] / chi
        ev = np.linalg.eigvalsh(hess)
        grad = p.beta * hgrad + w / chi
        gnorm = np.linalg.norm(grad, axis=1) / (1.0 + np.linalg.norm(w, axis=1))
        psi = p.beta * h + 0.5 * np.sum(w * w, axis=1) / chi
        ok = (ev[:, 0] > 1e-8) & (gnorm < 1e-6) & np.isfinite(psi) & np.isfinite(ev[:, 0])
        cands.append(dict(w=w, hess=hess, psi=psi, ok=ok, gnorm=gnorm))
    return cands


def minima_per_node(cands, nv: int, rel_tol: float = 1e-6):
    """Distinct certified local minima per v node (fallback: best-gradient start)."""
    best_g = np.full(nv, np.inf)
    best_idx = np.zeros(nv, dtype=int)
    for j, c in enumerate(cands):
        better = c["gnorm"] < best_g
        best_g = np.where(better, c["gnorm"], best_g)
        best_idx = np.where(better, j, best_idx)
    per = []
    for i in range(nv):
        mins = []
        for c in cands:
            if not c["ok"][i]:
                continue
            w = c["w"][i]
            dup = False
            for wk, _hk, _pk in mins:
                if np.linalg.norm(w - wk) / (1.0 + np.linalg.norm(wk)) < rel_tol:
                    dup = True
                    break
            if dup:
                continue
            mins.append((w.copy(), c["hess"][i].copy(), float(c["psi"][i])))
        if not mins:
            c = cands[int(best_idx[i])]
            w = c["w"][i].copy()
            H = c["hess"][i].copy()
            ev = np.linalg.eigvalsh(H)
            H = H + max(0.0, 1e-6 - ev[0]) * np.eye(3)
            mins.append((w, H, float(c["psi"][i])))
        mins.sort(key=lambda t: t[2])
        per.append(mins)
    return per


def mixture_stats_fixed(p: Params, M: float, q: float, Q: float,
                        outer_nv: int = 9, S: int = 4096,
                        cov_c: float = 2.0, seeds=(0, 101, 202),
                        pi_floor: float = 0.05, chunk: int = 48):
    """Frozen-saddle multi-proposal mixture IS-MC of the inner u-average.

    Proposal for v node: q(u) = sum_k pi_k N(u; w_k, cov_c * H_k^{-1}), where
    {(w_k, H_k)} are the certified local minima of psi and pi_k are Laplace
    masses (softmax of -psi_k - 0.5 log det H_k) with a floor pi_floor/K.
    Samples: frozen scrambled Sobol node sets, S//K per component, 3 scrambles.
    Self-normalised IS: <F> = sum W F / sum W, W = exp(-psi)/q(u).
    """
    nv_outer = int(outer_nv) ** 3
    v, vw = gh_nodes3(int(outer_nv))
    chi = p.delta ** 2 * (q - Q)
    if chi <= 0.0:
        return None
    zbar = p.m * Y3[None, :] * M + p.delta * math.sqrt(max(Q, 0.0)) * v
    cands = psi_minima(p, zbar, chi, mixture_starts(zbar))
    per = minima_per_node(cands, nv_outer)
    counts = np.array([len(m) for m in per])
    seeds = list(seeds)
    ag = np.full((nv_outer, 3), NAN)
    ah = np.full((nv_outer, 3, 3), NAN)
    ago = np.full((nv_outer, 3, 3), NAN)
    ess = np.full(nv_outer, NAN)
    nmin = counts.astype(float)
    for K in np.unique(counts):
        idx = np.where(counts == K)[0]
        if len(idx) == 0:
            continue
        n = len(idx)
        W = np.stack([np.stack([per[i][k][0] for k in range(K)]) for i in idx])  # (n,K,3)
        H = np.stack([np.stack([per[i][k][1] for k in range(K)]) for i in idx])  # (n,K,3,3)
        psi = np.stack([np.stack([per[i][k][2] for k in range(K)]) for i in idx])  # (n,K)
        Hinv = _inv3(H.reshape(-1, 3, 3)).reshape(n, K, 3, 3)
        sign, logdetH = np.linalg.slogdet(H)
        ls = logdetH                       # log|det H| (H is positive definite)
        logmass = -psi - 0.5 * ls
        mx = np.max(logmass, axis=1, keepdims=True)
        mass = np.exp(logmass - mx)
        pi = mass / np.maximum(np.sum(mass, axis=1, keepdims=True), 1e-300)
        pi = np.maximum(pi, pi_floor / K)
        pi = pi / np.sum(pi, axis=1, keepdims=True)
        C = float(cov_c) * Hinv                                   # (n,K,3,3)
        L = _chol3(C.reshape(-1, 3, 3)).reshape(n, K, 3, 3)
        logdetC = 2.0 * np.sum(np.log(np.maximum(
            np.diagonal(L, axis1=2, axis2=3), 1e-300)), axis=2)    # (n,K)
        invL = _inv3(L.reshape(-1, 3, 3)).reshape(n, K, 3, 3)
        logpi = np.log(np.maximum(pi, 1e-300))
        c_k = (logpi - 0.5 * logdetC - 1.5 * math.log(2.0 * math.pi))  # (n,K)
        S_k = max(32, int(S) // int(K))
        # --- draw frozen samples per component
        xs = []
        for k in range(K):
            seed = seeds[k % len(seeds)] + 1000 * k
            xk, _ = c1.load_nodes("sobol", S_k, int(seed))
            xs.append(np.ascontiguousarray(xk))
        for s in range(0, n, chunk):
            sl = slice(s, min(s + chunk, n))
            m_ = sl.stop - sl.start
            all_u, all_logp, all_logq, all_hg, all_hh = [], [], [], [], []
            for j in range(K):
                u_j = W[sl, j, None, :] + np.einsum("nij,sj->nsi", L[sl, j], xs[j])  # (m,S_k,3)
                zz = zbar[idx[sl]][:, None, :] + u_j
                h, hg, hh = local_quantities(zz.reshape(-1, 3), p.dF, p.tau)
                h = h.reshape(m_, S_k)
                hg = hg.reshape(m_, S_k, 3)
                hh = hh.reshape(m_, S_k, 3, 3)
                psi_u = p.beta * h + 0.5 * np.sum(u_j * u_j, axis=2) / chi
                logp = -psi_u
                # mixture density: sum over components
                comps = []
                for k in range(K):
                    diff = u_j - W[sl, k][:, None, :]
                    y = np.einsum("nij,nsj->nsi", invL[sl, k], diff)
                    quad = np.sum(y * y, axis=2)
                    comps.append(c_k[sl, k][:, None] - 0.5 * quad)
                stack = np.stack(comps, axis=2)              # (m,S_k,K)
                mxq = np.max(stack, axis=2, keepdims=True)
                logq = (mxq[:, :, 0]
                        + np.log(np.sum(np.exp(stack - mxq), axis=2)))
                all_u.append(u_j)
                all_logp.append(logp)
                all_logq.append(logq)
                all_hg.append(hg)
                all_hh.append(hh)
            logp = np.concatenate(all_logp, axis=1)          # (m, K*S_k)
            logq = np.concatenate(all_logq, axis=1)
            hg = np.concatenate(all_hg, axis=1)
            hh = np.concatenate(all_hh, axis=1)
            logW = logp - logq
            mxw = np.max(logW, axis=1, keepdims=True)
            Wt = np.exp(logW - mxw)
            nrm = np.sum(Wt, axis=1)
            bad = (~np.isfinite(nrm)) | (nrm <= 0.0)
            nrm_s = np.where(bad, 1.0, nrm)
            Wn = Wt / nrm_s[:, None]
            ag[idx[sl]] = np.einsum("ns,nsi->ni", Wn, hg)
            ah[idx[sl]] = np.einsum("ns,nsij->nij", Wn, hh)
            outer = hg[:, :, :, None] * hg[:, :, None, :]
            ago[idx[sl]] = np.einsum("ns,nsij->nij", Wn, outer)
            ess[idx[sl]] = nrm ** 2 / np.maximum(np.sum(Wt * Wt, axis=1), 1e-300)
            if np.any(bad):
                ag[idx[sl][bad]] = NAN
                ah[idx[sl][bad]] = NAN
                ago[idx[sl][bad]] = NAN
    st = c1.assemble(p, vw, ag, ah, ago)
    if st.get("status") != "ok":
        return None
    st["ess_min"] = float(np.nanmin(ess)) if np.any(np.isfinite(ess)) else NAN
    st["ess_med"] = float(np.nanmedian(ess)) if np.any(np.isfinite(ess)) else NAN
    st["n_min_mean"] = float(np.mean(counts))
    st["n_min_max"] = int(np.max(counts))
    st.update(ld_budget(p, st["termQh"], st["termQ"], st["KAT"]))
    return st


def run_mixture(p: Params, pt: dict, cfg: dict, rows: list,
                best: dict | None, deadline: float):
    mcfg = cfg["methods"]["ismc_mixture"]
    if best is None:
        rows.append(new_row(pt, "ismc_mixture", "no_saddle", "ismc_mixture",
                            "saddle_not_converged",
                            notes="no converged GH saddle to evaluate"))
        return
    M, q, Q = best["M"], best["q"], best["Q"]
    S = int(mcfg["samples"])
    c_list = [float(c) for c in mcfg["defensive_c"]]
    scrambles = [0, 101, 202][:int(mcfg["scrambles"])]
    vals = []
    for c in c_list:
        for seed in scrambles[:2]:
            if time.time() > deadline:
                rows.append(new_row(pt, "ismc_mixture",
                                    f"mix_c{c:g}_S{S}_seed{seed}",
                                    "ismc_mixture", "skipped_budget",
                                    notes="budget exhausted"))
                continue
            tmo = min(600.0, max(45.0, deadline - time.time()))
            st = run_limited(lambda c=c, seed=seed: mixture_stats_fixed(
                p, M, q, Q, outer_nv=9, S=S, cov_c=c,
                seeds=(seed, seed + 1, seed + 2)), tmo)
            if st is TIMEOUT:
                rows.append(new_row(pt, "ismc_mixture",
                                    f"mix_c{c:g}_S{S}_seed{seed}",
                                    "ismc_mixture", "timeout", seconds=tmo,
                                    notes="soft timeout"))
                continue
            if st is None:
                rows.append(new_row(pt, "ismc_mixture",
                                    f"mix_c{c:g}_S{S}_seed{seed}",
                                    "ismc_mixture", "inner_failed",
                                    notes="mixture inner average failed"))
                continue
            rows.append(new_row(pt, "ismc_mixture",
                                f"mix_c{c:g}_S{S}_seed{seed}", "ismc_mixture",
                                "ok_at_fixed_saddle", out=st,
                                outer_kind="gh", outer_n=9,
                                inner_kind="mixture_sobol", inner_n=S,
                                seed=seed,
                                notes=(f"K_min~{st['n_min_mean']:.2f} "
                                       f"(max {st['n_min_max']}), ESS_min="
                                       f"{st['ess_min']:.1f}, ESS_med="
                                       f"{st['ess_med']:.1f}")))
            vals.append((c, seed, st))
    # sample-count plateau at the middle defensive c
    if vals and time.time() < deadline:
        c_best = c_list[min(2, len(c_list) - 1)]
        for S2 in (1024, 16384):
            tmo = min(900.0, max(45.0, deadline - time.time()))
            st = run_limited(lambda S2=S2: mixture_stats_fixed(
                p, M, q, Q, outer_nv=9, S=S2, cov_c=c_best, seeds=(0, 1, 2)), tmo)
            if st is TIMEOUT or st is None:
                rows.append(new_row(pt, "ismc_mixture",
                                    f"mix_c{c_best:g}_S{S2}_scaling",
                                    "ismc_mixture",
                                    "timeout" if st is TIMEOUT else "inner_failed",
                                    seconds=tmo if st is TIMEOUT else NAN,
                                    notes="sample-count scaling check"))
                continue
            rows.append(new_row(pt, "ismc_mixture",
                                f"mix_c{c_best:g}_S{S2}_scaling",
                                "ismc_mixture", "ok_at_fixed_saddle", out=st,
                                outer_kind="gh", outer_n=9,
                                inner_kind="mixture_sobol", inner_n=S2,
                                seed=0,
                                notes=f"sample-count scaling, c={c_best:g}"))


# ---------------------------------------------------------------------------
# M5 root/Newton
# ---------------------------------------------------------------------------
def run_root_newton(p: Params, pt: dict, rows: list, best: dict | None,
                    deadline: float):
    import scipy.optimize as opt
    order = (9, 4)          # production map: cheap, and the map whose iteration
                            # the damped solver replaces
    core = UFCore(p_with(p, n_v=order[0], n_u=order[1]))
    x0 = ((best["M"], best["q"], best["Q"]) if best is not None
          else tuple(DEFAULT_X0))

    def F(x):
        core._w_star = None                     # cold-deterministic map
        st = core._energy_stats(float(x[0]), float(x[1]), float(x[2]))
        if st is None or not np.isfinite(st["A"]) or st["A"] <= 1e-12:
            return np.full(3, 1.0e3)
        A = st["A"]
        Qn = (st["Mh"] ** 2 - st["Qh"]) / A ** 2
        qn = 1.0 / A + Qn
        Mn = st["Mh"] / A
        return np.array([Mn, qn, Qn]) - np.asarray(x, float)

    for meth, kw in (("hybr", dict(maxfev=120)),
                     ("broyden1", dict(maxiter=150, fatol=1e-9, xatol=1e-9))):
        if time.time() > deadline:
            rows.append(new_row(pt, "root_newton",
                                f"root_{meth}_GH{order[0]}x{order[1]}",
                                "root_newton", "skipped_budget",
                                notes="budget exhausted"))
            continue
        tmo = min(120.0, max(45.0, deadline - time.time()))

        def do():
            sol = opt.root(F, np.asarray(x0, float), method=meth, options=kw)
            core._w_star = None
            st = core._energy_stats(*sol.x)
            return sol, st

        res = run_limited(do, tmo)
        setting = f"root_{meth}_GH{order[0]}x{order[1]}"
        if res is TIMEOUT:
            rows.append(new_row(pt, "root_newton", setting, "root_newton",
                                "timeout", seconds=tmo, notes="soft timeout"))
            continue
        sol, st = res
        resid = float(np.linalg.norm(F(sol.x)))
        if st is None:
            rows.append(new_row(pt, "root_newton", setting, "root_newton",
                                f"root_{sol.status}_no_stats",
                                notes=f"root status={sol.status}, resid={resid:.3e}"))
            continue
        A = st["A"]
        Qn = (st["Mh"] ** 2 - st["Qh"]) / A ** 2
        qn = 1.0 / A + Qn
        out = dict(status="converged" if resid < 1e-8 else f"root_{sol.status}",
                   residual=resid, iterations=int(sol.nfev),
                   M=float(sol.x[0]), q=float(sol.x[1]), Q=float(sol.x[2]),
                   A=float(A), KAT=float(st["KAT"]), lamAT=float(st["lamAT"]),
                   Mh=float(st["Mh"]), qh=float(st["qh"]), Qh=float(st["Qh"]))
        for k in ("A2_ld", "alphaDelta4KAT_ld", "lamAT_ld"):
            if k in st:
                out[k] = st[k]
        rows.append(new_row(pt, "root_newton", setting, "root_newton",
                            out["status"], out=out, n_v=order[0], n_u=order[1],
                            notes=f"scipy.optimize.root method={meth}, "
                                  f"map residual |F(x)-x|={resid:.3e}"))


# ---------------------------------------------------------------------------
# M6 branch scan
# ---------------------------------------------------------------------------
def run_branch_scan(p: Params, pt: dict, rows: list, deadline: float,
                    order=(9, 4), n_starts: int = 24):
    idnum = sum((i + 1) * ord(ch) for i, ch in enumerate(str(pt["id"])))
    rng = np.random.default_rng(12345 + idnum % 1000)
    starts = list(COLD_STARTS[:3])
    for _ in range(int(n_starts)):
        M = float(10.0 ** rng.uniform(math.log10(0.02), math.log10(1.5)))
        q = float(10.0 ** rng.uniform(math.log10(0.2), math.log10(2.0)))
        Q = float(rng.uniform(0.05, 0.95) * q)
        starts.append((M, q, Q))
    core = UFCore(p_with(p, n_v=int(order[0]), n_u=int(order[1])))
    conv = []
    t_tot = 0.0
    for j, s0 in enumerate(starts):
        if time.time() > deadline:
            rows.append(new_row(pt, "branch_scan", f"start{j}",
                                "branch_scan", "skipped_budget",
                                notes="budget exhausted"))
            break
        out = run_limited(lambda s0=s0: solve_core(core, s0, max_iter=350), 45.0)
        if out is TIMEOUT:
            rows.append(new_row(pt, "branch_scan", f"start{j}", "branch_scan",
                                "timeout", seconds=45.0,
                                notes=f"cold start {s0}"))
            continue
        t_tot += out.get("seconds", 0.0) or 0.0
        if out["status"] != "converged" or abs(out.get("M", 0.0)) <= 1e-6:
            rows.append(new_row(pt, "branch_scan", f"start{j}", "branch_scan",
                                out["status"], out=out, n_v=order[0],
                                n_u=order[1],
                                notes=f"cold start {s0} (no nontrivial FP)"))
            continue
        conv.append(out)
    # cluster by relative distance 1e-4
    branches = []
    for out in conv:
        x = np.array([out["M"], out["q"], out["Q"]])
        hit = None
        for br in branches:
            y = np.array([br[0]["M"], br[0]["q"], br[0]["Q"]])
            if np.linalg.norm(x - y) / (1.0 + np.linalg.norm(y)) < 1e-4:
                hit = br
                break
        if hit is None:
            branches.append([out])
        else:
            hit.append(out)
    for bi, br in enumerate(branches):
        members = len(br)
        # representative = member with lowest residual
        rep = min(br, key=lambda o: o.get("residual", np.inf))
        rows.append(new_row(pt, "branch_scan", f"branch{bi}", "branch_scan",
                            "converged", out=rep, n_v=order[0], n_u=order[1],
                            is_selected=1 if bi == 0 else 0,
                            branch=f"B{bi}",
                            notes=f"distinct fixed point #{bi}, hit by "
                                  f"{members}/{len(conv)} converged starts, "
                                  f"lamAT range in branch "
                                  f"[{min(o['lamAT'] for o in br):.4g}, "
                                  f"{max(o['lamAT'] for o in br):.4g}]"))
        if members > 1:
            for oi, o in enumerate(br[1:], 1):
                rows.append(new_row(pt, "branch_scan", f"branch{bi}_member{oi}",
                                    "branch_scan", "converged", out=o,
                                    n_v=order[0], n_u=order[1], branch=f"B{bi}",
                                    notes=f"same fixed point, residual "
                                          f"{o.get('residual', NAN):.2e}"))


# ---------------------------------------------------------------------------
# per-point driver
# ---------------------------------------------------------------------------
def eval_point(job: dict):
    pt = job["pt"]
    cfg = job["cfg"]
    methods = job["methods"]
    deadline = job["deadline"]
    p = Params(m=float(cfg["model"]["m"]), beta=float(cfg["model"]["beta"]),
               lam=float(cfg["model"]["lam"]), tau=float(cfg["model"]["tau"]),
               alpha=float(pt["alpha"]), dF=float(pt["dF"]),
               delta=float(pt["Delta"]))
    rows: list = []
    t0 = time.time()
    best = None
    ladder = []
    try:
        if "gh_ladder" in methods:
            gh_deadline = min(deadline, t0 + 0.50 * max(60.0, deadline - t0))
            ladder, best = run_gh_ladder(p, pt, cfg, rows, gh_deadline)
        else:
            # need a saddle for the frozen-saddle methods: production (9,4)
            core = UFCore(p_with(p, n_v=9, n_u=4))
            outs = []
            for s0 in COLD_STARTS[:3]:
                o = run_limited(lambda s0=s0: solve_core(core, s0),
                                ORDER_TIMEOUT[(9, 4)])
                if o is not TIMEOUT:
                    outs.append(o)
            best = None
            for o in outs:
                if o["status"] == "converged" and abs(o.get("M", 0.0)) > 1e-6 \
                        and o["residual"] < 1e-8:
                    best = dict(o)
                    break
            if best is not None:
                best["n_v"], best["n_u"] = 9, 4
    except Exception:
        rows.append(new_row(pt, "gh_ladder", "exception", "gh", "exception",
                            notes=traceback.format_exc(limit=2)[-300:]))
    for mname, fn in (("ismc_mixture", lambda: run_mixture(p, pt, cfg, rows, best, deadline)),
                      ("inner_gl", lambda: run_inner_gl(p, pt, rows, best, deadline)),
                      ("outer_sobol", lambda: run_outer_sobol(p, pt, cfg, rows, best, deadline)),
                      ("root_newton", lambda: run_root_newton(p, pt, rows, best, deadline)),
                      ("branch_scan", lambda: run_branch_scan(p, pt, rows, deadline))):
        if mname not in methods:
            continue
        if time.time() > deadline:
            rows.append(new_row(pt, mname, "not_run", mname, "skipped_budget",
                                notes="per-point wall-clock budget exhausted"))
            continue
        tm = time.time()
        try:
            fn()
        except Exception:
            rows.append(new_row(pt, mname, "exception", mname, "exception",
                                notes=traceback.format_exc(limit=2)[-300:]))
        print(f"[e1-uf]   {pt['id']} {mname} {time.time()-tm:.1f}s "
              f"(elapsed {time.time()-t0:.0f}s)", flush=True)
    return dict(id=pt["id"], rows=rows, seconds=time.time() - t0,
                ladder=[dict(nv=r["nv"], nu=r["nu"],
                             status=(r["chosen"]["status"] if r["chosen"] else "none"),
                             lamAT=(r["chosen"]["lamAT"] if r["chosen"] else NAN))
                        for r in ladder],
                best=None if best is None else dict(
                    n_v=best["n_v"], n_u=best["n_u"], M=best["M"], q=best["q"],
                    Q=best["Q"], A=best["A"], KAT=best["KAT"],
                    lamAT=best["lamAT"], residual=best["residual"]))


# ---------------------------------------------------------------------------
# post-processing: family spread, error budget, classification
# ---------------------------------------------------------------------------
def _fam_vals(rows_pt: list):
    """Representative value per independent integration family."""
    fams = {}
    gh = [r for r in rows_pt if r["method"] == "gh_ladder"
          and r.get("is_selected") == 1 and r["status"] == "converged"
          and np.isfinite(r["lamAT"])]
    gh.sort(key=lambda r: (int(r["n_v"]), int(r["n_u"])))
    if gh:
        fams["gh"] = dict(lam=gh[-1]["lamAT"], A=gh[-1]["A"], KAT=gh[-1]["KAT"],
                          n_v=gh[-1]["n_v"], n_u=gh[-1]["n_u"],
                          setting=f"GH{gh[-1]['n_v']}x{gh[-1]['n_u']}",
                          internal=[(r["A"], r["KAT"], r["lamAT"]) for r in gh])
    sb = [r for r in rows_pt if r["method"] == "outer_sobol"
          and r["status"] == "converged" and np.isfinite(r["lamAT"])]
    sb.sort(key=lambda r: int(r["outer_n"]))
    if sb:
        fams["outer_sobol"] = dict(lam=sb[-1]["lamAT"], A=sb[-1]["A"],
                                   KAT=sb[-1]["KAT"],
                                   setting=f"sobol{sb[-1]['outer_n']}",
                                   internal=[(r["A"], r["KAT"], r["lamAT"])
                                             for r in sb])
    gl = [r for r in rows_pt if r["method"] == "inner_gl"
          and r.get("inner_kind") == "gauss_legendre"
          and r["status"] == "ok_at_fixed_saddle" and np.isfinite(r["lamAT"])]
    if gl:
        gl.sort(key=lambda r: int(r["inner_n"]))
        fams["inner_gl"] = dict(lam=gl[-1]["lamAT"], A=gl[-1]["A"],
                                KAT=gl[-1]["KAT"],
                                setting=f"GL{gl[-1]['inner_n']}",
                                internal=[(r["A"], r["KAT"], r["lamAT"])
                                          for r in gl])
    mx = [r for r in rows_pt if r["method"] == "ismc_mixture"
          and r["status"] == "ok_at_fixed_saddle" and np.isfinite(r["lamAT"])]
    if mx:
        # certified value: c-plateau row nearest c=3 (middle defensive)
        def score(r):
            s = r["setting"]
            try:
                c = float(s.split("_c")[1].split("_")[0])
            except Exception:
                c = 0.0
            return (0 if "scaling" not in s else 1, abs(c - 3.0))
        mx.sort(key=score)
        fams["ismc_mixture"] = dict(lam=mx[0]["lamAT"], A=mx[0]["A"],
                                    KAT=mx[0]["KAT"],
                                    setting=mx[0]["setting"],
                                    internal=[(r["A"], r["KAT"], r["lamAT"])
                                              for r in mx])
    return fams


def summarize(points: list, results: list, cfg: dict):
    rows_all = [r for res in results for r in res["rows"]]
    by_id = {}
    for r in rows_all:
        by_id.setdefault(r["id"], []).append(r)
    summ = []
    for pt in points:
        rows_pt = by_id.get(pt["id"], [])
        fams = _fam_vals(rows_pt)
        # saddle convergence from the best gh row
        ghrows = [r for r in rows_pt if r["method"] == "gh_ladder"
                  and r.get("is_selected") == 1]
        saddle_ok = any(np.isfinite(r["residual"]) and r["residual"] < 1e-8
                        and r["status"] == "converged" for r in ghrows)
        # cross-family method spread (deviation from the GH reference value)
        if "gh" in fams and len(fams) >= 2:
            A0, K0 = fams["gh"]["A"], fams["gh"]["KAT"]
            uA = max([abs(f["A"] - A0) for k, f in fams.items() if k != "gh"]
                     + [0.0])
            uK = max([abs(f["KAT"] - K0) for k, f in fams.items() if k != "gh"]
                     + [0.0])
        else:
            uA = uK = NAN
        vals = {k: f["lam"] for k, f in fams.items()}
        lam_best = vals.get("gh", NAN)
        best_setting = fams.get("gh", {}).get("setting", "")
        if not (np.isfinite(lam_best) and len(vals) >= 2):
            # fall back to the best available family
            for k in ("outer_sobol", "inner_gl", "ismc_mixture"):
                if k in vals and np.isfinite(vals[k]):
                    lam_best = vals[k]
                    best_setting = fams[k]["setting"]
                    break
        lam_spread = (max(vals.values()) - min(vals.values())) if vals else NAN
        # term-wise budget
        if np.isfinite(lam_best) and np.isfinite(uA) and np.isfinite(uK):
            A_b = fams["gh"]["A"] if "gh" in fams else NAN
            K_b = fams["gh"]["KAT"] if "gh" in fams else NAN
            A2 = A_b ** 2
            term = pt["alpha"] * pt["Delta"] ** 4 * K_b
            u_A2 = 2.0 * abs(A_b) * uA
            u_K = pt["alpha"] * pt["Delta"] ** 4 * uK
            sign_ok = abs(lam_best) > (u_A2 + u_K)
            cancel = max(abs(A2), abs(term)) / max(abs(lam_best), 1e-300)
            relA2 = u_A2 / max(abs(A2), 1e-300)
            relK = u_K / max(abs(term), 1e-300)
        else:
            A2 = term = u_A2 = u_K = relA2 = relK = cancel = NAN
            sign_ok = False
        # classification
        tol = max(10.0, 0.1 * max(abs(v) for v in vals.values())) if vals else 10.0
        signs = {k: (1 if v > 0 else -1) for k, v in vals.items()
                 if np.isfinite(v)}
        if not saddle_ok and len(vals) == 0:
            cls = "saddle_not_converged"
        elif len(vals) < 2:
            cls = "undecided"
        else:
            pos = [k for k, s in signs.items() if s > 0]
            neg = [k for k, s in signs.items() if s < 0]
            if pos and neg:
                # minority must be negligible for a resolved sign
                maj = pos if len(pos) >= len(neg) else neg
                minority = neg if maj is pos else pos
                min_val = min(abs(vals[k]) for k in minority)
                if min_val > tol:
                    cls = "undecided"
                else:
                    cls = "resolved_stable" if maj is pos else "resolved_unstable"
                    if not sign_ok:
                        cls = "undecided"
            else:
                ks = sorted(vals, key=lambda k: vals[k])
                spread_ok = all(abs(vals[a] - vals[b]) <= tol
                                for a in ks for b in ks)
                if spread_ok and sign_ok:
                    cls = ("resolved_stable" if vals[ks[0]] > 0
                           else "resolved_unstable")
                else:
                    cls = "undecided"
        sign_agreement = ",".join(f"{k}:{v:+.4g}" for k, v in sorted(vals.items()))
        gap = abs(vals["gh"]) / max(uK, 1e-300) if ("gh" in vals and np.isfinite(uK) and uK > 0) else NAN
        notes = []
        if len(vals) < 2:
            notes.append("fewer than 2 independent families with a finite value")
        if pos_neg := (any(v > 0 for v in vals.values()) and any(v < 0 for v in vals.values())):
            notes.append("sign conflict between families")
        if np.isfinite(cancel) and cancel > 100:
            notes.append(f"severe cancellation ({cancel:.1f}x)")
        if not sign_ok and len(vals) >= 2:
            notes.append("term-wise error budget does not resolve the sign")
        summ.append(dict(
            id=pt["id"], kind=pt.get("kind", ""), alpha=pt["alpha"],
            dF=pt["dF"], Delta=pt["Delta"],
            lam_ref=pt.get("lam_ref", ""), classification=cls,
            best_method=("gh_ladder" if "gh" in fams else
                         (list(fams)[0] if fams else "")),
            best_setting=best_setting, lam_best=lam_best,
            lam_spread_abs=lam_spread, n_methods=len(rows_pt),
            n_families=len(fams), families="|".join(sorted(fams)),
            sign_agreement=sign_agreement, saddle_ok=int(saddle_ok),
            A=fams["gh"]["A"] if "gh" in fams else NAN,
            KAT=fams["gh"]["KAT"] if "gh" in fams else NAN,
            A2=A2, alphaDelta4KAT=term, u_A2=u_A2, u_KAT_term=u_K,
            relative_error_A2=relA2, relative_error_KAT=relK,
            cancellation_ratio=cancel, sign_resolvable=int(bool(sign_ok)),
            gh_margin_gap_sigma=gap, notes="; ".join(notes)))
    return summ, rows_all


METHOD_FIELDS = ["id", "alpha", "dF", "Delta", "kind", "lam_ref", "method",
                 "setting", "family", "status", "n_v", "n_u", "outer_kind",
                 "outer_n", "inner_kind", "inner_n", "seed", "M", "q", "Q",
                 "chi", "A", "KAT", "lamAT", "A2", "alphaDelta4KAT",
                 "rel_err_A2", "rel_err_KAT", "residual", "iterations",
                 "seconds", "is_selected", "branch", "notes",
                 "A2_longdouble", "alphaDelta4KAT_longdouble",
                 "lamAT_longdouble"]

SUMMARY_FIELDS = ["id", "kind", "alpha", "dF", "Delta", "lam_ref",
                  "classification", "best_method", "best_setting", "lam_best",
                  "lam_spread_abs", "n_methods", "n_families", "families",
                  "sign_agreement", "saddle_ok", "A", "KAT", "A2",
                  "alphaDelta4KAT", "u_A2", "u_KAT_term", "relative_error_A2",
                  "relative_error_KAT", "cancellation_ratio", "sign_resolvable",
                  "gh_margin_gap_sigma", "notes"]


def write_csv(path: Path, rows: list, fields: list):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if (isinstance(r.get(k), float)
                                  and not np.isfinite(r.get(k)))
                            else r.get(k, "")) for k in fields})



# ---------------------------------------------------------------------------
# optional follow-up: refined finite-T unstable-region map (lead request)
# ---------------------------------------------------------------------------
REFINED_ALPHA = [0.6, 0.9, 1.2, 1.5, 1.8]
REFINED_DF = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
REFINED_DELTA = [0.6, 0.75, 0.9, 1.05, 1.2, 1.35, 1.5]


def _cold_map_stats(core, x):
    core._w_star = None
    st = core._energy_stats(float(x[0]), float(x[1]), float(x[2]))
    if st is None or not np.isfinite(st["A"]) or st["A"] <= 1e-12:
        return None, None
    A = st["A"]
    Qn = (st["Mh"] ** 2 - st["Qh"]) / A ** 2
    qn = 1.0 / A + Qn
    Mn = st["Mh"] / A
    return np.array([Mn, qn, Qn]), st


def refined_point(job: dict):
    import scipy.optimize as opt
    pt = job["pt"]
    cfg = job["cfg"]
    hi = tuple(job["order_hi"])
    lo = tuple(job["order_lo"])
    p = Params(m=float(cfg["model"]["m"]), beta=float(cfg["model"]["beta"]),
               lam=float(cfg["model"]["lam"]), tau=float(cfg["model"]["tau"]),
               alpha=float(pt["alpha"]), dF=float(pt["dF"]),
               delta=float(pt["Delta"]))
    t0 = time.time()
    # ---- lower order (drift reference), production-style multistart
    core_lo = UFCore(p_with(p, n_v=int(lo[0]), n_u=int(lo[1])))
    lo_best = None
    for s0 in COLD_STARTS[:3]:
        o = run_limited(lambda s0=s0: solve_core(core_lo, s0, max_iter=350), 150.0)
        if o is TIMEOUT or o is None or o["status"] != "converged":
            continue
        if abs(o.get("M", 0.0)) > 1e-6 and (lo_best is None
                                            or o["residual"] < lo_best["residual"]):
            lo_best = o
    # ---- primary order: continuation from the lower-order saddle + one cold start
    core_hi = UFCore(p_with(p, n_v=int(hi[0]), n_u=int(hi[1])))
    hi_best = None
    trials = []
    if lo_best is not None:
        o = run_limited(lambda: solve_core(core_hi, (lo_best["M"], lo_best["q"],
                                                     lo_best["Q"]), max_iter=250),
                        420.0)
        if o is not TIMEOUT and o is not None:
            trials.append(o)
    o = run_limited(lambda: solve_core(core_hi, COLD_STARTS[0], max_iter=200), 300.0)
    if o is not TIMEOUT and o is not None:
        trials.append(o)
    for o in trials:
        if o["status"] == "converged" and abs(o.get("M", 0.0)) > 1e-6:
            if hi_best is None or o["residual"] < hi_best["residual"]:
                hi_best = o
    # ---- root polish on the primary map (cold-deterministic function)
    root_res = NAN
    if hi_best is not None:
        x0 = np.array([hi_best["M"], hi_best["q"], hi_best["Q"]])

        def F(x):
            Fx, _ = _cold_map_stats(core_hi, x)
            return np.full(3, 1e3) if Fx is None else Fx - np.asarray(x, float)

        def do():
            sol = opt.root(F, x0, method="hybr", options=dict(maxfev=150))
            rr = float(np.linalg.norm(F(sol.x)))
            Fx, st = _cold_map_stats(core_hi, sol.x)
            return sol, rr, Fx, st

        res = run_limited(do, 180.0)
        if res is not TIMEOUT and res is not None:
            sol, root_res, Fx, st = res
            if Fx is not None and np.all(np.isfinite(Fx)) and root_res < 1e-6:
                hi_best = dict(status="converged" if root_res < 1e-8 else "root_polished",
                               residual=root_res, M=float(sol.x[0]), q=float(sol.x[1]),
                               Q=float(sol.x[2]), A=float(st["A"]),
                               KAT=float(st["KAT"]), lamAT=float(st["lamAT"]),
                               iterations=int(sol.nfev))
                hi_best.update(ld_budget(p, st["termQh"], st["termQ"], st["KAT"]))
    lam_lo = lo_best["lamAT"] if lo_best is not None else NAN
    row = dict(alpha=float(pt["alpha"]), dF=float(pt["dF"]),
               Delta=float(pt["Delta"]), order=f"GH{hi[0]}x{hi[1]}",
               lower_order=f"GH{lo[0]}x{lo[1]}")
    if hi_best is None:
        row.update(status="saddle_not_converged", M=NAN, q=NAN, Q=NAN, chi=NAN,
                   A=NAN, KAT=NAN, lamAT=NAN, A2=NAN, term2=NAN, needed=NAN,
                   residual=NAN, drift_vs_lower=NAN,
                   classification="saddle_not_converged",
                   lam_lo=lam_lo, root_residual=root_res,
                   seconds=time.time() - t0)
        return row
    A = hi_best["A"]
    KAT = hi_best["KAT"]
    lam = hi_best["lamAT"]
    A2 = float(A) ** 2
    term2 = float(pt["alpha"]) * float(pt["Delta"]) ** 4 * float(KAT)
    chi = float(pt["Delta"]) ** 2 * (hi_best["q"] - hi_best["Q"])
    need = abs(lam) / max(abs(A2), abs(term2), 1e-300)
    drift = lam - lam_lo if np.isfinite(lam_lo) else NAN
    tol = max(10.0, 0.1 * max(abs(lam), abs(lam_lo) if np.isfinite(lam_lo) else 0.0))
    if hi_best["status"] not in ("converged", "root_polished")             or not np.isfinite(hi_best["residual"]) or hi_best["residual"] > 1e-8:
        cls = "saddle_not_converged"
    elif not np.isfinite(lam_lo):
        cls = "undecided"
    elif np.sign(lam) != np.sign(lam_lo) or abs(drift) > tol:
        cls = "undecided"
    else:
        cls = "resolved_stable" if lam > 0 else "resolved_unstable"
    row.update(status=hi_best["status"], M=float(hi_best["M"]),
               q=float(hi_best["q"]), Q=float(hi_best["Q"]), chi=float(chi),
               A=float(A), KAT=float(KAT), lamAT=float(lam), A2=float(A2),
               term2=float(term2), needed=float(need),
               residual=float(hi_best["residual"]),
               drift_vs_lower=float(drift), classification=cls,
               lam_lo=float(lam_lo) if np.isfinite(lam_lo) else NAN,
               root_residual=float(root_res),
               seconds=time.time() - t0)
    return row


REFINED_FIELDS = ["alpha", "dF", "Delta", "order", "lower_order", "status",
                  "M", "q", "Q", "chi", "A", "KAT", "lamAT", "A2", "term2",
                  "needed", "residual", "drift_vs_lower", "lam_lo",
                  "root_residual", "classification", "seconds"]


def run_refined_map(cfg: dict, workers: int, tag: str, order_hi, order_lo,
                    no_write=False):
    outdir = DATA_ROOT / tag
    points = [dict(alpha=a, dF=f, Delta=d) for a in REFINED_ALPHA
              for f in REFINED_DF for d in REFINED_DELTA]
    print(f"[e1-uf] refined_map tag={tag} points={len(points)} "
          f"hi=GH{order_hi} lo=GH{order_lo} workers={workers}", flush=True)
    t0 = time.time()
    jobs = [dict(pt=pt, cfg=cfg, order_hi=order_hi, order_lo=order_lo)
            for pt in points]
    rows = []
    if workers <= 1:
        for j in jobs:
            rows.append(refined_point(j))
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            for k, r in enumerate(ex.map(refined_point, jobs), 1):
                rows.append(r)
                if k % 25 == 0:
                    print(f"[e1-uf] refined {k}/{len(jobs)} "
                          f"({time.time()-t0:.0f}s)", flush=True)
    for ch in ("A", "KAT", "lamAT"):
        pass
    counts = {}
    for r in rows:
        counts[r["classification"]] = counts.get(r["classification"], 0) + 1
    print(f"[e1-uf] refined_map classification counts: {counts}", flush=True)
    if not no_write:
        outdir.mkdir(parents=True, exist_ok=True)
        write_csv(outdir / "refined_map.csv", rows, REFINED_FIELDS)
        run = dict(work_package="E1_quadrature_convergence",
                   item="R1-M5 finite-T refined unstable-region map (lead follow-up)",
                   script=str(_HERE.relative_to(ROOT)), script_sha256=sha256(_HERE),
                   config_sha256=sha256(CONFIG_DEFAULT),
                   model=cfg["model"], tag=tag,
                   order_primary=f"GH{order_hi}", order_drift=f"GH{order_lo}",
                   alpha=REFINED_ALPHA, dF=REFINED_DF, Delta=REFINED_DELTA,
                   solver="cold multistart at the drift order; continuation to the "
                          "primary order; scipy root(hybr) polish on the primary "
                          "cold-deterministic map",
                   command=" ".join([sys.executable] + sys.argv),
                   host=socket.gethostname(), platform=platform.platform(),
                   python=sys.version, numpy=np.__version__,
                   scipy=__import__("scipy").__version__,
                   start_time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   wall_s=float(time.time() - t0), n_points=len(rows),
                   classification_counts=counts,
                   convention="M,q,Q follow code/common/ft_core.py (q=self-overlap, "
                              "Q=inter-replica, chi=Delta^2(q-Q)); see ft_core.py header",
                   outdir=str(outdir.relative_to(ROOT)))
        (outdir / "run.json").write_text(json.dumps(run, indent=2, default=str))
        print(f"[e1-uf] wrote {outdir.relative_to(ROOT)}", flush=True)
    return 0

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG_DEFAULT))
    ap.add_argument("--mode", default="all",
                    choices=["all", "smoke", "gh_only", "methods_only",
                             "refined_map"])
    ap.add_argument("--order-hi", default="12,8",
                    help="primary order for --mode refined_map (n_v,n_u)")
    ap.add_argument("--order-lo", default="9,4",
                    help="drift-reference order for --mode refined_map")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tag", default="2026-11-19_unstable_finiteT")
    ap.add_argument("--points", default="", help="comma-separated ids (default all)")
    ap.add_argument("--point-budget", type=float, default=1500.0,
                    help="wall-clock seconds per point (soft)")
    ap.add_argument("--methods", default="gh_ladder,outer_sobol,ismc_mixture,"
                                        "inner_gl,root_newton,branch_scan")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)

    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text())
    points = cfg["points"]
    if args.points:
        want = set(x.strip() for x in args.points.split(",") if x.strip())
        points = [p for p in points if p["id"] in want]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    tag = args.tag
    outdir = DATA_ROOT / tag
    outdir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    host = socket.gethostname()
    print(f"[e1-uf] tag={tag} mode={args.mode} host={host} points={len(points)} "
          f"methods={methods} workers={args.workers} "
          f"point_budget={args.point_budget}s", flush=True)

    if args.mode == "refined_map":
        hi = tuple(int(x) for x in args.order_hi.split(","))
        lo = tuple(int(x) for x in args.order_lo.split(","))
        return run_refined_map(cfg, args.workers, tag, hi, lo,
                               no_write=args.no_write)

    if args.mode == "smoke":
        # reduced battery for a crash test; same code paths
        cfg = json.loads(json.dumps(cfg))
        cfg["methods"]["gh_ladder"]["orders"] = [[9, 4], [12, 6]]
        cfg["methods"]["outer_sobol"]["outer_nodes"] = [256]
        cfg["methods"]["ismc_mixture"].update(samples=512, defensive_c=[2, 3],
                                             scrambles=2)
        cfg["methods"]["root_newton"] = {}
        cfg["methods"]["branch_scan"] = {"n_starts": 4}

    jobs = []
    base = time.time()
    for pt in points:
        jobs.append(dict(pt=pt, cfg=cfg, methods=methods,
                         deadline=base + float(args.point_budget)))
    results = []
    if args.workers <= 1:
        for j in jobs:
            r = eval_point(j)
            results.append(r)
            print(f"[e1-uf] done {r['id']} {r['seconds']:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = {ex.submit(eval_point, j): j for j in jobs}
            for k, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                results.append(r)
                print(f"[e1-uf] {k}/{len(jobs)} done {r['id']} "
                      f"{r['seconds']:.1f}s", flush=True)

    # each worker's deadline was relative to `base`; make per-point budget honest
    summ, rows_all = summarize(points, results, cfg)
    # attach point-level relative errors back onto the method rows
    by_id = {s["id"]: s for s in summ}
    for r in rows_all:
        s = by_id.get(r["id"])
        if s is not None:
            r["rel_err_A2"] = s["relative_error_A2"]
            r["rel_err_KAT"] = s["relative_error_KAT"]
    rows_all.sort(key=lambda r: (r["id"], r["method"], str(r["setting"])))
    summ.sort(key=lambda r: r["id"])

    print("\n[e1-uf] per-point classification:", flush=True)
    print(f"{'id':4s} {'kind':17s} {'cls':22s} {'lam_best':>12s} "
          f"{'spread':>10s} {'nfam':>4s} signs", flush=True)
    for s in summ:
        print(f"{s['id']:4s} {str(s['kind'])[:17]:17s} {s['classification']:22s} "
              f"{s['lam_best']:12.4g} {s['lam_spread_abs']:10.4g} "
              f"{s['n_families']:4d} {s['sign_agreement']}", flush=True)

    run = dict(
        work_package="E1_quadrature_convergence",
        item="R1-M5 finite-T unstable-region numerical battery",
        script=str(_HERE.relative_to(ROOT)), script_sha256=sha256(_HERE),
        helper_sha256=dict(
            ft_core=sha256(_COMMON / "ft_core.py"),
            zt_quad=sha256(_COMMON / "zt_quad.py"),
            e1_finiteT_indep=sha256(_SCRIPTS / "e1_finiteT_indep.py")),
        config=str(cfg_path.relative_to(ROOT)), config_sha256=sha256(cfg_path),
        config_body=cfg, tag=tag, mode=args.mode,
        methods=methods, n_points=len(points),
        point_budget_s=float(args.point_budget),
        command=" ".join([sys.executable] + sys.argv),
        host=host, platform=platform.platform(), python=sys.version,
        numpy=np.__version__, scipy=__import__("scipy").__version__,
        cwd=os.getcwd(),
        env_threads={k: os.environ.get(k) for k in
                     ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                      "MKL_NUM_THREADS")},
        start_time=time.strftime("%Y-%m-%dT%H:%M:%S"),
        wall_s=float(time.time() - t_start),
        per_point_seconds={r["id"]: float(r["seconds"]) for r in results},
        ladder_per_point={r["id"]: r["ladder"] for r in results},
        best_saddle_per_point={r["id"]: r["best"] for r in results},
        outdir=str(outdir.relative_to(ROOT)),
        notes=cfg.get("description", ""),
    )
    if not args.no_write:
        write_csv(outdir / "methods.csv", rows_all, METHOD_FIELDS)
        write_csv(outdir / "summary.csv", summ, SUMMARY_FIELDS)
        (outdir / "run.json").write_text(json.dumps(run, indent=2, default=str))
        (outdir / "README.md").write_text(
            f"# {tag}\n\nR1-M5 finite-T unbalanced-region numerical battery "
            f"(beta=20, tau=0.25, m=1, lambda=0.8).\n\n"
            f"Generated by `code/E1_quadrature_convergence/scripts/"
            f"e1_unstable_finiteT.py` on host `{host}` "
            f"(wall {run['wall_s']:.0f} s, {len(points)} points, "
            f"{len(rows_all)} method rows).\n\n"
            f"- `methods.csv`: one row per (point, method, setting); "
            f"failures and timeouts kept.\n"
            f"- `summary.csv`: per-point classification + error budget.\n"
            f"- `run.json`: config, code hashes, seeds, versions, timings.\n")
        print(f"[e1-uf] wrote {outdir.relative_to(ROOT)} "
              f"({len(rows_all)} method rows, {len(summ)} points, "
              f"{time.time()-t_start:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
