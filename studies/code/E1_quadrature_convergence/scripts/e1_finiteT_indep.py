"""e1_finiteT_indep.py -- independent (non-matched-GH) integration of the
finite-T inner u-average.  Work package E1, check R1-M5(a).

Context
-------
The production finite-T RS solver (code/common/ft_core.py) evaluates the inner
u-average (a 3-D average over the Gaussian u ~ N(0, chi) with the Boltzmann
weight exp(-beta H(g(zbar+u))), chi = delta^2 (q-Q)) with a tensor-product
Gauss-Hermite rule that is *Laplace matched* at every outer v node.  Nothing in
the repository evaluates that inner average with an independent rule.  This
script does, with a FROZEN scrambled-Sobol importance-sampling Monte Carlo:

  target(w)  ∝ exp(-psi(w)),       psi(w) = beta H(g(zbar+w)) + |w|^2/(2 chi)
  proposal   q(w) = N(w*, H^{-1}), H = Hess psi(w*)   (Laplace matching)
  estimator  <F> = sum_i W_i F(w* + L x_i) / sum_i W_i,
             W_i = exp(-psi(w*+L x_i) + |x_i|^2/2),  L L^T = H^{-1},
             x_i frozen (standard normal nodes, identical for every v node)

The outer v-average is a tensor-product Gauss-Hermite rule with the production
order n_v (and n_v=16 for a second column); this is declared and justified in
the findings note: production uses GH in the outer variable, the alternative
question is about the peaked inner average, and holding the outer rule fixed
isolates the inner error.  A fully independent outer-Sobol column is also
produced for the reference point as a sanity check.

Every statistic (Mh, qh, Qh, A, K_AT, lambda_AT) is reconstructed from the
6-D average with the exact formulas of ft_core.RSCore._energy_stats, and
compared with the matched-GH values at (n_v,n_u) = (9,4), (9,8), (16,4),
(16,8) and, at the reference point, (8,6).  The frozen nodes make the map a
deterministic function of (M,q,Q), which is required by the optional MC
fixed-point re-solve.

Read-only imports from code/common (never modified): ft_core, zt_quad.

Outputs (never overwrites): data/processed/E1_quadrature_convergence/<tag>/
    estimates.csv   long table: one row per (point, saddle, centre rule,
                    outer rule, inner rule, node seed)
    saddles.csv     saddle solve diagnostics (both quadrature orders)
    run.json        config + seeds + versions + script hash + wall time
    README.md       short data note

Usage
-----
    python scripts/e1_finiteT_indep.py --mode ref  --workers 1
    python scripts/e1_finiteT_indep.py --mode grid --workers 12
    python scripts/e1_finiteT_indep.py --mode all  --workers 12
    # optional MC fixed point (2-3 points):
    python scripts/e1_finiteT_indep.py --mode fixed --workers 3
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3]                       # .../studies
_COMMON = _HERE.parents[2] / "common"         # .../studies/code/common
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

import ft_core as ft                          # noqa: E402  (read-only)
from ft_core import (Params, RSCore, local_quantities, gh_nodes3,  # noqa: E402
                     _chol3, _inv3)
import zt_quad                                # noqa: E402  (read-only)

Y3 = np.array([1.0, -1.0, 1.0])
NAN = float("nan")
DATA_ROOT = ROOT / "data" / "processed" / "E1_quadrature_convergence"


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def p_with(p: Params, **kw) -> Params:
    d = p.as_dict()
    d.update(kw)
    return Params(**d)


def make_core(p: Params, n_v: int | None = None, n_u: int | None = None) -> RSCore:
    return RSCore(p_with(p, **({} if n_v is None else {"n_v": int(n_v)}),
                         **({} if n_u is None else {"n_u": int(n_u)})))


def load_nodes(kind: str, n: int, seed: int = 0):
    """Frozen 3-D standard-normal nodes.  For 'gh', n = per-dimension order;
    for 'sobol'/'mc', n = total number of points."""
    kind = kind.lower()
    if kind == "gh":
        return gh_nodes3(int(n))
    if kind == "sobol":
        return zt_quad.nodes_sobol(int(n), int(seed))
    if kind == "mc":
        return zt_quad.nodes_mc(int(n), int(seed))
    raise ValueError(f"unknown node kind {kind!r}")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Laplace centre (identical rule to RSCore._energy_stats; reused internals)
# ---------------------------------------------------------------------------
def laplace_centre(p: Params, zbar: np.ndarray, chi: float, w0=None):
    """w* = argmin_psi from the given start (None = cold start at w=0),
    H = Hess psi(w*) + shift, L L^T = H^{-1}.  Returns (w, L, kkt_res)."""
    rc = RSCore(p)                     # only .p is used by _psi_min
    w = rc._psi_min(zbar, chi, None if w0 is None else np.asarray(w0, float))
    z = zbar + w
    _h, hgrad, hhess = local_quantities(z, p.dF, p.tau)
    eye = np.eye(3)[None]
    hess = p.beta * hhess + eye / chi
    ev = np.linalg.eigvalsh(hess)
    shift = np.maximum(0.0, 1e-10 - ev[:, 0])
    hess = hess + shift[:, None, None] * eye
    L = _chol3(_inv3(hess))
    grad_psi = p.beta * hgrad + w / chi
    kkt = float(np.max(np.linalg.norm(grad_psi, axis=1)
                       / (1.0 + np.linalg.norm(w, axis=1))))
    return w, L, kkt


# ---------------------------------------------------------------------------
# inner u-average with an ARBITRARY frozen node set
# ---------------------------------------------------------------------------
def eval_inner(p: Params, zbar: np.ndarray, chi: float, x: np.ndarray,
               qw: np.ndarray, w0=None, chunk: int = 32, cov_scale: float = 1.0,
               proposal: str = "laplace"):
    """Per-v-node inner averages with frozen nodes x (S,3), weights qw (S,).

    x are nodes for the STANDARD normal measure in the matched frame; qw are
    the corresponding quadrature weights (GH: tensor GH weights; MC: 1/S).
    Returns per-v-node arrays avg_grad (nv,3), avg_hess (nv,3,3),
    avg_grad_outer (nv,3,3) plus diagnostics.
    """
    nv = zbar.shape[0]
    S = x.shape[0]
    if proposal == "direct":
        # Fully non-Laplace proposal: u = sqrt(chi) x directly from the Gaussian
        # factor N(0, chi I); weight reduces to exp(-beta H).  No matched centre.
        w = np.zeros_like(zbar)
        L = np.ascontiguousarray(np.broadcast_to(
            math.sqrt(chi) * np.eye(3), (nv, 3, 3)))
        kkt = NAN
    else:
        w, L, kkt = laplace_centre(p, zbar, chi, w0)
        # Defensive proposal: w = w* + (cov_scale * L) x.  For a standard-normal
        # node set the self-normalised weight exp(-psi + |x|^2/2) is unchanged by
        # the covariance inflation: det(scale*L) is constant per v node and
        # cancels, so the estimator stays consistent (same target measure).
        L = cov_scale * L
    xw = 0.5 * np.sum(x * x, axis=1)                     # (S,)
    logqw = np.log(np.asarray(qw, float))
    ag = np.full((nv, 3), NAN)
    ah = np.full((nv, 3, 3), NAN)
    ago = np.full((nv, 3, 3), NAN)
    ess = np.full(nv, NAN)
    wmax = np.full(nv, NAN)
    bad = np.zeros(nv, dtype=bool)
    for s in range(0, nv, chunk):
        sl = slice(s, min(s + chunk, nv))
        m = sl.stop - sl.start
        u = w[sl, None, :] + np.einsum("nij,sj->nsi", L[sl], x)      # (m,S,3)
        zz = zbar[sl, None, :] + u
        h, hgrad, hhess = local_quantities(zz.reshape(-1, 3), p.dF, p.tau)
        h = h.reshape(m, S)
        hgrad = hgrad.reshape(m, S, 3)
        hhess = hhess.reshape(m, S, 3, 3)
        psi = p.beta * h + 0.5 * np.sum(u * u, axis=2) / chi        # (m,S)
        logw = -psi + xw[None, :] + logqw[None, :]
        mx = np.max(logw, axis=1, keepdims=True)
        wt = np.exp(logw - mx)
        nrm = np.sum(wt, axis=1)
        here_bad = (~np.isfinite(nrm)) | (nrm <= 0.0) | (~np.all(np.isfinite(wt), axis=1))
        nrm_safe = np.where(here_bad, 1.0, nrm)
        wtn = wt / nrm_safe[:, None]
        ag[sl] = np.einsum("ns,nsi->ni", wtn, hgrad)
        ah[sl] = np.einsum("ns,nsij->nij", wtn, hhess)
        outer = hgrad[:, :, :, None] * hgrad[:, :, None, :]
        ago[sl] = np.einsum("ns,nsij->nij", wtn, outer)
        ess[sl] = nrm ** 2 / np.maximum(np.sum(wt * wt, axis=1), 1e-300)
        wmax[sl] = np.max(wtn, axis=1)
        bad[sl] = here_bad
    ag[bad] = NAN
    ah[bad] = NAN
    ago[bad] = NAN
    diag = dict(ess_min=float(np.nanmin(ess)) if np.any(~bad) else NAN,
                ess_med=float(np.nanmedian(ess)) if np.any(~bad) else NAN,
                ess_frac=float(np.nanmedian(ess) / S) if np.any(~bad) else NAN,
                wmax_max=float(np.nanmax(wmax)) if np.any(~bad) else NAN,
                n_bad=int(np.sum(bad)), kkt_res=kkt, n_inner=int(S),
                w_star_norm_max=float(np.max(np.linalg.norm(w, axis=1))))
    return ag, ah, ago, diag


# ---------------------------------------------------------------------------
# reconstruct the RS statistics exactly as ft_core._energy_stats does
# ---------------------------------------------------------------------------
def assemble(p: Params, vw: np.ndarray, ag: np.ndarray, ah: np.ndarray,
             ago: np.ndarray) -> dict:
    if not (np.all(np.isfinite(ag)) and np.all(np.isfinite(ah))
            and np.all(np.isfinite(ago))):
        return dict(status="inner_failed", Mh=NAN, qh=NAN, Qh=NAN, A=NAN,
                    KAT=NAN, lamAT=NAN, termM=NAN, termQh=NAN, termQ=NAN)
    termM = float(np.sum(vw * (ag[:, 0] + ag[:, 2] - ag[:, 1])))
    trace_term = (np.trace(ah, axis1=1, axis2=2)
                  - p.beta * np.trace(ago, axis1=1, axis2=2))
    termQh = float(np.sum(vw * trace_term))
    termQ = float(np.sum(vw * np.sum(ag * ag, axis=1)))
    Mh = -p.alpha * p.beta * p.m * termM
    qh = p.alpha * p.beta * p.delta ** 2 * termQh / 2.0
    Qh = -p.alpha * p.beta ** 2 * p.delta ** 2 * termQ
    A = 2.0 * qh - Qh + p.beta * p.lam
    C = p.beta ** 2 * (ago - ag[:, :, None] * ag[:, None, :]) - p.beta * ah
    KAT = float(np.sum(vw * np.sum(C * C, axis=(1, 2))))
    lamAT = A ** 2 - p.alpha * p.delta ** 4 * KAT
    return dict(status="ok", Mh=Mh, qh=qh, Qh=Qh, A=A, KAT=KAT, lamAT=lamAT,
                termM=termM, termQh=termQh, termQ=termQ)


# ---------------------------------------------------------------------------
# one estimator evaluation at a frozen saddle
# ---------------------------------------------------------------------------
def stats_at(p: Params, M: float, q: float, Q: float,
             outer_kind: str, outer_n: int, outer_seed: int,
             inner_kind: str, inner_n: int, inner_seed: int,
             centre: str = "cold", w0=None, chunk: int = 32,
             cov_scale: float = 1.0, proposal: str = "laplace"):
    """Evaluate the 6-D average with an arbitrary outer/inner rule at (M,q,Q)."""
    out = dict(status="invalid_state", Mh=NAN, qh=NAN, Qh=NAN, A=NAN, KAT=NAN,
               lamAT=NAN, termM=NAN, termQh=NAN, termQ=NAN,
               ess_min=NAN, ess_med=NAN, ess_frac=NAN, wmax_max=NAN,
               n_bad=0, kkt_res=NAN, outer_n=int(outer_n), inner_n=int(inner_n),
               outer_seed=int(outer_seed), inner_seed=int(inner_seed))
    if not (np.all(np.isfinite([M, q, Q])) and q > Q >= -1e-12 and q > 0.0):
        return out
    chi = p.delta ** 2 * (q - Q)
    if chi <= 0.0:
        return out
    v, vw = load_nodes(outer_kind, outer_n, outer_seed)
    x, xw = load_nodes(inner_kind, inner_n, inner_seed)
    zbar = p.m * Y3[None, :] * M + p.delta * math.sqrt(max(Q, 0.0)) * v
    ag, ah, ago, diag = eval_inner(p, zbar, chi, x, xw, w0=w0, chunk=chunk,
                                   cov_scale=cov_scale, proposal=proposal)
    st = assemble(p, vw, ag, ah, ago)
    st.update(diag)
    st["outer_seed"] = int(outer_seed)
    st["inner_seed"] = int(inner_seed)
    st["outer_n"] = int(outer_n)
    st["inner_n"] = int(inner_n)
    st["chi"] = float(chi)
    st["cov_scale"] = float(cov_scale)
    st["proposal"] = proposal
    return st


def gh_stats_at(p: Params, M: float, q: float, Q: float, n_v: int, n_u: int,
                w0=None):
    """Matched-GH reference evaluated with the SAME frozen-saddle code path."""
    return stats_at(p, M, q, Q, "gh", n_v, 0, "gh", n_u, 0,
                    centre="cold", w0=w0)


# ---------------------------------------------------------------------------
# production saddle solve (matches ft_core protocol: cold start + multistart)
# ---------------------------------------------------------------------------
def solve_production(p: Params, n_v: int, n_u: int, x0=None, tol=1e-10,
                     max_iter=600):
    """Solve the matched-GH RS fixed point and return its diagnostics + the
    production statistics at the converged saddle (warm-continuation centre)."""
    core = make_core(p, n_v, n_u)
    t0 = time.time()
    starts = [tuple(x0) if x0 is not None else tuple(ft.DEFAULT_X0),
              (0.3, 0.8, 0.10), (1.0, 1.5, 0.30), (0.05, 0.0625, 1e-8)]
    best = None
    for k, s0 in enumerate(starts):
        out = core._solve_once(x0=s0, tol=tol, max_iter=max_iter)
        out["start"] = k
        if out["status"] == "converged":
            if best is None or (abs(out["M"]) > 1e-6 and abs(best["M"]) <= 1e-6):
                best = out
            if abs(out["M"]) > 1e-6:
                break
        elif best is None:
            best = out
    if best is None:
        best = out
    res = dict(n_v=int(n_v), n_u=int(n_u), status=best["status"],
               residual=float(best["residual"]), iterations=int(best["iterations"]),
               start=int(best.get("start", -1)), flipped=bool(best.get("flipped", False)),
               M=float(best["M"]), q=float(best["q"]), Q=float(best["Q"]),
               Mh=float(best["Mh"]), qh=float(best["qh"]), Qh=float(best["Qh"]),
               A=float(best["A"]), KAT=float(best["KAT"]),
               lamAT=float(best["lamAT"]), termM=float(best["termM"]),
               termQh=float(best["termQh"]), termQ=float(best["termQ"]),
               kappa=float(best.get("kappa", NAN)),
               accuracy=float(best.get("accuracy", NAN)),
               Dminus2=float(best.get("Dminus2", NAN)),
               Dplus2=float(best.get("Dplus2", NAN)),
               wall_s=float(time.time() - t0))
    res["w_star"] = None if core._w_star is None else core._w_star.copy()
    # exact production statistics at the converged saddle (one warm map call)
    try:
        F, st = core.rs_map(np.array([res["M"], res["q"], res["Q"]]))
        if st is not None:
            for k in ("Mh", "qh", "Qh", "A", "KAT", "lamAT", "termM", "termQh",
                      "termQ"):
                res["prod_" + k] = float(st[k])
            res["prod_residual"] = (float(np.linalg.norm(
                F - np.array([res["M"], res["q"], res["Q"]]))
                / (1.0 + np.linalg.norm([res["M"], res["q"], res["Q"]])))
                if F is not None else NAN)
        else:
            for k in ("Mh", "qh", "Qh", "A", "KAT", "lamAT", "termM", "termQh",
                      "termQ"):
                res["prod_" + k] = res[k]
            res["prod_residual"] = NAN
    except Exception:                                # a crash is data too
        for k in ("Mh", "qh", "Qh", "A", "KAT", "lamAT", "termM", "termQh",
                  "termQ"):
            res["prod_" + k] = res[k]
        res["prod_residual"] = NAN
        res["prod_stats_error"] = True
    return res


# ---------------------------------------------------------------------------
# estimator configuration from JSON
# ---------------------------------------------------------------------------
def estimator_specs(cfg: dict):
    """Return list of dicts describing every estimator to evaluate.

    Three independent inner rules are declared:
      * strict  -- the prescribed matched-Laplace proposal (cov_scale = 1);
      * defensive -- the same Laplace centre but the proposal covariance
        inflated by `defensive_mc.cov_scale` (a one-line change that leaves the
        target and the self-normalised weight formula unchanged; needed because
        at beta=20 the matched proposal misses secondary target modes);
      * direct  -- u ~ N(0, chi I) with weight exp(-beta H): no Laplace centre
        at all, the most assumption-free inner Monte Carlo.
    """
    specs = []
    for nv, nu in cfg["gh_ladder"]:
        specs.append(dict(kind="gh", outer_kind="gh", outer_n=int(nv),
                          inner_kind="gh", inner_n=int(nu), inner_seed=0,
                          centre="cold", proposal="laplace", cov_scale=1.0,
                          label=f"GH({nv},{nu})"))
    for sec, proposal, kind in (("inner_mc", "laplace", "mc"),
                                ("defensive_mc", "laplace", "mc_def"),
                                ("direct_mc", "direct", "mc_direct")):
        sc = cfg.get(sec)
        if not sc or not sc.get("enabled", True):
            continue
        if sec == "inner_mc":
            cs = 1.0
            pref = "MCstrict"
        elif sec == "defensive_mc":
            cs = float(sc["cov_scale"])
            pref = "MCdef(c=%.2g)" % cs
        else:
            cs = 1.0
            pref = "MCdirect"
        for nv in sc["outer_n_v"]:
            for seed in sc["seeds"]:
                specs.append(dict(kind=kind, outer_kind="gh", outer_n=int(nv),
                                  inner_kind=sc["kind"], inner_n=int(sc["n"]),
                                  inner_seed=int(seed), centre="cold",
                                  proposal=proposal, cov_scale=cs,
                                  label="%s(S=%d,seed=%d)/GHouter(%d)"
                                  % (pref, int(sc["n"]), int(seed), int(nv))))
            if sc.get("plain_seed") is not None:
                specs.append(dict(kind=kind, outer_kind="gh", outer_n=int(nv),
                                  inner_kind="mc", inner_n=int(sc["n"]),
                                  inner_seed=int(sc["plain_seed"]),
                                  centre="cold", proposal=proposal,
                                  cov_scale=cs,
                                  label="%s(S=%d,plainseed=%d)/GHouter(%d)"
                                  % (pref, int(sc["n"]), int(sc["plain_seed"]),
                                     int(nv))))
    specs.append(dict(kind="gh_prod", outer_kind="gh",
                      outer_n=int(cfg["production"]["n_v"]),
                      inner_kind="gh", inner_n=int(cfg["production"]["n_u"]),
                      inner_seed=0, centre="warm_prod", proposal="laplace",
                      cov_scale=1.0, label="GH(9,4)-warmprod"))
    return specs


def specs_mc_at_nv(cfg: dict, nv: int):
    """MC-inner estimator specs restricted to one outer GH order."""
    im = cfg["inner_mc"]
    out = []
    for seed in im["seeds"]:
        out.append(dict(kind="mc", outer_kind="gh", outer_n=int(nv),
                        inner_kind=im["kind"], inner_n=int(im["n"]),
                        inner_seed=int(seed), proposal="laplace", cov_scale=1.0,
                        label="MCinner%s(S=%d,seed=%d)/GHouter(%d)"
                        % (im["kind"], int(im["n"]), int(seed), int(nv))))
    if im.get("plain_seed") is not None:
        out.append(dict(kind="mc", outer_kind="gh", outer_n=int(nv),
                        inner_kind="mc", inner_n=int(im["n"]),
                        inner_seed=int(im["plain_seed"]), proposal="laplace",
                        cov_scale=1.0,
                        label="MCinner%s(S=%d,plainseed=%d)/GHouter(%d)"
                        % (im["kind"], int(im["n"]), int(im["plain_seed"]), int(nv))))
    return out


# ---------------------------------------------------------------------------
# evaluate one point (both saddle sources)
# ---------------------------------------------------------------------------
def eval_point(job: dict):
    t0 = time.time()
    cfg = job["cfg"]
    p = Params(m=cfg["model"]["m"], beta=cfg["model"]["beta"],
               lam=cfg["model"]["lam"], tau=cfg["model"]["tau"],
               alpha=job["alpha"], dF=job["dF"], delta=job["Delta"],
               n_v=int(cfg["production"]["n_v"]),
               n_u=int(cfg["production"]["n_u"]))
    tag = job["tag"]
    result = dict(tag=tag, alpha=job["alpha"], dF=job["dF"], Delta=job["Delta"],
                  point_id=job["point_id"], timings={})
    # --- saddle 1: production order (9,4), cold + multistart
    sol = cfg["solver"]
    s94 = solve_production(p, int(cfg["production"]["n_v"]),
                           int(cfg["production"]["n_u"]),
                           x0=job.get("x0"), tol=sol["tol"],
                           max_iter=sol["max_iter"])
    result["saddles"] = [s94]
    # --- saddle 2: higher order (16,8), warm-started from saddle 1
    if cfg.get("skip_higher"):
        s168 = dict(s94)
        s168["n_v"] = int(cfg["production"]["n_v"])
        s168["n_u"] = int(cfg["production"]["n_u"])
        s168["status"] = "skipped"
        result["saddles"] = [s94]
        specs = estimator_specs(cfg)
        rows = []
        for spec in specs:
            if spec["outer_n"] != int(cfg["production"]["n_v"]):
                continue
            r = dict(tag=tag, point_id=job["point_id"], alpha=job["alpha"],
                     dF=job["dF"], Delta=job["Delta"], saddle="gh94",
                     saddle_status=s94["status"], saddle_residual=s94["residual"],
                     M=s94["M"], q=s94["q"], Q=s94["Q"],
                     chi=p.delta ** 2 * (s94["q"] - s94["Q"]),
                     estimator=spec["label"], estimator_kind=spec["kind"],
                     outer_kind=spec["outer_kind"], outer_n=spec["outer_n"],
                     inner_kind=spec["inner_kind"], inner_n=spec["inner_n"],
                     inner_seed=int(spec.get("inner_seed", 0)), centre="cold")
            try:
                st = stats_at(p, s94["M"], s94["q"], s94["Q"], spec["outer_kind"],
                              spec["outer_n"], 0, spec["inner_kind"],
                              spec["inner_n"], int(spec.get("inner_seed", 0)),
                              centre="cold", w0=None,
                              chunk=int(cfg.get("chunk", 32)),
                              proposal=spec.get("proposal", "laplace"),
                              cov_scale=float(spec.get("cov_scale", 1.0)))
            except Exception as exc:
                st = dict(status=f"exception:{type(exc).__name__}:{exc}",
                          Mh=NAN, qh=NAN, Qh=NAN, A=NAN, KAT=NAN, lamAT=NAN,
                          termM=NAN, termQh=NAN, termQ=NAN)
            r.update(st)
            rows.append(r)
        result["rows"] = rows
        result["timings"] = dict(solve_s=float(time.time() - t0),
                                 estimate_s=0.0,
                                 total_s=float(time.time() - t0))
        result["saddles"] = [s94]
        return result
    s168 = solve_production(p, int(cfg["higher"]["n_v"]),
                            int(cfg["higher"]["n_u"]),
                            x0=(s94["M"], s94["q"], s94["Q"])
                            if np.all(np.isfinite([s94["M"], s94["q"], s94["Q"]])) else None,
                            tol=sol["tol"], max_iter=sol["max_iter"])
    result["saddles"].append(s168)
    t_solve = time.time() - t0

    specs = estimator_specs(cfg)
    rows = []
    t_est = time.time()
    for src_name, sadd in (("gh94", s94), ("gh168", s168)):
        M, q, Q = sadd["M"], sadd["q"], sadd["Q"]
        for spec in specs:
            for centre in (["cold"] if spec["kind"] != "gh_prod" else ["warm_prod"]):
                w0 = None
                if centre == "warm_prod":
                    w0 = sadd.get("w_star")
                    if spec["outer_n"] != int(cfg["production"]["n_v"]):
                        continue                    # w0 shape depends on n_v
                r = dict(tag=tag, point_id=job["point_id"],
                         alpha=job["alpha"], dF=job["dF"], Delta=job["Delta"],
                         saddle=src_name, saddle_status=sadd["status"],
                         saddle_residual=sadd["residual"],
                         M=M, q=q, Q=Q, chi=p.delta ** 2 * (q - Q) if q > Q else NAN,
                         estimator=spec["label"], estimator_kind=spec["kind"],
                         outer_kind=spec["outer_kind"], outer_n=spec["outer_n"],
                         inner_kind=spec["inner_kind"],
                         inner_n=spec["inner_n"],
                         inner_seed=int(spec.get("inner_seed", 0)),
                         centre=centre)
                try:
                    st = stats_at(p, M, q, Q, spec["outer_kind"], spec["outer_n"],
                                  0, spec["inner_kind"], spec["inner_n"],
                                  int(spec.get("inner_seed", 0)),
                                  centre=centre, w0=w0,
                                  chunk=int(cfg.get("chunk", 32)),
                                  proposal=spec.get("proposal", "laplace"),
                                  cov_scale=float(spec.get("cov_scale", 1.0)))
                except Exception as exc:            # a crash is data too
                    st = dict(status=f"exception:{type(exc).__name__}:{exc}",
                              Mh=NAN, qh=NAN, Qh=NAN, A=NAN, KAT=NAN,
                              lamAT=NAN, termM=NAN, termQh=NAN, termQ=NAN)
                r.update({k: v for k, v in st.items()
                          if k not in ("outer_seed", "inner_seed")})
                rows.append(r)
    # inner-quadrature-only comparison at the production continuation centre:
    # MC with the SAME warm-prod centre as the production GH(9,4) solution
    wp_specs = specs_mc_at_nv(cfg, int(cfg["production"]["n_v"]))
    dm = cfg.get("defensive_mc")
    if dm and dm.get("enabled", True) and int(cfg["production"]["n_v"]) in dm["outer_n_v"]:
        for seed in list(dm["seeds"]) + ([dm["plain_seed"]] if dm.get("plain_seed") is not None else []):
            wp_specs.append(dict(kind="mc_def", outer_kind="gh",
                                 outer_n=int(cfg["production"]["n_v"]),
                                 inner_kind=(dm["kind"] if seed in dm["seeds"] else "mc"),
                                 inner_n=int(dm["n"]), inner_seed=int(seed),
                                 proposal="laplace",
                                 cov_scale=float(dm["cov_scale"]),
                                 label="MCdef(c=%.2g,S=%d,seed=%d)/GHouter(%d)"
                                 % (float(dm["cov_scale"]), int(dm["n"]),
                                    int(seed), int(cfg["production"]["n_v"]))))
    for src_name, sadd in (("gh94", s94), ("gh168", s168)):
        if sadd.get("w_star") is None:
            continue
        if sadd["w_star"].shape[0] != int(cfg["production"]["n_v"]) ** 3:
            continue                                    # shape depends on n_v
        M, q, Q = sadd["M"], sadd["q"], sadd["Q"]
        for spec in wp_specs:
            r = dict(tag=tag, point_id=job["point_id"], alpha=job["alpha"],
                     dF=job["dF"], Delta=job["Delta"], saddle=src_name,
                     saddle_status=sadd["status"],
                     saddle_residual=sadd["residual"], M=M, q=q, Q=Q,
                     chi=p.delta ** 2 * (q - Q) if q > Q else NAN,
                     estimator="warmprod_" + spec["label"],
                     estimator_kind="mc_warmprod",
                     outer_kind=spec["outer_kind"], outer_n=spec["outer_n"],
                     inner_kind=spec["inner_kind"], inner_n=spec["inner_n"],
                     inner_seed=int(spec.get("inner_seed", 0)),
                     centre="warm_prod", proposal=spec.get("proposal", "laplace"),
                     cov_scale=float(spec.get("cov_scale", 1.0)))
            try:
                st = stats_at(p, M, q, Q, spec["outer_kind"], spec["outer_n"],
                              0, spec["inner_kind"], spec["inner_n"],
                              int(spec.get("inner_seed", 0)),
                              centre="warm_prod", w0=sadd["w_star"],
                              chunk=int(cfg.get("chunk", 32)),
                              proposal=spec.get("proposal", "laplace"),
                              cov_scale=float(spec.get("cov_scale", 1.0)))
            except Exception as exc:
                st = dict(status=f"exception:{type(exc).__name__}:{exc}",
                          Mh=NAN, qh=NAN, Qh=NAN, A=NAN, KAT=NAN, lamAT=NAN,
                          termM=NAN, termQh=NAN, termQ=NAN)
            r.update({k: v for k, v in st.items()
                      if k not in ("outer_seed", "inner_seed")})
            rows.append(r)
    # variance scaling at the reference point: same estimator, 4x the nodes
    vs_list = cfg.get("variance_scaling")
    if isinstance(vs_list, dict):
        vs_list = [vs_list]
    if vs_list and job.get("full_mc", False):
        sadd = s94
        M, q, Q = sadd["M"], sadd["q"], sadd["Q"]
        for vs in vs_list:
            if not vs.get("enabled", True):
                continue
            for seed in vs["seeds"]:
                r = dict(tag=tag, point_id=job["point_id"], alpha=job["alpha"],
                         dF=job["dF"], Delta=job["Delta"], saddle="gh94",
                         saddle_status=sadd["status"],
                         saddle_residual=sadd["residual"], M=M, q=q, Q=Q,
                         chi=p.delta ** 2 * (q - Q),
                         estimator="%s(S=%d,seed=%d)/GHouter(9)"
                         % (vs.get("label", "MC"), int(vs["n"]), int(seed)),
                         estimator_kind="mc_scaling",
                         outer_kind="gh", outer_n=int(cfg["production"]["n_v"]),
                         inner_kind=vs["kind"], inner_n=int(vs["n"]),
                         inner_seed=int(seed), centre="cold",
                         proposal=vs.get("proposal", "laplace"),
                         cov_scale=float(vs.get("cov_scale", 1.0)))
                try:
                    st = stats_at(p, M, q, Q, "gh",
                                  int(cfg["production"]["n_v"]), 0, vs["kind"],
                                  int(vs["n"]), int(seed), centre="cold",
                                  w0=None, chunk=int(cfg.get("chunk", 32)),
                                  proposal=vs.get("proposal", "laplace"),
                                  cov_scale=float(vs.get("cov_scale", 1.0)))
                except Exception as exc:
                    st = dict(status=f"exception:{type(exc).__name__}:{exc}",
                              Mh=NAN, qh=NAN, Qh=NAN, A=NAN, KAT=NAN, lamAT=NAN,
                              termM=NAN, termQh=NAN, termQ=NAN)
                r.update(st)
                rows.append(r)
    # full 6-D independent Monte Carlo (outer Sobol x inner Sobol) at saddle 1,
    # only for the reference-certification configuration
    fm = cfg.get("full_mc")
    if fm and fm.get("enabled") and job.get("full_mc", False):
        sadd = s94
        M, q, Q = sadd["M"], sadd["q"], sadd["Q"]
        seeds = fm["seeds"] + ([fm["plain_seed"]] if fm.get("plain_seed") is not None else [])
        for k, seed in enumerate(seeds):
            kind = "mc" if (fm.get("plain_seed") is not None and k == len(fm["seeds"])) else "sobol"
            r = dict(tag=tag, point_id=job["point_id"], alpha=job["alpha"],
                     dF=job["dF"], Delta=job["Delta"], saddle="gh94",
                     saddle_status=sadd["status"], saddle_residual=sadd["residual"],
                     M=M, q=q, Q=Q, chi=p.delta ** 2 * (q - Q),
                     estimator=f"FULL6D-{kind}(seed={seed})",
                     estimator_kind="full_mc",
                     outer_kind=kind, outer_n=int(fm["outer_n"]),
                     inner_kind=kind, inner_n=int(fm["inner_n"]),
                     inner_seed=int(seed), centre="cold")
            try:
                st = stats_at(p, M, q, Q, kind, int(fm["outer_n"]), int(seed),
                              kind, int(fm["inner_n"]), int(seed),
                              centre="cold", w0=None,
                              chunk=int(cfg.get("chunk", 32)),
                              proposal=fm.get("proposal", "laplace"),
                              cov_scale=float(fm.get("cov_scale", 1.0)))
            except Exception as exc:
                st = dict(status=f"exception:{type(exc).__name__}:{exc}",
                          Mh=NAN, qh=NAN, Qh=NAN, A=NAN, KAT=NAN, lamAT=NAN,
                          termM=NAN, termQh=NAN, termQ=NAN)
            r.update(st)
            rows.append(r)
    result["rows"] = rows
    result["timings"] = dict(solve_s=float(t_solve),
                             estimate_s=float(time.time() - t_est),
                             total_s=float(time.time() - t0))
    for s in result["saddles"]:
        s.pop("w_star", None)
    return result


# ---------------------------------------------------------------------------
# optional: finite-T fixed point re-solved with the frozen-MC inner average
# ---------------------------------------------------------------------------
class MCFixedPoint:
    """Damped/Anderson fixed-point map whose inner u-average is the frozen-node
    importance-sampled MC (outer rule: GH n_v, declared).  Deterministic."""

    def __init__(self, p: Params, outer_nv: int, inner_n: int, inner_seed: int,
                 chunk: int = 32, proposal: str = "laplace",
                 cov_scale: float = 1.0):
        self.p = p
        self.outer_nv = int(outer_nv)
        self.x, self.qw = load_nodes("sobol", int(inner_n), int(inner_seed))
        self.v, self.vw = load_nodes("gh", int(outer_nv), 0)
        self.chunk = int(chunk)
        self.proposal = proposal
        self.cov_scale = float(cov_scale)
        self.w_star = None
        self.n_eval = 0

    def stats(self, M, q, Q):
        p = self.p
        if not (np.all(np.isfinite([M, q, Q])) and q > Q >= -1e-12 and q > 0.0):
            return None
        chi = p.delta ** 2 * (q - Q)
        if chi <= 0.0:
            return None
        zbar = p.m * Y3[None, :] * M + p.delta * math.sqrt(max(Q, 0.0)) * self.v
        ag, ah, ago, diag = eval_inner(p, zbar, chi, self.x, self.qw,
                                       w0=self.w_star, chunk=self.chunk,
                                       proposal=self.proposal,
                                       cov_scale=self.cov_scale)
        self.n_eval += 1
        st = assemble(p, self.vw, ag, ah, ago)
        st.update(diag)
        return st

    def map(self, xvec):
        p = self.p
        st = self.stats(float(xvec[0]), float(xvec[1]), float(xvec[2]))
        if st is None or st["status"] != "ok":
            return None, st
        A = st["A"]
        if not (np.isfinite(A) and A > 1e-12):
            return None, st
        M_new = st["Mh"] / A
        Q_new = (st["Mh"] ** 2 - st["Qh"]) / A ** 2
        q_new = 1.0 / A + Q_new
        if not (np.isfinite(M_new) and np.isfinite(Q_new) and np.isfinite(q_new)):
            return None, st
        Q_new = min(max(Q_new, -1e-12), q_new - 1e-12)
        return np.array([M_new, q_new, Q_new]), st

    def solve(self, x0, tol=1e-7, max_iter=250, damping=0.5, anderson=5,
              verbose=False):
        x = np.array(x0, float)
        self.w_star = None
        DX, DR = [], []
        x_prev = r_prev = None
        res_prev = np.inf
        eta = damping
        st = {}
        residual = np.inf
        hist = []
        for it in range(max_iter):
            F, st = self.map(x)
            if F is None:
                return dict(status="failed", residual=res_prev, iterations=it,
                            M=NAN, q=NAN, Q=NAN, st=st, hist=hist)
            r = F - x
            residual = float(np.linalg.norm(r) / (1.0 + np.linalg.norm(x)))
            x_and = None
            if anderson and it > 0 and r_prev is not None:
                DX.append(x - x_prev)
                DR.append(r - r_prev)
                if len(DX) > anderson:
                    DX.pop(0)
                    DR.pop(0)
                Rmat = np.stack(DR, axis=1)
                Xmat = np.stack(DX, axis=1)
                try:
                    Qq, Rp = np.linalg.qr(Rmat)
                    if Rp.shape[1] and abs(Rp[-1, -1]) > 1e-12:
                        gamma = np.linalg.solve(Rp, Qq.T @ r)
                        cand = x + r - (Xmat + Rmat) @ gamma
                        if np.all(np.isfinite(cand)) and \
                                np.linalg.norm(cand - x) < 10.0 * (1.0 + np.linalg.norm(x)):
                            x_and = cand
                except np.linalg.LinAlgError:
                    x_and = None
            x_new = (1.0 - eta) * x + eta * x_and if x_and is not None else x + eta * r
            if not np.all(np.isfinite(x_new)):
                return dict(status="diverged", residual=res_prev, iterations=it,
                            M=NAN, q=NAN, Q=NAN, st=st, hist=hist)
            eta = max(0.1, eta * 0.6) if residual > res_prev else min(damping, eta * 1.02)
            x_prev, r_prev, res_prev = x.copy(), r.copy(), residual
            x = x_new
            if x[1] <= x[2]:
                x[1] = x[2] + 1e-12
            hist.append((it, residual, float(x[0]), float(x[1]), float(x[2])))
            if verbose and it % 10 == 0:
                print(f"  [mc-fp] it={it:4d} res={residual:.3e} "
                      f"M={x[0]:.6f} q={x[1]:.6f} Q={x[2]:.6f}", flush=True)
            if residual < tol:
                return dict(status="converged", residual=residual,
                            iterations=it + 1, M=float(x[0]), q=float(x[1]),
                            Q=float(x[2]), st=st, hist=hist)
        return dict(status="max_iter", residual=residual, iterations=max_iter,
                    M=float(x[0]), q=float(x[1]), Q=float(x[2]), st=st, hist=hist)


def run_fixed_point(job: dict):
    cfg = job["cfg"]
    p = Params(m=cfg["model"]["m"], beta=cfg["model"]["beta"],
               lam=cfg["model"]["lam"], tau=cfg["model"]["tau"],
               alpha=job["alpha"], dF=job["dF"], delta=job["Delta"])
    fp = cfg["fixed_point_mc"]
    t0 = time.time()
    # start from the matched-GH (16,8) saddle if available in the job, else cold
    x0 = job.get("x0") or tuple(ft.DEFAULT_X0)
    mc = MCFixedPoint(p, int(fp["outer_n_v"]), int(fp["inner_n"]),
                      int(fp["inner_seed"]), chunk=int(cfg.get("chunk", 32)),
                      proposal=fp.get("proposal", "laplace"),
                      cov_scale=float(fp.get("cov_scale", 1.0)))
    out = mc.solve(np.array(x0, float), tol=float(fp["tol"]),
                   max_iter=int(fp["max_iter"]), damping=0.5, anderson=5,
                   verbose=job.get("verbose", False))
    st = out.get("st") or {}
    row = dict(alpha=job["alpha"], dF=job["dF"], Delta=job["Delta"],
               tag=job["tag"], seed=int(fp["inner_seed"]),
               outer_n_v=int(fp["outer_n_v"]), inner_n=int(fp["inner_n"]),
               status=out["status"], residual=float(out["residual"]),
               iterations=int(out["iterations"]),
               proposal=fp.get("proposal", "laplace"),
               cov_scale=float(fp.get("cov_scale", 1.0)),
               M=out["M"], q=out["q"], Q=out["Q"],
               Mh=st.get("Mh", NAN), qh=st.get("qh", NAN), Qh=st.get("Qh", NAN),
               A=st.get("A", NAN), KAT=st.get("KAT", NAN),
               lamAT=st.get("lamAT", NAN), termM=st.get("termM", NAN),
               termQh=st.get("termQh", NAN), termQ=st.get("termQ", NAN),
               ess_min=st.get("ess_min", NAN), ess_med=st.get("ess_med", NAN),
               kkt_res=st.get("kkt_res", NAN), n_eval=int(mc.n_eval),
               wall_s=float(time.time() - t0))
    return row


# ---------------------------------------------------------------------------
# main driver
# ---------------------------------------------------------------------------
def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None):
    if not rows:
        path.write_text("")
        return
    if fields is None:
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        fields = keys
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


EST_FIELDS = ["tag", "point_id", "alpha", "dF", "Delta", "saddle",
              "saddle_status", "saddle_residual", "M", "q", "Q", "chi",
              "estimator", "estimator_kind", "outer_kind", "outer_n",
              "inner_kind", "inner_n", "inner_seed", "centre", "proposal",
              "cov_scale", "status",
              "Mh", "qh", "Qh", "A", "KAT", "lamAT", "termM", "termQh",
              "termQ", "ess_min", "ess_med", "ess_frac", "wmax_max",
              "n_bad", "kkt_res", "n_inner", "w_star_norm_max"]

SADDLE_FIELDS = ["tag", "point_id", "alpha", "dF", "Delta", "n_v", "n_u",
                 "status", "residual", "iterations", "start", "flipped",
                 "M", "q", "Q", "Mh", "qh", "Qh", "A", "KAT", "lamAT",
                 "termM", "termQh", "termQ", "kappa", "accuracy",
                 "Dminus2", "Dplus2", "prod_Mh", "prod_qh", "prod_Qh",
                 "prod_A", "prod_KAT", "prod_lamAT", "prod_termM",
                 "prod_termQh", "prod_termQ", "prod_residual", "wall_s"]


# ---------------------------------------------------------------------------
# proposal-scale (covariance-inflation) plateau diagnostic
# ---------------------------------------------------------------------------
def run_plateau_point(job: dict):
    """For one (point, saddle) re-run the frozen-node IS-MC inner average at a
    ladder of proposal covariances.  A converged estimator is flat in c; a
    growing c-plateau means the single-Gaussian proposal has not captured the
    target measure (heavy tail / missed modes)."""
    cfg = job["cfg"]
    pl = cfg["plateau"]
    t0 = time.time()
    p = Params(m=cfg["model"]["m"], beta=cfg["model"]["beta"],
               lam=cfg["model"]["lam"], tau=cfg["model"]["tau"],
               alpha=job["alpha"], dF=job["dF"], delta=job["Delta"])
    M, q, Q = job["M"], job["q"], job["Q"]
    out = []
    for cs in pl["cov_scales"]:
        vals = []
        for seed in pl["seeds"]:
            st = stats_at(p, M, q, Q, "gh", int(pl["outer_n_v"]), 0,
                          pl["kind"], int(pl["n"]), int(seed), centre="cold",
                          w0=None, chunk=int(cfg.get("chunk", 32)),
                          proposal=pl.get("proposal", "laplace"),
                          cov_scale=float(cs))
            vals.append(st)
            out.append(dict(point_id=job["point_id"], saddle=job["saddle"],
                            alpha=job["alpha"], dF=job["dF"],
                            Delta=job["Delta"], M=M, q=q, Q=Q,
                            cov_scale=float(cs), proposal=pl.get("proposal", "laplace"),
                            kind=pl["kind"], n=int(pl["n"]), seed=int(seed),
                            status=st["status"], A=st["A"], KAT=st["KAT"],
                            lamAT=st["lamAT"], termM=st["termM"],
                            termQh=st["termQh"], termQ=st["termQ"],
                            ess_min=st["ess_min"], ess_med=st["ess_med"],
                            wmax_max=st["wmax_max"], kkt_res=st["kkt_res"]))
    # per-c mean/sd over the node sets
    summ = {}
    for r in out:
        summ.setdefault(r["cov_scale"], []).append(r)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(_HERE.parents[1] / "config"
                                            / "finiteT_indep.json"))
    ap.add_argument("--mode", default="all",
                    choices=["ref", "grid", "fixed", "all", "smoke", "plateau"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-fixed", action="store_true",
                    help="skip the optional frozen-MC fixed point in mode all")
    args = ap.parse_args(argv)

    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text())
    tag = args.tag or cfg["out_tag"]
    mode = args.mode
    if mode == "smoke":
        # fast crash test: tiny node sets, no optional extras, separate tag
        import copy as _copy
        cfg = _copy.deepcopy(cfg)
        cfg["inner_mc"].update(n=512, seeds=[101], outer_n_v=[9])
        cfg["defensive_mc"].update(n=512, seeds=[101], outer_n_v=[9])
        del cfg["defensive_mc"]["plain_seed"]
        cfg["direct_mc"].update(n=512, seeds=[101], outer_n_v=[9])
        del cfg["direct_mc"]["plain_seed"]
        cfg["inner_mc"].pop("plain_seed", None)
        cfg["full_mc"]["enabled"] = False
        for _vs in cfg["variance_scaling"]:
            _vs["enabled"] = False
        cfg["fixed_point_mc"]["enabled"] = False
        cfg["solver"]["max_iter"] = 60
        cfg["skip_higher"] = True
        tag = (args.tag or cfg["out_tag"]) + "_smoke"
    outdir = DATA_ROOT / tag
    outdir.mkdir(parents=True, exist_ok=True)
    points = []
    if mode in ("ref", "all", "smoke"):
        rp = cfg["reference_point"]
        points.append(dict(alpha=rp["alpha"], dF=rp["dF"], Delta=rp["Delta"],
                           point_id="ref_" + rp.get("label", "point"),
                           full_mc=True))
    if mode in ("grid", "all"):
        for i, pt in enumerate(cfg["points"]):
            points.append(dict(alpha=float(pt[0]), dF=float(pt[1]),
                               Delta=float(pt[2]),
                               point_id=f"g{i:02d}_a{pt[0]}_dF{pt[1]}_D{pt[2]}"))
    if args.limit:
        points = points[:args.limit]
    t_start = time.time()
    print(f"[e1-c1] mode={mode} workers={args.workers} tag={tag} "
          f"points={len(points)} host={socket.gethostname()}", flush=True)

    if mode == "plateau":
        # reproducible proposal-scale diagnostic: read the frozen saddles of an
        # existing estimates.csv (read-only) and re-run the inner MC at a
        # covariance ladder.  Writes plateau.csv + plateau.json to <tag>/.
        pl = cfg["plateau"]
        src = DATA_ROOT / pl["source_tag"] / "estimates.csv"
        rows = list(csv.DictReader(open(src)))
        jobs = []
        for pid in pl["points"]:
            rr = [r for r in rows if r["point_id"] == pid
                  and r["saddle"] == pl.get("saddle", "gh94")
                  and r["estimator_kind"] == "gh" and r["status"] == "ok"]
            if not rr:
                print(f"[e1-c1] plateau: no saddle for {pid}", flush=True)
                continue
            r0 = rr[0]
            jobs.append(dict(cfg=cfg, tag=tag, point_id=pid,
                             alpha=float(r0["alpha"]), dF=float(r0["dF"]),
                             Delta=float(r0["Delta"]), saddle=pl.get("saddle", "gh94"),
                             M=float(r0["M"]), q=float(r0["q"]), Q=float(r0["Q"])))
        t_start = time.time()
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            res = list(ex.map(run_plateau_point, jobs))
        prows = [r for rr in res for r in rr]
        write_csv(outdir / "plateau.csv", prows)
        import numpy as _np
        run = dict(work_package="E1_quadrature_convergence", item="R1-M5(a) / C1 plateau",
                   script=str(_HERE.relative_to(ROOT)), script_sha256=sha256(_HERE),
                   config=str(cfg_path.relative_to(ROOT)), config_sha256=sha256(cfg_path),
                   config_body=cfg, mode="plateau", tag=tag,
                   command=" ".join([sys.executable] + sys.argv),
                   host=socket.gethostname(), platform=platform.platform(),
                   python=sys.version, numpy=_np.__version__,
                   cwd=os.getcwd(), start_time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   wall_s=float(time.time() - t_start), n_rows=len(prows),
                   source_tag=pl["source_tag"], outdir=str(outdir.relative_to(ROOT)))
        (outdir / "run.json").write_text(json.dumps(run, indent=2, default=str))
        (outdir / "README.md").write_text(
            "# plateau diagnostic\n\nProposal-covariance ladder for the frozen-node "
            "IS-MC inner average, produced from the frozen saddles recorded in "
            "`" + pl["source_tag"] + "/estimates.csv` (read-only).\n")
        print(f"[e1-c1] plateau wrote {outdir.relative_to(ROOT)} "
              f"({len(prows)} rows, {time.time()-t_start:.1f}s)", flush=True)
        return 0
    jobs = [dict(cfg=cfg, tag=tag, **pt) for pt in points]
    results = []
    if args.workers <= 1:
        for j in jobs:
            results.append(eval_point(j))
            print(f"[e1-c1] done {results[-1]['point_id']} "
                  f"{results[-1]['timings']['total_s']:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(eval_point, j): j for j in jobs}
            for k, fut in enumerate(as_completed(futs), 1):
                results.append(fut.result())
                print(f"[e1-c1] {k}/{len(jobs)} done "
                      f"{results[-1]['point_id']} "
                      f"{results[-1]['timings']['total_s']:.1f}s", flush=True)

    est_rows = [r for res in results for r in res["rows"]]
    sad_rows = [dict(r, tag=tag, point_id=res["point_id"],
                     alpha=res["alpha"], dF=res["dF"], Delta=res["Delta"])
                for res in results for r in res["saddles"]]
    # deterministic order
    est_rows.sort(key=lambda r: (r["point_id"], r["saddle"], r["estimator"]))
    if mode != "fixed":
        write_csv(outdir / "estimates.csv", est_rows, EST_FIELDS)
        write_csv(outdir / "saddles.csv", sad_rows, SADDLE_FIELDS)

    # optional fixed-point re-solve
    fp_rows = []
    if (mode in ("fixed", "all") and not args.no_fixed
            and cfg.get("fixed_point_mc", {}).get("enabled")):
        fpts = cfg["fixed_point_mc"].get("points", [])
        if mode == "fixed":
            fpts = fpts[:3]
        fjobs = []
        for i, pt in enumerate(fpts):
            fjobs.append(dict(cfg=cfg, tag=tag, alpha=float(pt[0]),
                              dF=float(pt[1]), Delta=float(pt[2]),
                              x0=tuple(pt[3]) if len(pt) > 3 else None,
                              verbose=(i == 0)))
        if args.workers <= 1:
            fp_rows = [run_fixed_point(j) for j in fjobs]
        else:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(fjobs))) as ex:
                fp_rows = list(ex.map(run_fixed_point, fjobs))
        write_csv(outdir / "fixed_point_mc.csv", fp_rows)

    # run.json
    import numpy as _np
    import scipy as _sp
    try:
        import scipy.stats  # noqa: F401
        scipy_v = _sp.__version__
    except Exception:
        scipy_v = "unknown"
    run = dict(
        work_package="E1_quadrature_convergence", item="R1-M5(a) / C1",
        script=str(_HERE.relative_to(ROOT)),
        script_sha256=sha256(_HERE),
        config=str(cfg_path.relative_to(ROOT)),
        config_sha256=sha256(cfg_path),
        config_body=cfg,
        mode=mode, tag=tag,
        command=" ".join([sys.executable] + sys.argv),
        host=socket.gethostname(),
        platform=platform.platform(),
        python=sys.version,
        numpy=_np.__version__, scipy=scipy_v,
        cwd=os.getcwd(),
        env_threads={k: os.environ.get(k) for k in
                     ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                      "MKL_NUM_THREADS")},
        start_time=time.strftime("%Y-%m-%dT%H:%M:%S"),
        wall_s=float(time.time() - t_start),
        n_points=len(points),
        n_estimates=len(est_rows),
        n_saddles=len(sad_rows),
        outdir=str(outdir.relative_to(ROOT)),
        notes=cfg.get("description", ""),
    )
    (outdir / "run.json").write_text(json.dumps(run, indent=2, default=str))
    readme = (f"# {tag}\n\nGenerated by `code/E1_quadrature_convergence/scripts/"
              f"e1_finiteT_indep.py --mode {mode}` (host `{run['host']}`).\n\n"
              f"Config: `{run['config']}` (sha256 `{run['config_sha256'][:16]}`).\n\n"
              f"- `estimates.csv`: long table of every frozen-saddle estimator "
              f"({len(est_rows)} rows).\n"
              f"- `saddles.csv`: saddle solve diagnostics ({len(sad_rows)} rows).\n"
              f"- `run.json`: config, seeds, versions, script hash, wall time.\n"
              + (f"- `fixed_point_mc.csv`: frozen-MC fixed point "
                 f"({len(fp_rows)} rows).\n" if fp_rows else ""))
    (outdir / "README.md").write_text(readme)
    print(f"[e1-c1] wrote {outdir.relative_to(ROOT)} "
          f"({len(est_rows)} estimates, {len(sad_rows)} saddles, "
          f"{time.time()-t_start:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
