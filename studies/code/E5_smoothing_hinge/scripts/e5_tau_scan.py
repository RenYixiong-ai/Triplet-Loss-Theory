"""e5_tau_scan.py -- E5 (R2-Q8 / R2-Q3) zero-temperature tau scan and exact hinge.

Three production modes, all driven by config/tau_scan_v1.json:

  tau_scan : zero-T (beta -> inf) RS saddle at FIXED tau for every tau in
             tau_grid on the manuscript grid (alpha=0.3, Delta in {0.3,0.6},
             dF in {0,0.1,0.5,1,2,4,4.5}).  tau=0.25 rows are anchored to the
             E2 zero-T values (comparison_recomputed.csv); the other tau rows
             are seeded by tau-continuation.  Node-level g diagnostics
             (P(g>0), mean sigmoid(g/tau), P(|g|<=tau)) are recorded at the
             converged saddle (E5-7).

  exact     : exact-hinge (tau = 0) RS saddle via env_impl="exact" (the
             three-branch ReLU envelope ported in common/zt_exact.py) at the
             representative points of the config.  (Delta, dF=0) points are
             NOT solved: the tau=0 problem there has the zero-weight global
             minimizer (E5-4 lemmas) and the RS saddle degenerates at q -> 0.

  certify   : independent-node-set re-solves at (point, tau) pairs for the
             small-tau quadrature certification (E5-6).

Usage
-----
  # tau scan, one shard over the (Delta, dF) points
  python scripts/e5_tau_scan.py --mode tau_scan --tag 2026-11-19_main --shard 0 12
  # exact hinge, one shard over the exact points
  python scripts/e5_tau_scan.py --mode exact --tag 2026-11-19_exact --shard 0 6
  # small-tau certification, one shard over the (point, tau) pairs
  python scripts/e5_tau_scan.py --mode certify --tag 2026-11-19_certify --shard 0 6
  # merge shards of a tag
  python scripts/e5_tau_scan.py --mode merge --tag 2026-11-19_main

Shards are independent OS processes; each writes <tag>_shardKofN.csv.
Nothing is overwritten: an existing output aborts unless --force.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
import traceback

import numpy as np

import e5_io as IO

sys.path.insert(0, IO.COMMON)
from zt_core import ZeroTSolver, zeroT_observables, g_of, sigmoid_stable  # noqa: E402
from zt_quad import make_nodes                                             # noqa: E402

BETA_REF = 20.0

# CLI overrides for hard-point rescue runs (set from main())
_ITER_CAP = None      # production solve max_iter override
_PRE_ITER_CAP = None  # accelerator pre-solve max_iter override
_POLISH_FEV = None    # root-polish maxfev override

FIELDS = [
    "stage", "alpha", "Delta", "dF", "tau", "quad_kind", "quad_n", "quad_seed",
    "init_id", "init_label", "x0_M", "x0_q", "x0_chi",
    "M", "q", "chi", "kappa", "Acc", "mu", "nu", "Dm2", "Dp2", "e0",
    "P_g_pos", "mean_sig", "P_absg_le_tau", "dF0_bound_ratio",
    "n_fail", "fail_mass", "n_fallback",
    "flag_frac_sat", "flag_frac_int", "flag_frac_bnd", "kkt_max", "n_cand_mean",
    "anchor_ok", "anchor_dM", "anchor_dq", "anchor_dAcc",
    "residual", "converged", "status", "n_iter", "wall_s", "branch",
]

# ---------------------------------------------------------------------------
# beta = 20 reference (initial states only) and E2 zero-T anchors
# ---------------------------------------------------------------------------
_REF = {}
_ANCH = {}


def _key(alpha, delta, dF):
    return (round(float(alpha), 4), round(float(delta), 4), round(float(dF), 4))


def _f_or_nan(x):
    try:
        v = float(x)
        return v if v == v else np.nan
    except Exception:
        return np.nan


def load_reference(cfg):
    """beta=20 scan rows used ONLY for the mapped continuation start."""
    ref = {}
    src = []
    p = IO.repo_path(*cfg["reuse"]["beta20_alpha03"].split("/"))
    if os.path.exists(p):
        d = np.load(p, allow_pickle=True)
        alpha = 0.3
        D = np.asarray(d["Delta"], dtype=float).ravel()
        F = np.asarray(d["dF"], dtype=float).ravel()
        M_, Q_, q_, cv = (np.asarray(d[k], dtype=float) for k in ("M", "Q", "q", "converged"))
        for i in range(len(D)):
            for j in range(len(F)):
                ref[_key(alpha, D[i], F[j])] = dict(
                    M=float(M_[i, j]), Q=float(Q_[i, j]), q=float(q_[i, j]),
                    converged=int(cv[i, j]))
        src.append(IO.rel(p))
    p2 = IO.repo_path(*cfg["reuse"]["theory_lines_csv"].split("/"))
    if os.path.exists(p2):
        _, rows = IO.read_csv(p2)
        for r in rows:
            if r.get("converged") not in ("1", "1.0", "True", "true"):
                continue
            try:
                ref[_key(r["alpha"], r["Delta"], r["dF"])] = dict(
                    M=float(r["M"]), Q=float(r["Q"]), q=float(r["q"]), converged=1)
            except Exception:
                continue
        src.append(IO.rel(p2))
    return ref, src


def load_anchors(cfg):
    """E2 zero-T tau=0.25 anchors: key -> (M_inf, q_inf, Acc_inf, src_tag).

    src_tag is "E2" for rows solved by the E2 production grid on the same
    frozen node set (strict 1e-6 check applies) and "legacy" for rows taken
    from the pre-existing comparison table (different node set: only the
    difference is recorded, no FAIL -- the legacy value is a reference, not
    the frozen-map fixed point).
    """
    anch = {}
    p = IO.repo_path(*cfg["anchors"]["source"].split("/"))
    if not os.path.exists(p):
        return anch, [IO.rel(p) + " (MISSING)"]
    cols = cfg["anchors"]["columns"]
    _, rows = IO.read_csv(p)
    for r in rows:
        try:
            k = _key(float(r["alpha"]), r["Delta"], r["dF"])
            src = str(r.get("source", ""))
            tag = "E2" if src.startswith("E2") else "legacy"
            anch[k] = (float(r[cols["M"]]), float(r[cols["q"]]),
                       float(r[cols["Acc"]]), tag)
        except Exception:
            continue
    return anch, [IO.rel(p)]


def initial_states(alpha, delta, dF, seed=None):
    """Generic initial states + beta20_mapped + optional continuation seed."""
    out = []
    if seed is not None:
        out.append(("tau_cont", tuple(float(v) for v in seed)))
    r = _REF.get(_key(alpha, delta, dF))
    if r is not None and r["converged"]:
        chi20 = BETA_REF * (r["Q"] - r["q"])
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


def make_solver(alpha, delta, dF, tau, quad, cfg, env_impl):
    v, w = make_nodes(quad["kind"], int(quad["n"]), int(quad["seed"]))
    inner = cfg["solver"]["inner"]
    if env_impl == "exact":
        env_kw = dict(max_newton=int(inner["max_newton"]), tol_kkt=1e-8)
    else:
        env_kw = dict(n_random=int(inner["n_random"]),
                      max_newton=int(inner["max_newton"]),
                      res_tol=float(inner["res_tol"]),
                      curv_tol=float(inner["curv_tol"]))
    solver = ZeroTSolver(m=float(cfg["fixed"]["m"]), delta=delta, alpha=alpha,
                         dF=dF, lam=float(cfg["fixed"]["lambda"]), tau=tau,
                         v=v, w=w, env_impl=env_impl,
                         env_seed=int(inner["env_seed"]),
                         env_kw=env_kw)
    return solver


def g_diagnostics(solver, tau, w):
    """Node-level g diagnostics at the final saddle (E5-7)."""
    env = solver.last_env
    if env is None or not np.all(np.isfinite(env.get("zstar", np.nan))):
        return dict(P_g_pos=np.nan, mean_sig=np.nan, P_absg_le_tau=np.nan)
    g = g_of(env["zstar"], solver.dF)
    if tau > 0:
        sig = sigmoid_stable(g, tau)
        return dict(P_g_pos=float(np.sum(w[g > 0])),
                    mean_sig=float(np.sum(w * sig)),
                    P_absg_le_tau=float(np.sum(w[np.abs(g) <= tau])))
    return dict(P_g_pos=float(np.sum(w[g > 0])),
                mean_sig=np.nan,
                P_absg_le_tau=float(np.sum(w[np.abs(g) <= 1e-9])))


def dF0_bound_ratio(alpha, dF, tau, q, cfg):
    if dF > 1e-12 or tau <= 0 or q <= 0:
        return np.nan
    bound = 2.0 * alpha * tau * math.log(2.0) / float(cfg["fixed"]["lambda"])
    return float(q / bound)


def root_polish(solver, x0, tol=1e-8, maxfev=80):
    """scipy root polish of F(x)-x=0 (frozen-node map is deterministic).

    The fixed-point iteration contracts ~10%/iteration at small tau, so a
    superlinear polish saves 100+ map evaluations on hard points.  Invalid
    map states (NaN) are mapped to a large finite residual so the hybrid
    solver steers away from them; the returned point is a SEED ONLY and is
    re-gated by the standard solve() below.
    """
    from scipy.optimize import root as scipy_root
    def fun(x):
        try:
            F, _ = solver.saddle_map(np.asarray(x, dtype=float))
        except Exception:
            return np.full(3, 1e3)
        if not np.all(np.isfinite(F)):
            return np.full(3, 1e3)
        return F - x
    try:
        res = scipy_root(fun, np.asarray(x0, dtype=float), method="hybr",
                         options=dict(maxfev=int(maxfev)))
        if res.success and np.all(np.isfinite(res.x)):
            return list(map(float, res.x))
    except Exception:
        pass
    return None


def solve_one(alpha, delta, dF, tau, quad, cfg, stage, inits, env_impl="fast",
              anchor=None, pre_quad=None, seed_label="tau_cont"):
    t0 = time.time()
    outer = cfg["solver"]
    solver = make_solver(alpha, delta, dF, tau, quad, cfg, env_impl)
    rows = []
    for i, (lbl, x0) in enumerate(inits):
        use_x0 = list(x0)
        # accelerator: coarse pre-solve on the small node set, then production
        # polish.  Only for tau-continuation seeds at tau < 0.25 (measured:
        # the tau=0.1/0.05/0.02 maps contract ~10%/iteration on the production
        # set, so a good seed saves 100+ evaluations).  The coarse solution is
        # a SEED ONLY; the production gate below is the authority.
        if (pre_quad is not None and lbl == seed_label and tau > 0 and tau < 0.25
                and np.all(np.isfinite(x0))):
            try:
                pre_solver = make_solver(alpha, delta, dF, tau, pre_quad, cfg,
                                         env_impl)
                pre = pre_solver.solve(x0=use_x0, tol=1e-8,
                                       max_iter=(_PRE_ITER_CAP or 60),
                                       damping=float(outer["damping"]),
                                       anderson=int(outer["anderson"]),
                                       anderson_from=float(outer["anderson_from"]),
                                       eta_floor=float(outer["eta_floor"]))
                px = list(pre["x"])
                if pre["obs"].get("physical") and np.all(np.isfinite(px)):
                    pz = root_polish(pre_solver, px, tol=1e-8, maxfev=60)
                    if pz is not None and pz[2] > 0.0:
                        px = pz
                    if px[2] > 0.0:
                        use_x0 = px
            except Exception:
                pass
        try:
            rec = solver.solve(x0=use_x0, tol=float(outer["tol"]),
                               max_iter=(_ITER_CAP or int(outer["max_iter"])),
                               damping=float(outer["damping"]),
                               anderson=int(outer["anderson"]),
                               anderson_from=float(outer["anderson_from"]),
                               eta_floor=float(outer["eta_floor"]))
        except Exception as exc:
            rec = dict(x=(np.nan,) * 3, converged=False, residual=np.inf,
                       n_iter=0, obs=dict(status="EXC:%s" % str(exc)[:100],
                                          n_fail=np.nan, fail_mass=np.nan,
                                          n_fallback=np.nan, wall_s=time.time() - t0))
        # root-polish rescue: only when the plain iteration stalled but left a
        # finite, physical state (the polished point is then re-gated below).
        if not rec["converged"] and np.all(np.isfinite(rec["x"])):
            try:
                pz = root_polish(solver, rec["x"], tol=1e-8,
                                 maxfev=(_POLISH_FEV or 80))
                if pz is not None and pz[2] > 0.0:
                    rec = solver.solve(x0=pz, tol=float(outer["tol"]),
                                       max_iter=(_ITER_CAP or int(outer["max_iter"])),
                                       damping=float(outer["damping"]),
                                       anderson=int(outer["anderson"]),
                                       anderson_from=float(outer["anderson_from"]),
                                       eta_floor=float(outer["eta_floor"]))
            except Exception:
                pass
        obs = rec.get("obs") or {}
        M, q, chi = rec["x"]
        o = zeroT_observables(M, q, m=float(cfg["fixed"]["m"]), delta=delta)
        branch = "undetermined"
        if np.all(np.isfinite([M, q, chi])) and chi > 0:
            branch = "trivial" if abs(M) < 1e-4 else "nontrivial"
        gd = g_diagnostics(solver, tau, solver.w)
        e0 = np.nan
        if np.isfinite(o["kappa"]) and "ell_mean" in obs and obs["ell_mean"] == obs["ell_mean"]:
            e0 = alpha * obs["ell_mean"] + 0.5 * float(cfg["fixed"]["lambda"]) * q \
                - 0.5 * (q - M * M) / chi
        env = solver.last_env or {}
        anc_ok = ""
        adM = adq = adA = np.nan
        if anchor is not None and rec["converged"]:
            aM, aq, aA, atag = anchor
            adM = M - aM
            adq = q - aq
            adA = o["Acc"] - aA
            if atag == "E2":
                tol = float(cfg["anchors"]["tolerance"])
                anc_ok = "PASS" if (abs(adM) <= tol and abs(adq) <= tol
                                    and abs(adA) <= tol) else "FAIL"
            else:
                anc_ok = "legacy_ref"  # different node set: diff recorded, no gate
        rows.append(dict(
            stage=stage, alpha=alpha, Delta=delta, dF=dF, tau=tau,
            quad_kind=quad["kind"], quad_n=quad["n"], quad_seed=quad["seed"],
            init_id=i, init_label=lbl, x0_M=x0[0], x0_q=x0[1], x0_chi=x0[2],
            M=M, q=q, chi=chi, kappa=o["kappa"], Acc=o["Acc"], mu=o["mu"],
            nu=o["nu"], Dm2=o["Dm2"], Dp2=o["Dp2"], e0=e0,
            P_g_pos=gd["P_g_pos"], mean_sig=gd["mean_sig"],
            P_absg_le_tau=gd["P_absg_le_tau"],
            dF0_bound_ratio=dF0_bound_ratio(alpha, dF, tau, q, cfg),
            n_fail=obs.get("n_fail", np.nan), fail_mass=obs.get("fail_mass", np.nan),
            n_fallback=obs.get("n_fallback", np.nan),
            flag_frac_sat=_frac(env, "flag", 0, solver.w),
            flag_frac_int=_frac(env, "flag", 1, solver.w),
            flag_frac_bnd=_frac(env, "flag", 2, solver.w),
            kkt_max=_max_finite(env.get("kkt_res")),
            n_cand_mean=_mean_finite(env.get("n_cand")),
            anchor_ok=anc_ok, anchor_dM=adM, anchor_dq=adq, anchor_dAcc=adA,
            residual=rec["residual"], converged=int(rec["converged"]),
            status=obs.get("status", "unknown"), n_iter=rec.get("n_iter", np.nan),
            wall_s=time.time() - t0, branch=branch))
        if rec["converged"]:
            break
    return rows


def _frac(env, key, value, w):
    a = env.get(key)
    if a is None or not np.all(np.isfinite(a)):
        return np.nan
    return float(np.sum(w[np.asarray(a) == value]))


def _max_finite(a):
    if a is None:
        return np.nan
    a = np.asarray(a, dtype=float)
    fin = a[np.isfinite(a)]
    return float(np.max(fin)) if fin.size else np.nan


def _mean_finite(a):
    if a is None:
        return np.nan
    a = np.asarray(a, dtype=float)
    fin = a[np.isfinite(a)]
    return float(np.mean(fin)) if fin.size else np.nan


# ---------------------------------------------------------------------------
# job construction per mode
# ---------------------------------------------------------------------------
def jobs_tau_scan(cfg):
    g = cfg["grids"]["tau_scan"]
    alpha = float(g["alpha"])
    taus = list(cfg["tau_grid"])
    return [(alpha, float(D), float(f), taus) for D in g["Delta"] for f in g["dF"]]


def jobs_exact(cfg):
    g = cfg["grids"]["exact_hinge"]
    alpha = float(g["alpha"])
    return [(alpha, float(d), float(f)) for (d, f) in g["points"]]


def jobs_certify(cfg):
    g = cfg["grids"]["certify"]
    out = []
    for (d, f, a) in g["points"]:
        for tau in g["taus"]:
            out.append((float(a), float(d), float(f), float(tau)))
    return out


def load_scan_seeds(tag, cfg):
    """Converged production tau_scan solutions as certify seeds, keyed by
    (alpha, Delta, dF, tau).  Empty if the scan has not been merged yet."""
    out = {}
    p = IO.data_path(cfg.get("certify_seed_tag", "") + ".csv")
    if not os.path.exists(p):
        return out
    _, rows = IO.read_csv(p)
    alpha = float(cfg["fixed"]["alpha"])
    for r in rows:
        try:
            if r.get("converged") != "1":
                continue
            k = (round(alpha, 4), round(float(r["Delta"]), 4),
                 round(float(r["dF"]), 4), round(float(r["tau"]), 4))
            out[k] = (float(r["M"]), float(r["q"]), float(r["chi"]))
        except Exception:
            continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["tau_scan", "exact", "certify", "merge"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", default="tau_scan_v1.json")
    ap.add_argument("--shard", nargs=2, type=int, default=None, metavar=("K", "N"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--inits", type=int, default=3,
                    help="max initial states tried per (point, tau)")
    ap.add_argument("--max-iter", type=int, default=None,
                    help="override production solve max_iter (hard-point rescue)")
    ap.add_argument("--pre-iter", type=int, default=None,
                    help="override accelerator pre-solve max_iter")
    ap.add_argument("--polish-fev", type=int, default=None,
                    help="override root-polish maxfev")
    args = ap.parse_args()

    global _ITER_CAP, _PRE_ITER_CAP, _POLISH_FEV
    _ITER_CAP, _PRE_ITER_CAP, _POLISH_FEV = args.max_iter, args.pre_iter, args.polish_fev

    cfg = IO.load_config(args.config)
    if args.mode == "merge":
        return merge(args.tag, cfg)

    global _REF, _ANCH
    _REF, ref_src = load_reference(cfg)
    _ANCH, anch_src = load_anchors(cfg)

    if args.mode == "tau_scan":
        jobs = jobs_tau_scan(cfg)
    elif args.mode == "exact":
        jobs = jobs_exact(cfg)
    else:
        jobs = jobs_certify(cfg)

    if args.shard:
        k, n = args.shard
        jobs = [j for i, j in enumerate(jobs) if i % n == k]
        print("[e5] shard %d/%d -> %d jobs" % (k, n, len(jobs)), flush=True)

    tag_out = args.tag
    if args.shard:
        tag_out = "%s_shard%dof%d" % (args.tag, args.shard[0], args.shard[1])
    out_csv = IO.data_path(tag_out + ".csv")
    if os.path.exists(out_csv):
        if not args.force:
            raise SystemExit("refusing to overwrite existing %s (use --force)" % out_csv)
        os.remove(out_csv)  # incremental appends must start from an empty file

    prod = dict(cfg["quadrature"]["production"])
    pre_quad = dict(cfg["quadrature"].get("continuation_accelerator") or {})
    rows, t0 = [], time.time()

    if args.mode == "tau_scan":
        for (a, d, f, taus) in jobs:
            cont = None  # (M, q, chi) of the previous tau stage at this point
            for tau in taus:
                anchor = _ANCH.get(_key(a, d, f)) if abs(tau - 0.25) < 1e-12 else None
                inits = initial_states(a, d, f, seed=cont)[:args.inits]
                rr = solve_one(a, d, f, tau, prod, cfg, "tau_scan", inits,
                               anchor=anchor, pre_quad=pre_quad)
                IO.append_csv(out_csv, FIELDS, rr)  # incremental flush
                rows.extend(rr)
                ok = rr[-1]["converged"] == 1
                if ok:
                    cont = (rr[-1]["M"], rr[-1]["q"], rr[-1]["chi"])
                else:
                    cont = None  # a failed stage never seeds the next
                print("[e5-ts] Delta=%.2f dF=%.2f tau=%.3f -> %s res=%.2e anc=%s (%.0fs)"
                      % (d, f, tau, rr[-1]["status"], rr[-1]["residual"],
                         rr[-1]["anchor_ok"], rr[-1]["wall_s"]), flush=True)
    elif args.mode == "exact":
        for (a, d, f) in jobs:
            inits = initial_states(a, d, f, seed=None)[:args.inits]
            rr = solve_one(a, d, f, 0.0, prod, cfg, "exact", inits,
                           env_impl="exact")
            IO.append_csv(out_csv, FIELDS, rr)  # incremental flush
            rows.extend(rr)
            print("[e5-ex] Delta=%.2f dF=%.2f tau=0 -> %s res=%.2e sat/int/bnd=%.3f/%.3f/%.3f (%.0fs)"
                  % (d, f, rr[-1]["status"], rr[-1]["residual"],
                     rr[-1]["flag_frac_sat"], rr[-1]["flag_frac_int"],
                     rr[-1]["flag_frac_bnd"], rr[-1]["wall_s"]), flush=True)
    else:  # certify
        scan_seed = load_scan_seeds(args.tag, cfg)
        for (a, d, f, tau) in jobs:
            seed = scan_seed.get((round(a, 4), round(d, 4), round(f, 4),
                                  round(tau, 4)))
            for quad in cfg["quadrature"]["certification"]:
                inits = initial_states(a, d, f, seed=seed)[:args.inits]
                rr = solve_one(a, d, f, tau, dict(quad), cfg, "certify", inits)
                IO.append_csv(out_csv, FIELDS, rr)  # incremental flush
                rows.extend(rr)
                print("[e5-cr] Delta=%.2f dF=%.2f tau=%.3f %s-%d -> %s res=%.2e (%.0fs)"
                      % (d, f, tau, quad["kind"], quad["n"], rr[-1]["status"],
                         rr[-1]["residual"], rr[-1]["wall_s"]), flush=True)
            for quad in cfg["quadrature"].get("certification_extra_small_tau", []):
                if abs(tau - 0.02) < 1e-12 and (d, f) in ((0.6, 0.0), (0.6, 4.0)):
                    inits = initial_states(a, d, f, seed=seed)[:args.inits]
                    rr = solve_one(a, d, f, tau, dict(quad), cfg, "certify", inits)
                    IO.append_csv(out_csv, FIELDS, rr)  # incremental flush
                    rows.extend(rr)
                    print("[e5-cr] Delta=%.2f dF=%.2f tau=%.3f %s-%d -> %s res=%.2e (%.0fs)"
                          % (d, f, tau, quad["kind"], quad["n"], rr[-1]["status"],
                             rr[-1]["residual"], rr[-1]["wall_s"]), flush=True)

    meta = dict(
        task="E5_smoothing_hinge",
        script="code/E5_smoothing_hinge/scripts/e5_tau_scan.py",
        created=IO.now_iso(), stage=args.mode, tag=tag_out,
        command=" ".join(sys.argv), shard=args.shard,
        fixed=cfg["fixed"], tau_grid=cfg["tau_grid"],
        quadrature_production=prod, solver=cfg["solver"],
        reference_sources=ref_src, anchor_sources=anch_src,
        anchor_tolerance=cfg["anchors"]["tolerance"],
        environment=IO.env_info(), git_commit=IO.git_commit(),
        n_rows=len(rows),
        n_converged_rows=int(sum(int(r["converged"]) for r in rows)),
        wall_s=time.time() - t0,
        provenance=dict(zt_core="code/common/zt_core.py",
                        zt_quad="code/common/zt_quad.py",
                        zt_exact="code/common/zt_exact.py",
                        common_provenance="code/common/PROVENANCE.md"),
    )
    IO.write_csv(out_csv, FIELDS, rows, meta)
    IO.write_json(os.path.join(IO.run_dir(args.tag), tag_out + ".meta.json"), meta)
    print("[e5] wrote %s rows=%d converged=%d wall=%.1fs"
          % (IO.rel(out_csv), len(rows), meta["n_converged_rows"], meta["wall_s"]),
          flush=True)
    return 0


def merge(tag, cfg):
    files = sorted(glob.glob(IO.data_path(tag + "_shard*of*.csv")))
    if not files:
        raise SystemExit("no shard files for tag " + tag)
    hdr, rows, metas = None, [], []
    for f in files:
        m, rr = IO.read_csv(f)
        metas.append(m)
        if hdr is None:
            hdr = list(rr[0].keys()) if rr else None
        rows.extend(rr)
    out = IO.data_path(tag + ".csv")
    meta = dict(task="E5_smoothing_hinge", script="e5_tau_scan.py --mode merge",
                created=IO.now_iso(), tag=tag, merged_from=[IO.rel(f) for f in files],
                shard_metas=metas, n_rows=len(rows),
                n_converged_rows=int(sum(int(float(r["converged"])) for r in rows)))
    IO.write_csv(out, hdr, rows, meta)
    print("[e5] merged %d files -> %s rows=%d" % (len(files), IO.rel(out), len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
