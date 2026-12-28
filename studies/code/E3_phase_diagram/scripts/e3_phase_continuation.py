"""e3_phase_continuation.py -- W2 (A-plan) full-grid zero-T phase scan WITH
parameter-line continuation.

Why: the independent-point scan (e3_zeroT_phase.py) used generic initial
conditions only, and the metastable aligned branch was missed at ~42% of the
points.  Here each "line" of the phase grid (fixed alpha, sweeping Delta; or
fixed alpha/Delta, sweeping dF) is solved SEQUENTIALLY with warm starts from
the previous point, for BOTH the M=0 branch (q,chi) and the aligned branch
(M,q,chi).  This is the standard continuation protocol already validated in the
project's E2 / rs_alpha_0p3 tasks.

Parallelisation unit = one line = one OS process.  phase_alpha_Delta has
8*3 = 24 lines, phase_alpha_dF has 8*2 = 16 lines; 40 processes run on the
64-core GPU node.

Usage:
  python scripts/e3_phase_continuation.py --mode lines --grid phase_alpha_Delta \
      --tag 2026-12-02_cont_ad --shard 0 24
  python scripts/e3_phase_continuation.py --mode merge --tag 2026-12-02_cont_ad
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import sys
import time

import numpy as np

import e3_io as IO
import e3_lib as L

sys.path.insert(0, IO.COMMON)
from zt_quad import make_nodes  # noqa: E402
from zt_core import zeroT_observables  # noqa: E402

FIELDS = ["alpha", "Delta", "dF", "lambda_", "tau", "branch",
          "M", "q", "chi", "rho", "kappa", "Acc", "Dm2", "Dp2",
          "e0", "lambda_align", "residual", "converged", "status",
          "n_members", "init", "wall_s"]

BETA_REF = 20.0

_E1 = {}


def load_e1_ref():
    """E1 zero-T AT grid (alpha 0.3-1.8, Delta 0.4-1.5, dF 0-4.5) -> (M,q,chi).

    Used as a first-guess pool for the ALIGNED branch when the line continuation
    has no previous point yet (cold start), and for alpha not in {0.3,1.2}.
    """
    import glob
    base = os.path.join(os.path.dirname(IO.DATA_ROOT), "E1_quadrature_convergence")
    hits = glob.glob(os.path.join(base, "*", "zerot_at_grid.csv"))
    if not hits:
        return {}
    p = sorted(hits)[-1]
    rows = list(csv.DictReader(open(p)))
    out = {}
    for r in rows:
        if r.get("branch") != "nontrivial":
            continue
        try:
            a = round(float(r["alpha"]), 3)
            d = round(float(r["Delta"]), 3)
            f = round(float(r["dF"]), 3)
            M = float(r["M"]); q = float(r["q"]); chi = float(r["chi"])
        except Exception:
            continue
        if not (np.isfinite(M) and np.isfinite(q) and q > 0 and np.isfinite(chi) and chi > 0):
            continue
        out[(a, d, f)] = (M, q, chi)
    print("[e3-cont] E1 reference: %d (M,q,chi) points from %s" % (len(out), IO.rel(p)), flush=True)
    return out


def lookup_e1(alpha, delta, dF):
    """Nearest E1 (M,q,chi) to (alpha, Delta, dF), normalised distance."""
    if not _E1:
        return None
    best, bd = None, np.inf
    for (a, d, f), xyz in _E1.items():
        dist = ((a - alpha) / 0.3) ** 2 + ((d - delta) / 0.2) ** 2 + ((f - dF) / 1.5) ** 2
        if dist < bd:
            bd, best = dist, xyz
    return best



def load_reference(cfg):
    """beta=20 (M,Q,q) used ONLY for aligned-branch warm starts."""
    ref, src = {}, []
    for key in ("finite_T_scan_alpha03", "theory_lines_csv"):
        p = IO.repo_path(*cfg["reuse"][key].split("/"))
        if not os.path.exists(p):
            p = IO.data_path("reference", os.path.basename(cfg["reuse"][key]))
        if not os.path.exists(p):
            continue
        src.append(IO.rel(p))
        if key == "finite_T_scan_alpha03":
            d = np.load(p, allow_pickle=True)
            alpha = 0.3
            D = np.asarray(d["Delta"], dtype=float).ravel()
            F = np.asarray(d["dF"], dtype=float).ravel()
            M_, Q_, q_, cv = (np.asarray(d[k], dtype=float) for k in ("M", "Q", "q", "converged"))
            for i in range(len(D)):
                for j in range(len(F)):
                    ref[(round(alpha, 4), round(D[i], 4), round(F[j], 4))] = dict(
                        M=float(M_[i, j]), Q=float(Q_[i, j]), q=float(q_[i, j]),
                        converged=int(cv[i, j]))
        else:
            _, rows = IO.read_csv(p)
            for r in rows:
                if r.get("converged") not in ("1", "1.0", "True", "true"):
                    continue
                try:
                    ref[(round(float(r["alpha"]), 4), round(float(r["Delta"]), 4),
                         round(float(r["dF"]), 4))] = dict(
                        M=float(r["M"]), Q=float(r["Q"]), q=float(r["q"]), converged=1)
                except Exception:
                    continue
    return ref, src


def line_jobs(cfg, grid):
    """Return a list of (alpha, fixed, varying_vals, sweep_kind) lines."""
    g = cfg["grids"][grid]
    tau = float(cfg["fixed"]["tau"])
    lam = float(cfg["fixed"]["lambda"])
    jobs = []
    if grid == "phase_alpha_Delta":
        # fixed (alpha, dF); sweep Delta ascending
        for a in g["alpha"]:
            for f in g["dF"]:
                jobs.append(dict(alpha=float(a), dF=float(f), vals=[float(x) for x in g["Delta"]],
                                 sweep="Delta", lam=lam, tau=tau))
    elif grid == "phase_alpha_dF":
        # fixed (alpha, Delta); sweep dF ascending
        for a in g["alpha"]:
            for D in g["Delta"]:
                jobs.append(dict(alpha=float(a), Delta=float(D), vals=[float(x) for x in g["dF"]],
                                 sweep="dF", lam=lam, tau=tau))
    else:
        raise SystemExit("unsupported grid " + grid)
    return jobs


def run_line(job, cfg, ref, fp_cap=None, newton_only=False, newton_maxfev=None,
             soft_tol=None):
    """Solve one parameter line sequentially with warm starts."""
    quad = cfg["quadrature"]["production"]
    inner = cfg["solver"]["inner"]
    outer = cfg["solver"]
    v, w = make_nodes(quad["kind"], int(quad["n"]), int(quad["seed"]))
    env_kw = dict(n_random=int(inner["n_random"]),
                  max_newton=int(inner["max_newton"]),
                  res_tol=float(inner["res_tol"]),
                  curv_tol=float(inner["curv_tol"]))
    env_seed = int(inner["env_seed"])
    warm_m0 = (1.0, 1.25)
    warm_al = None
    rows = []
    t_line = time.time()
    vals = list(job["vals"])
    for val in vals:
        t0 = time.time()
        if job["sweep"] == "Delta":
            alpha, delta, dF = job["alpha"], val, job["dF"]
        else:
            alpha, delta, dF = job["alpha"], job["Delta"], val
        # ---- M=0 branch (warm start) ----
        fp_cap_eff = int(outer.get("fp_cap", 60)) if fp_cap is None else int(fp_cap)
        sol0 = L.solve_m0(alpha, delta, dF, job["lam"], job["tau"], v, w,
                          q0=warm_m0[0], chi0=warm_m0[1],
                          max_iter=int(outer["max_iter"]), tol=float(outer["tol"]),
                          damping=0.7, fp_cap=fp_cap_eff,
                          soft_tol=soft_tol,
                          env_seed=env_seed, env_kw=env_kw)
        q0, chi0 = sol0["q"], sol0["chi"]
        e0_0 = (sol0.get("obs") or {}).get("e0", np.nan)
        if not sol0["converged"]:
            e0_0 = np.nan
        la0 = np.nan
        if sol0["converged"]:
            la, _ = L.lambda_align_at_m0(alpha, delta, dF, job["lam"], job["tau"],
                                         q0, chi0, v, w, env_seed=env_seed, env_kw=env_kw)
            la0 = float(la) if np.isfinite(la) else np.nan
            # only propagate a NON-degenerate m0 warm start: the q->0 branch
            # shrinks to the trivial w=0 solution and a q~0 start breaks the
            # (q,chi) map at the next Delta (division by sqrt(q)).
            if q0 > 1e-2 and chi0 > 1e-2:
                warm_m0 = (q0, chi0)
        o0 = zeroT_observables(0.0, q0, m=1.0, delta=delta) if sol0["converged"] else {}
        rows.append(dict(alpha=alpha, Delta=delta, dF=dF, lambda_=job["lam"],
                         tau=job["tau"], branch="m0", M=0.0, q=q0, chi=chi0,
                         rho=0.0, kappa=o0.get("kappa", np.nan),
                         Acc=o0.get("Acc", np.nan), Dm2=o0.get("Dm2", np.nan),
                         Dp2=o0.get("Dp2", np.nan), e0=e0_0, lambda_align=la0,
                         residual=sol0["residual"], converged=int(sol0["converged"]),
                         status=sol0.get("status", "unknown"), n_members=1,
                         init="warm_m0", wall_s=time.time() - t0))
        # ---- aligned branch (warm start first) ----
        e1 = lookup_e1(alpha, delta, dF)
        extra = []
        if e1 is not None:
            extra.append(e1)
        outer2 = dict(outer)
        if newton_maxfev is not None:
            outer2["newton_maxfev"] = int(newton_maxfev)
        al = L.solve_aligned(alpha, delta, dF, job["lam"], job["tau"], v, w, ref,
                             env_seed=env_seed, env_kw=env_kw, outer=outer2,
                             early_break=True, extra_init=warm_al,
                             extra_inits=extra, newton_only=newton_only,
                             newton_maxfev=newton_maxfev, soft_tol=soft_tol)
        best = None
        for r in al:
            if r["converged"] and np.isfinite(r["M"]) and np.isfinite(r["q"]):
                if abs(r["M"]) < 1e-4:
                    continue
                if best is None:
                    best = r
                elif r["init"] == "warm" and best["init"] != "warm":
                    best = r
        if best is not None:
            M, q, chi = best["M"], best["q"], best["chi"]
            ell = best.get("ell_mean", np.nan)
            e0 = L.e0_of(alpha, job["lam"], M, q, chi, ell) if np.isfinite(ell) else np.nan
            o = zeroT_observables(M, q, m=1.0, delta=delta)
            rows.append(dict(alpha=alpha, Delta=delta, dF=dF, lambda_=job["lam"],
                             tau=job["tau"],
                             branch="aligned" + ("" if best["init"] == "warm" else "_gen"),
                             M=M, q=q, chi=chi,
                             rho=M / math.sqrt(q) if q > 0 else np.nan,
                             kappa=o["kappa"], Acc=o["Acc"], Dm2=o["Dm2"],
                             Dp2=o["Dp2"], e0=e0, lambda_align=np.nan,
                             residual=best["residual"], converged=1,
                             status=best.get("status", "ok"), n_members=1,
                             init=best["init"], wall_s=time.time() - t0))
            warm_al = (M, q, chi)
        print("[e3-cont] %s val=%.3f a=%.2f -> m0:%d la=%.3f aligned:%s (%.0fs)"
              % (job["sweep"], val, alpha, sol0["converged"],
                 la0 if np.isfinite(la0) else -999.0,
                 "yes" if best is not None else "NO", time.time() - t0), flush=True)
    print("[e3-cont] line done a=%.2f sweep=%s in %.0fs"
          % (job["alpha"], job["sweep"], time.time() - t_line), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["lines", "merge"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--grid", default="phase_alpha_Delta")
    ap.add_argument("--config", default="phase_diagram_v1.json")
    ap.add_argument("--shard", nargs=2, type=int, default=None, metavar=("K", "N"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--soft-tol", type=float, default=1e-4,
                    help="soft acceptance for the M=0 branch (secondary-bifurcation floor ~1e-5)")
    ap.add_argument("--newton-only", action="store_true",
                    help="aligned branch: Newton-first only (fast fail at high Delta where it merges)")
    ap.add_argument("--newton-maxfev", type=int, default=40)
    args = ap.parse_args()

    cfg = IO.load_config(args.config)
    if args.mode == "merge":
        files = sorted(glob.glob(IO.data_path(args.tag + "_shard*of*.csv")))
        if not files:
            raise SystemExit("no shard files for " + args.tag)
        hdr, rows = None, []
        for f in files:
            _, rr = IO.read_csv(f)
            if hdr is None and rr:
                hdr = list(rr[0].keys())
            rows.extend(rr)
        IO.write_csv(IO.data_path(args.tag + ".csv"), hdr, rows,
                     dict(task="E3_phase_diagram", script="e3_phase_continuation.py --merge",
                          created=IO.now_iso(), tag=args.tag, n_rows=len(rows),
                          merged_from=[IO.rel(f) for f in files]))
        print("[e3-cont] merged %d files -> %s rows=%d"
              % (len(files), IO.rel(IO.data_path(args.tag + ".csv")), len(rows)))
        return 0

    ref, src = load_reference(cfg)
    jobs = line_jobs(cfg, args.grid)
    if args.shard:
        k, n = args.shard
        jobs = [j for i, j in enumerate(jobs) if i % n == k]
    tag_out = args.tag
    if args.shard:
        tag_out = "%s_shard%dof%d" % (args.tag, args.shard[0], args.shard[1])
    out_csv = IO.data_path(tag_out + ".csv")
    if not args.force and os.path.exists(out_csv):
        raise SystemExit("refusing to overwrite " + out_csv)
    print("[e3-cont] grid=%s shard=%s -> %d lines" % (args.grid, args.shard, len(jobs)), flush=True)

    rows, t0 = [], time.time()
    for j in jobs:
        rows.extend(run_line(j, cfg, ref, soft_tol=args.soft_tol,
                             newton_only=args.newton_only,
                             newton_maxfev=args.newton_maxfev))
    meta = dict(task="E3_phase_diagram", script="e3_phase_continuation.py",
                created=IO.now_iso(), tag=tag_out, command=" ".join(sys.argv),
                shard=args.shard, grid=args.grid, mode="line-continuation",
                fixed=cfg["fixed"], quadrature=cfg["quadrature"], solver=cfg["solver"],
                reference_sources=src, n_lines=len(jobs), n_rows=len(rows),
                environment=IO.env_info(), git_commit=IO.git_commit(),
                wall_s=time.time() - t0)
    IO.write_csv(out_csv, FIELDS, rows, meta)
    IO.write_json(IO.data_path(tag_out + ".meta.json"), meta)
    print("[e3-cont] wrote %s rows=%d lines=%d wall=%.0fs"
          % (IO.rel(out_csv), len(rows), len(jobs), time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
