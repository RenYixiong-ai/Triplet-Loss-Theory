"""e3_zeroT_phase.py -- W2: zero-T phase diagram (R1-M2 a2/a3/b).

For each grid point, enumerates the M=0 branch (2-D pin) and the aligned
branch(es) (3-D multi-start + clustering), computes each branch's zero-T energy
e0, the alignment stability lambda_align of M=0, and the aligned observables.

Usage:
  python scripts/e3_zeroT_phase.py --mode grid --grid phase_alpha_Delta --tag 2026-12-02_phase_ad --shard 0 N
  python scripts/e3_zeroT_phase.py --mode point --points "0.3 0.6 2.0 0.8" --tag smoke
  python scripts/e3_zeroT_phase.py --mode merge --tag 2026-12-02_phase_ad

Point syntax: "alpha Delta dF lambda" (tau fixed at 0.25).
"""
from __future__ import annotations

import argparse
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
          "n_members", "wall_s"]

BETA_REF = 20.0


def _find_ref(cfg_path):
    """Resolve a reuse path, falling back to the local data reference dir."""
    p = IO.repo_path(*cfg_path.split("/"))
    if os.path.exists(p):
        return p
    p2 = IO.data_path("reference", os.path.basename(cfg_path))
    return p2 if os.path.exists(p2) else None


def load_reference(cfg):
    """beta=20 (M,Q,q) used ONLY for aligned-branch warm starts."""
    ref = {}
    src = []
    p = _find_ref(cfg["reuse"]["finite_T_scan_alpha03"])
    if p is not None:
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
        src.append(IO.rel(p))
    p2 = _find_ref(cfg["reuse"]["theory_lines_csv"])
    if p2 is not None:
        _, rows = IO.read_csv(p2)
        for r in rows:
            if r.get("converged") not in ("1", "1.0", "True", "true"):
                continue
            try:
                ref[(round(float(r["alpha"]), 4), round(float(r["Delta"]), 4),
                     round(float(r["dF"]), 4))] = dict(
                    M=float(r["M"]), Q=float(r["Q"]), q=float(r["q"]), converged=1)
            except Exception:
                continue
        src.append(IO.rel(p2))
    return ref, src


def jobs_from_grid(cfg, grid):
    g = cfg["grids"][grid]
    tau = float(cfg["fixed"]["tau"])
    lam_def = float(cfg["fixed"]["lambda"])
    out = []
    lams = g.get("lambda", [lam_def])
    for a in g["alpha"]:
        for D in g["Delta"]:
            for f in g["dF"]:
                for lam in lams:
                    out.append((float(a), float(D), float(f), float(lam), tau))
    return out


def parse_points(spec):
    out = []
    tau = 0.25
    for chunk in spec.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        vals = [float(t) for t in chunk.replace(",", " ").split()]
        if len(vals) == 3:
            out.append((vals[0], vals[1], vals[2], 0.8, tau))
        elif len(vals) == 4:
            out.append((vals[0], vals[1], vals[2], vals[3], tau))
        else:
            raise SystemExit("each point needs 'alpha Delta dF [lambda]': " + chunk)
    return out


def run_point(alpha, delta, dF, lam, tau, quad, inner, outer, ref, cluster_cfg,
              fp_cap=None, newton_only=False, newton_maxfev=None):
    t0 = time.time()
    v, w = make_nodes(quad["kind"], int(quad["n"]), int(quad["seed"]))
    env_kw = dict(n_random=int(inner["n_random"]),
                  max_newton=int(inner["max_newton"]),
                  res_tol=float(inner["res_tol"]),
                  curv_tol=float(inner["curv_tol"]))
    env_seed = int(inner["env_seed"])
    rows = []

    # ---- M=0 branch ----
    fp_cap_eff = int(outer.get("fp_cap", 60)) if fp_cap is None else int(fp_cap)
    sol0 = L.solve_m0(alpha, delta, dF, lam, tau, v, w,
                      max_iter=int(outer["max_iter"]), tol=float(outer["tol"]),
                      damping=float(outer.get("damping", 0.7)),
                      fp_cap=fp_cap_eff,
                      env_seed=env_seed, env_kw=env_kw)
    q0, chi0 = sol0["q"], sol0["chi"]
    e0_0 = (sol0.get("obs") or {}).get("e0", np.nan)
    la0 = np.nan
    if sol0["converged"]:
        la, _ = L.lambda_align_at_m0(alpha, delta, dF, lam, tau, q0, chi0, v, w,
                                     env_seed=env_seed, env_kw=env_kw)
        la0 = float(la) if np.isfinite(la) else np.nan
    o0 = zeroT_observables(0.0, q0, m=1.0, delta=delta) if sol0["converged"] else {}
    rows.append(dict(alpha=alpha, Delta=delta, dF=dF, lambda_=lam, tau=tau,
                     branch="m0", M=0.0, q=q0, chi=chi0,
                     rho=0.0, kappa=o0.get("kappa", np.nan),
                     Acc=o0.get("Acc", np.nan), Dm2=o0.get("Dm2", np.nan),
                     Dp2=o0.get("Dp2", np.nan), e0=e0_0, lambda_align=la0,
                     residual=sol0["residual"], converged=int(sol0["converged"]),
                     status=sol0.get("status", "unknown"), n_members=1,
                     wall_s=time.time() - t0))

    # ---- aligned branch(es) ----
    outer2 = dict(outer)
    if newton_maxfev is not None:
        outer2["newton_maxfev"] = int(newton_maxfev)
    al = L.solve_aligned(alpha, delta, dF, lam, tau, v, w, ref,
                         env_seed=env_seed, env_kw=env_kw, outer=outer2,
                         newton_only=newton_only, newton_maxfev=newton_maxfev)
    clusters = L.cluster_branches(al,
                                  trivial_M_tol=float(cluster_cfg["trivial_M_tol"]),
                                  M_atol=float(cluster_cfg["cluster"]["M_atol"]),
                                  q_rtol=float(cluster_cfg["cluster"]["q_rtol"]),
                                  chi_rtol=float(cluster_cfg["cluster"]["chi_rtol"]))
    for ci, c in enumerate(clusters):
        # representative = lowest residual member
        best = min(c["members"], key=lambda r: r["residual"])
        M, q, chi = best["M"], best["q"], best["chi"]
        ell = best.get("ell_mean", np.nan)
        e0 = L.e0_of(alpha, lam, M, q, chi, ell) if np.isfinite(ell) else np.nan
        o = zeroT_observables(M, q, m=1.0, delta=delta)
        rho = M / math.sqrt(q) if q > 0 else np.nan
        rows.append(dict(alpha=alpha, Delta=delta, dF=dF, lambda_=lam, tau=tau,
                         branch=c["label"] + ("_%d" % ci if c["label"] == "aligned" else ""),
                         M=M, q=q, chi=chi, rho=rho, kappa=o["kappa"], Acc=o["Acc"],
                         Dm2=o["Dm2"], Dp2=o["Dp2"], e0=e0, lambda_align=np.nan,
                         residual=best["residual"], converged=1,
                         status=best.get("status", "ok"), n_members=len(c["members"]),
                         wall_s=time.time() - t0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["grid", "point", "merge"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--points", default=None)
    ap.add_argument("--grid", default="phase_alpha_Delta")
    ap.add_argument("--config", default="phase_diagram_v1.json")
    ap.add_argument("--shard", nargs=2, type=int, default=None, metavar=("K", "N"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fast", action="store_true",
                    help="fail-fast: fp_cap=30 + Newton-only aligned solve (marks hard points undecided)")
    args = ap.parse_args()

    cfg = IO.load_config(args.config)
    if args.mode == "merge":
        files = sorted(glob.glob(IO.data_path(args.tag + "_shard*of*.csv")))
        if not files:
            raise SystemExit("no shard files for " + args.tag)
        hdr, rows, metas = None, [], []
        for f in files:
            m, rr = IO.read_csv(f)
            metas.append(m)
            if hdr is None and rr:
                hdr = list(rr[0].keys())
            rows.extend(rr)
        IO.write_csv(IO.data_path(args.tag + ".csv"), hdr, rows,
                     dict(task="E3_phase_diagram", script="e3_zeroT_phase.py --mode merge",
                          created=IO.now_iso(), tag=args.tag,
                          merged_from=[IO.rel(f) for f in files], n_rows=len(rows)))
        print("[e3-phase] merged %d files -> %s rows=%d" % (len(files), IO.rel(IO.data_path(args.tag + ".csv")), len(rows)))
        return 0

    ref, src = load_reference(cfg)
    if args.mode == "grid":
        jobs = jobs_from_grid(cfg, args.grid)
    else:
        jobs = parse_points(args.points)

    if args.shard:
        k, n = args.shard
        jobs = [j for i, j in enumerate(jobs) if i % n == k]
        print("[e3-phase] shard %d/%d -> %d jobs" % (k, n, len(jobs)), flush=True)

    tag_out = args.tag
    if args.shard:
        tag_out = "%s_shard%dof%d" % (args.tag, args.shard[0], args.shard[1])
    out_csv = IO.data_path(tag_out + ".csv")
    if not args.force and os.path.exists(out_csv):
        raise SystemExit("refusing to overwrite " + out_csv)

    quad = cfg["quadrature"]["production"]
    inner = cfg["solver"]["inner"]
    outer = cfg["solver"]
    cluster_cfg = cfg["branch"]
    rows = []
    for i, (a, d, f, lam_, tau_) in enumerate(jobs):
        try:
            rr = run_point(a, d, f, lam_, tau_, quad, inner, outer, ref, cluster_cfg,
                           fp_cap=30 if args.fast else None,
                           newton_only=args.fast, newton_maxfev=40 if args.fast else None)
        except Exception as exc:
            rr = [dict(alpha=a, Delta=d, dF=f, lambda_=lam_, tau=tau_, branch="error",
                       M=np.nan, q=np.nan, chi=np.nan, rho=np.nan, kappa=np.nan,
                       Acc=np.nan, Dm2=np.nan, Dp2=np.nan, e0=np.nan,
                       lambda_align=np.nan, residual=np.inf, converged=0,
                       status="EXC:" + str(exc)[:120], n_members=0,
                       wall_s=np.nan)]
        rows.extend(rr)
        nb = sum(1 for x in rr if x["branch"].startswith("aligned"))
        m0r = rr[0]
        print("[e3-phase] %d/%d a=%.2f D=%.3f dF=%.2f lam=%.2f -> m0:%d aligned:%d la=%.3f (%.0fs)"
              % (i + 1, len(jobs), a, d, f, lam_, m0r["converged"], nb,
                 m0r["lambda_align"] if np.isfinite(m0r["lambda_align"]) else -999.0,
                 m0r["wall_s"]), flush=True)

    meta = dict(task="E3_phase_diagram", script="e3_zeroT_phase.py",
                created=IO.now_iso(), tag=tag_out, command=" ".join(sys.argv),
                shard=args.shard, fixed=cfg["fixed"], quadrature=quad, solver=cfg["solver"],
                reference_sources=src,
                reference_note="beta=20 reference used ONLY for aligned-branch warm starts",
                n_jobs=len(jobs), n_rows=len(rows),
                environment=IO.env_info(), git_commit=IO.git_commit())
    IO.write_csv(out_csv, FIELDS, rows, meta)
    IO.write_json(IO.data_path(tag_out + ".meta.json"), meta)
    print("[e3-phase] wrote %s rows=%d" % (IO.rel(out_csv), len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
