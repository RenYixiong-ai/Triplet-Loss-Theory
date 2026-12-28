"""e2_zeroT_scan.py -- zero-temperature (beta -> infinity) RS scan for E2 (R1-M1).

Solves the SAME tau=0.25 smoothed model directly in the beta -> inf limit on the
grids needed by R1-M1 (a1/a2) and by the Fig. 7 overlay.  Production protocol is
copied verbatim from the project's validated zero-temperature task (see
code/common/PROVENANCE.md):

  * quadrature: frozen scrambled Sobol, N=32768, seed=20260921 (Gauss-Hermite is
    NOT used: it does not converge for the kinked medial-axis integrand);
  * inner envelope: 3 deterministic + 20 random starts on a radius ladder
    (0.5, 1, 2, 4) x c, plus Newton + fallback refinement;
  * outer map: damped / Anderson fixed point, residual recomputed at the final
    state, gate 1e-10;
  * initial states: beta=20 continuation first (mapped via
    chi_20 = 20 (Q_20 - q_20)), then generic / small / large / near-trivial;
  * first fully certified solution wins (use --all-inits for a branch review).

Usage
-----
  # one point (smoke / reproduction)
  python scripts/e2_zeroT_scan.py --mode point --points "0.6 0 0.3" --tag smoke

  # a named grid from config/config.json ("fig2", "alpha12", "fig7")
  python scripts/e2_zeroT_scan.py --mode grid --grid fig2 --tag 2026-11-18_fig2 --shard 0 12

  # merge shards of a tag
  python scripts/e2_zeroT_scan.py --mode merge --tag 2026-11-18_fig2

  # quadrature certification at the registered representative points
  python scripts/e2_zeroT_scan.py --mode certify --tag 2026-11-18_certify --shard 0 6

Shards are independent OS processes; each writes <tag>_shardKofN.csv.  Nothing is
overwritten: a tag that already exists aborts unless --force.

Coordinate syntax for --points: triples "Delta dF alpha" separated by ';',
e.g. --points "0.4 0 0.3; 0.4 2.0 0.3".  All floats.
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

import e2_io as IO

sys.path.insert(0, IO.COMMON)
from zt_core import ZeroTSolver, zeroT_observables   # noqa: E402
from zt_quad import make_nodes                       # noqa: E402

BETA_REF = 20.0

FIELDS = [
    "stage", "alpha", "Delta", "dF", "quad_kind", "quad_n", "quad_seed",
    "init_id", "init_label", "x0_M", "x0_q", "x0_chi",
    "M", "q", "chi", "kappa", "Acc", "mu", "nu", "Dm2", "Dp2",
    "residual", "converged", "status", "n_iter", "wall_s", "branch",
]

# ---------------------------------------------------------------------------
# beta = 20 reference (used ONLY for initial states / branch tracking)
# ---------------------------------------------------------------------------
_REF = {}


def _key(alpha, delta, dF):
    return (round(float(alpha), 4), round(float(delta), 4), round(float(dF), 4))


def load_reference(cfg):
    """Read the beta=20 scan(s) that will seed the zero-T solves.

    alpha = 0.3 : fig/rs_alpha_0p3/data/rs_alpha_0p3_scan_final.npz
    alpha != 0.3: fig/gaussian_theory_experiment_comparison/data/theory/theory_lines.csv
    Only (M, Q, q) are used, to build the mapped continuation start.
    """
    ref = {}
    src = []
    p = IO.repo_path(*cfg["reuse"]["finite_T_scan_alpha03"].split("/"))
    if os.path.exists(p):
        d = np.load(p, allow_pickle=True)
        alpha = float(cfg["fixed"].get("alpha_finite_scan", 0.3))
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
            if r["converged"] not in ("1", "1.0", "True", "true"):
                continue
            try:
                ref[_key(r["alpha"], r["Delta"], r["dF"])] = dict(
                    M=float(r["M"]), Q=float(r["Q"]), q=float(r["q"]), converged=1)
            except Exception:
                continue
        src.append(IO.rel(p2))
    return ref, src


def initial_states(alpha, delta, dF, ref):
    out = []
    r = ref.get(_key(alpha, delta, dF))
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


# ---------------------------------------------------------------------------
# one point
# ---------------------------------------------------------------------------
def solve_point(alpha, delta, dF, quad, cfg, stage, all_inits, inits_max):
    t0 = time.time()
    v, w = make_nodes(quad["kind"], int(quad["n"]), int(quad["seed"]))
    inner = cfg["solver"]["inner"]
    outer = cfg["solver"].get("outer") or cfg["solver"]
    solver = ZeroTSolver(m=float(cfg["fixed"]["m"]), delta=delta, alpha=alpha,
                         dF=dF, lam=float(cfg["fixed"]["lambda"]),
                         tau=float(cfg["fixed"]["tau"]), v=v, w=w,
                         env_impl="fast", env_seed=int(inner["env_seed"]),
                         env_kw=dict(n_random=int(inner["n_random"]),
                                     max_newton=int(inner["max_newton"]),
                                     res_tol=float(inner["res_tol"]),
                                     curv_tol=float(inner["curv_tol"])))
    rows = []
    inits = initial_states(alpha, delta, dF, _REF)[:inits_max]
    best = None
    for i, (lbl, x0) in enumerate(inits):
        try:
            rec = solver.solve(x0=x0, tol=float(outer["tol"]),
                               max_iter=int(outer["max_iter"]),
                               damping=float(outer["damping"]),
                               anderson=int(outer["anderson"]),
                               anderson_from=float(outer["anderson_from"]),
                               eta_floor=float(outer["eta_floor"]))
        except Exception as exc:
            rows.append(dict(stage=stage, alpha=alpha, Delta=delta, dF=dF,
                             quad_kind=quad["kind"], quad_n=quad["n"],
                             quad_seed=quad["seed"], init_id=i, init_label=lbl,
                             x0_M=x0[0], x0_q=x0[1], x0_chi=x0[2],
                             M=np.nan, q=np.nan, chi=np.nan, kappa=np.nan,
                             Acc=np.nan, mu=np.nan, nu=np.nan, Dm2=np.nan,
                             Dp2=np.nan, residual=np.nan, converged=0,
                             status="EXC:%s" % str(exc)[:100], n_iter=0,
                             wall_s=time.time() - t0, branch="undetermined"))
            continue
        obs = rec.get("obs") or {}
        M, q, chi = rec["x"]
        o = zeroT_observables(M, q, m=float(cfg["fixed"]["m"]), delta=delta)
        branch = "undetermined"
        if np.all(np.isfinite([M, q, chi])) and chi > 0:
            branch = "trivial" if abs(M) < 1e-4 else "nontrivial"
        rows.append(dict(
            stage=stage, alpha=alpha, Delta=delta, dF=dF,
            quad_kind=quad["kind"], quad_n=quad["n"], quad_seed=quad["seed"],
            init_id=i, init_label=lbl,
            x0_M=x0[0], x0_q=x0[1], x0_chi=x0[2],
            M=M, q=q, chi=chi, kappa=o["kappa"], Acc=o["Acc"], mu=o["mu"],
            nu=o["nu"], Dm2=o["Dm2"], Dp2=o["Dp2"],
            residual=rec["residual"], converged=int(rec["converged"]),
            status=obs.get("status", "unknown"), n_iter=rec.get("n_iter", np.nan),
            wall_s=time.time() - t0, branch=branch))
        if rec["converged"] and (best is None or rec["residual"] < best["residual"]):
            best = rec
        if rec["converged"] and not all_inits:
            break
    return rows


# ---------------------------------------------------------------------------
# job construction
# ---------------------------------------------------------------------------
def jobs_from_grid(cfg, grid):
    g = cfg["grids"][grid]
    alpha = float(g["alpha"])
    out = [(alpha, float(D), float(f)) for D in g["Delta"] for f in g["dF"]]
    return out


def parse_points(spec):
    out = []
    for chunk in spec.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        vals = [float(t) for t in chunk.replace(",", " ").split()]
        if len(vals) != 3:
            raise SystemExit("each point needs 'Delta dF alpha': " + chunk)
        out.append((vals[2], vals[0], vals[1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["grid", "point", "certify", "merge"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--grid", default=None)
    ap.add_argument("--points", default=None)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--shard", nargs=2, type=int, default=None, metavar=("K", "N"))
    ap.add_argument("--all-inits", action="store_true")
    ap.add_argument("--inits", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = IO.load_config(args.config)
    if args.mode == "merge":
        return merge(args.tag, cfg)

    global _REF
    _REF, ref_src = load_reference(cfg)

    prod = dict(cfg["quadrature"]["production"])
    stage = args.mode
    if args.mode == "grid":
        if not args.grid:
            raise SystemExit("--grid required")
        pts = jobs_from_grid(cfg, args.grid)
        jobs = [(a, d, f, prod) for (a, d, f) in pts]
    elif args.mode == "point":
        if not args.points:
            raise SystemExit("--points required")
        jobs = [(a, d, f, prod) for (a, d, f) in parse_points(args.points)]
    else:  # certify
        cpts = cfg["grids"]["certify"]["points"]
        jobs = []
        for (a, d, f) in cpts:
            for q in cfg["quadrature"]["certification"]:
                jobs.append((a, d, f, dict(q)))

    if args.shard:
        k, n = args.shard
        jobs = [j for i, j in enumerate(jobs) if i % n == k]
        print("[e2-zt] shard %d/%d -> %d jobs" % (k, n, len(jobs)), flush=True)
    print("[e2-zt] mode=%s jobs=%d" % (args.mode, len(jobs)), flush=True)

    tag_out = args.tag
    if args.shard:
        tag_out = "%s_shard%dof%d" % (args.tag, args.shard[0], args.shard[1])
    out_csv = IO.data_path(tag_out + ".csv")
    if os.path.exists(out_csv) and not args.force:
        raise SystemExit("refusing to overwrite existing %s (use another tag or --force)" % out_csv)

    rows, t0 = [], time.time()
    for i, (a, d, f, q) in enumerate(jobs):
        rr = solve_point(a, d, f, q, cfg, stage, args.all_inits, args.inits)
        rows.extend(rr)
        print("[e2-zt] %d/%d alpha=%.2f Delta=%.3f dF=%.2f -> %s res=%.2e (%.0fs)"
              % (i + 1, len(jobs), a, d, f, rr[-1]["status"], rr[-1]["residual"],
                 rr[-1]["wall_s"]), flush=True)

    meta = dict(
        task="E2_zero_temperature", script="code/E2_zero_temperature/scripts/e2_zeroT_scan.py",
        created=IO.now_iso(), stage=stage, tag=tag_out,
        command=" ".join(sys.argv), shard=args.shard, all_inits=bool(args.all_inits),
        fixed=cfg["fixed"], quadrature=prod, solver=cfg["solver"],
        reference_sources=ref_src, reference_note=(
            "beta=20 reference used ONLY for initial states (chi_20 = 20(Q20-q20))"),
        environment=IO.env_info(), git_commit=IO.git_commit(),
        n_jobs=len(jobs), n_rows=len(rows),
        n_converged_rows=int(sum(int(r["converged"]) for r in rows)),
        wall_s=time.time() - t0,
        provenance=dict(zeroT_core="code/common/zt_core.py",
                        zeroT_quad="code/common/zt_quad.py",
                        common_provenance="code/common/PROVENANCE.md"),
    )
    IO.write_csv(out_csv, FIELDS, rows, meta)
    IO.write_json(os.path.join(IO.run_dir(args.tag), tag_out + ".meta.json"), meta)
    print("[e2-zt] wrote %s rows=%d converged=%d wall=%.1fs"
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
    meta = dict(task="E2_zero_temperature", script="e2_zeroT_scan.py --mode merge",
                created=IO.now_iso(), tag=tag, merged_from=[IO.rel(f) for f in files],
                shard_metas=metas, n_rows=len(rows),
                n_converged_rows=int(sum(int(float(r["converged"])) for r in rows)))
    IO.write_csv(out, hdr, rows, meta)
    print("[e2-zt] merged %d files -> %s rows=%d" % (len(files), IO.rel(out), len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
