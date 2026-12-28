"""zt_solve.py -- production zero-temperature RS scan for this task.

Stages
------
  trial  : the 6 PLAN Sec. 4.2 trial points (Delta in {0.3, 0.9}, dF in {0.5, 2, 4})
  full   : the 60-point first-round grid of PLAN Sec. 4.1
  check  : integration-precision certification (independent quadrature node sets)
  restart: independent initial-state review (PLAN Sec. 5.1)
  point  : one arbitrary (Delta, dF) with an explicit node-set override

Every attempt of every point is written; nothing is overwritten and no failed
node is ever dropped or renormalised.  All paths stay inside the task directory.

Usage
-----
  python zt_solve.py --stage trial  --tag zeroT_trial
  python zt_solve.py --stage full   --tag zeroT_scan --workers 14
  python zt_solve.py --stage check  --tag zeroT_precision --workers 6
  python zt_solve.py --stage restart --tag zeroT_restart --workers 6
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common                                                     # noqa: E402
import numpy as np                                                # noqa: E402
from zt_core import ZeroTSolver, zeroT_observables                # noqa: E402

BETA_REF = 20.0

FIELDS = [
    "stage", "Delta", "dF", "quad_kind", "quad_n", "quad_seed", "env_n_random",
    "init_id", "init_label", "x0_M", "x0_q", "x0_chi",
    "M", "q", "chi", "kappa", "Acc", "mu", "nu", "Dm2", "Dp2",
    "residual", "converged", "status", "n_iter", "n_eval", "n_fail", "fail_mass",
    "n_fallback", "physical", "branch", "q_minus_M2", "wall_s",
]


# --------------------------------------------------------------------------
# reference data (read-only) and initial states
# --------------------------------------------------------------------------
def load_reference():
    meta, hdr, rows = common.read_csv(common.P("data", "reference_index.csv"))
    idx = {k: i for i, k in enumerate(hdr)}
    ref = {}
    for r in rows:
        key = (round(float(r[idx["Delta"]]), 6), round(float(r[idx["dF"]]), 6))
        ref[key] = dict(M=float(r[idx["M"]]), Q=float(r[idx["Q"]]),
                        q=float(r[idx["q"]]), Acc=float(r[idx["Acc"]]),
                        Dm2=float(r[idx["Dm2"]]), Dp2=float(r[idx["Dp2"]]),
                        src_row=int(r[idx["src_row"]]),
                        converged=int(float(r[idx["converged"]])),
                        residual=float(r[idx["residual"]]))
    return meta, ref


def initial_states(delta, dF, ref, extra=()):
    """Zero-T initial states (M, q, chi) for one (Delta, dF) point.

    chi here is the zero-T susceptibility chi = beta (Q - q); the finite-T
    reference row stores Q = self-overlap and q = inter-replica overlap, so the
    mapped start is (M20, Q20, beta (Q20 - q20)).
    """
    out = []
    r = ref.get((round(delta, 6), round(dF, 6)))
    if r is not None and r["converged"]:
        chi20 = BETA_REF * (r["Q"] - r["q"])
        if chi20 > 1e-8:
            out.append(("beta20_mapped", (r["M"], r["Q"], chi20)))
    for lbl, x0 in extra:
        if x0 is not None and np.all(np.isfinite(x0)):
            out.append((lbl, tuple(float(t) for t in x0)))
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


# --------------------------------------------------------------------------
# one point
# --------------------------------------------------------------------------
def solve_point(job):
    (delta, dF, stage, quad, inner, outer, n_inits, extra_inits, all_inits,
     init_only) = job
    t0 = time.time()
    rows = []
    try:
        from zt_quad import make_nodes
        v, w = make_nodes(quad["kind"], quad["n"], quad["seed"])
        solver = ZeroTSolver(m=1.0, delta=delta, alpha=0.3, dF=dF, lam=0.8,
                             tau=0.25, v=v, w=w, env_impl="fast",
                             env_seed=inner["env_seed"],
                             env_kw=dict(n_random=inner["n_random"],
                                         max_newton=inner["max_newton"],
                                         res_tol=inner["res_tol"],
                                         curv_tol=inner["curv_tol"]))
        inits = initial_states(delta, dF, _REF_CACHE, extra_inits)[:n_inits]
        if init_only is not None:
            if init_only >= len(inits):
                raise SystemExit("init index %d out of range (%d starts)"
                                 % (init_only, len(inits)))
            inits = [inits[init_only]]
        best = None
        for i, (lbl, x0) in enumerate(inits):
            rec = solver.solve(x0=x0, tol=outer["tol"], max_iter=outer["max_iter"],
                               damping=outer["damping"], anderson=outer["anderson"],
                               anderson_from=outer["anderson_from"])
            obs = rec["obs"] or {}
            M, q, chi = rec["x"]
            o = zeroT_observables(M, q, m=1.0, delta=delta)
            branch = "undetermined"
            if np.all(np.isfinite([M, q, chi])) and chi > 0:
                branch = "trivial" if abs(M) < 1e-4 else "nontrivial"
            rows.append(dict(
                stage=stage, Delta=delta, dF=dF,
                quad_kind=quad["kind"], quad_n=quad["n"], quad_seed=quad["seed"],
                env_n_random=inner["n_random"], init_id=i, init_label=lbl,
                x0_M=x0[0], x0_q=x0[1], x0_chi=x0[2],
                M=M, q=q, chi=chi, kappa=o["kappa"], Acc=o["Acc"], mu=o["mu"],
                nu=o["nu"], Dm2=o["Dm2"], Dp2=o["Dp2"],
                residual=rec["residual"], converged=int(rec["converged"]),
                status=obs.get("status", "unknown"), n_iter=rec["n_iter"],
                n_eval=obs.get("n_eval", np.nan), n_fail=obs.get("n_fail", np.nan),
                fail_mass=obs.get("fail_mass", np.nan),
                n_fallback=obs.get("n_fallback", np.nan),
                physical=int(bool(obs.get("physical", False))), branch=branch,
                q_minus_M2=(q - M * M) if np.isfinite(q) and np.isfinite(M) else np.nan,
                wall_s=obs.get("wall_s", np.nan)))
            if rec["converged"] and (best is None or rec["residual"] < best["residual"]):
                best = rec
            # Stop as soon as one fully certified solution is in hand (the initial
            # states are ordered with the mapped beta=20 continuation first), so
            # the scan pays for a fallback start only when it is actually needed.
            # --all-inits forces every start to be evaluated (branch review).
            if rec["converged"] and not all_inits:
                break
    except Exception as exc:                                       # pragma: no cover
        rows.append(dict(stage=stage, Delta=delta, dF=dF,
                         quad_kind=quad["kind"], quad_n=quad["n"],
                         quad_seed=quad["seed"],
                         env_n_random=inner["n_random"], init_id=-1,
                         init_label="EXCEPTION:%s" % exc.splitlines()[0][:120],
                         x0_M=np.nan, x0_q=np.nan, x0_chi=np.nan,
                         M=np.nan, q=np.nan, chi=np.nan, kappa=np.nan,
                         Acc=np.nan, mu=np.nan, nu=np.nan, Dm2=np.nan, Dp2=np.nan,
                         residual=np.nan, converged=0, status="exception",
                         n_iter=0, n_eval=np.nan, n_fail=np.nan, fail_mass=np.nan,
                         n_fallback=np.nan, physical=0, branch="undetermined",
                         q_minus_M2=np.nan, wall_s=time.time() - t0))
        print("[zt_solve] EXCEPTION at Delta=%s dF=%s:\n%s"
              % (delta, dF, traceback.format_exc()), flush=True)
    return rows


_REF_CACHE = {}


def _init_worker(ref):
    global _REF_CACHE
    _REF_CACHE = ref


# --------------------------------------------------------------------------
# stage definitions
# --------------------------------------------------------------------------
def build_jobs(cfg, stage, args):
    grid_d = cfg["grid"]["Delta"]
    grid_f = cfg["grid"]["dF"]
    prod = dict(cfg["quadrature"]["production"])
    inner = cfg["inner"]
    outer = dict(cfg["outer"])
    if getattr(args, "max_iter", None):
        outer["max_iter"] = int(args.max_iter)
    if args.quad_kind:
        prod["kind"] = args.quad_kind
    if args.quad_n:
        prod["n"] = args.quad_n
    if args.quad_seed is not None:
        prod["seed"] = args.quad_seed
    jobs = []
    ai = bool(args.all_inits)
    if stage == "trial":
        for dlt, dfv in cfg["trial_points"]:
            jobs.append((dlt, dfv, stage, prod, inner, outer, args.inits, (),
                         ai, args.init_only))
    elif stage == "full":
        for dlt in grid_d:
            for dfv in grid_f:
                jobs.append((dlt, dfv, stage, prod, inner, outer, args.inits, (),
                         ai, args.init_only))
    elif stage == "check":
        for dlt, dfv in cfg["trial_points"]:
            for q in cfg["quadrature"]["certification"]:
                jobs.append((dlt, dfv, "check", dict(q), inner, outer,
                             args.inits, (), ai, args.init_only))
    elif stage in ("restart", "point"):
        pts = []
        if args.points:
            flat = [float(t) for t in args.points]
            if len(flat) % 2:
                raise SystemExit("--points needs an even number of values (Delta dF ...)")
            pts = list(zip(flat[0::2], flat[1::2]))
        if stage == "restart" and not pts:
            pts = [tuple(p) for p in cfg["trial_points"]]
        for dlt, dfv in pts:
            jobs.append((dlt, dfv, stage, prod, inner, outer, args.inits, (),
                         ai, args.init_only))
    else:
        raise SystemExit("unknown stage " + stage)
    return jobs


def main():
    ap = argparse.ArgumentParser(description="zero-T RS scan for the alpha=0.3 comparison task")
    ap.add_argument("--stage", required=True,
                    choices=["trial", "full", "check", "restart", "point", "merge"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--inits", type=int, default=1,
                    help="max number of initial states per point")
    ap.add_argument("--max-iter", type=int, default=None,
                    help="override the outer iteration cap (default from config)")
    ap.add_argument("--init-only", type=int, default=None,
                    help="run only the initial state with this index (0-based)")
    ap.add_argument("--all-inits", action="store_true",
                    help="evaluate every initial state (branch review), not just the first certified one")
    ap.add_argument("--quad-kind", default=None, choices=["sobol", "mc", "gh"])
    ap.add_argument("--quad-n", type=int, default=None)
    ap.add_argument("--quad-seed", type=int, default=None)
    ap.add_argument("--points", nargs="*", default=None,
                    help="explicit Delta dF pairs for --stage point/restart")
    ap.add_argument("--shard", nargs=2, type=int, default=None, metavar=("K", "N"),
                    help="split the job list into N shards and run shard K only "
                         "(0-based); used to run several OS processes in parallel")
    args = ap.parse_args()

    with open(common.within_root(common.P("config", "config.json")),
              "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if args.stage == "merge":
        return merge_shards(args.tag, 0, common.command_line())
    ref_meta, ref = load_reference()
    jobs = build_jobs(cfg, args.stage, args)
    if args.shard:
        k, nsh = args.shard
        jobs = [j for i, j in enumerate(jobs) if i % nsh == k]
        print("[zt_solve] shard %d/%d -> %d jobs" % (k, nsh, len(jobs)), flush=True)
    print("[zt_solve] stage=%s points=%d workers=%d inits=%d"
          % (args.stage, len(jobs), args.workers, args.inits), flush=True)

    meta = dict(script="scripts/zt_solve.py", created=common.now_iso(),
                command=common.command_line(), stage=args.stage,
                tag=args.tag, model=cfg["model"], grid_used=cfg["grid"],
                quadrature=cfg["quadrature"], inner=cfg["inner"],
                outer=cfg["outer"], acceptance=cfg["acceptance"],
                env=common.env_info(),
                reference_index_meta=ref_meta,
                reference_note=("finite-T reference columns follow the ORIGINAL "
                                "task convention: Q = self-overlap, q = inter-replica"))
    t0 = time.time()
    rows = []
    _init_worker(ref)
    if args.workers > 1:
        # NOTE: ProcessPoolExecutor is unusable in this sandbox (multiprocessing
        # Pipe creation raises WinError 5), so parallelism is done with threads
        # plus one OS process per shard (see --shard), launched by the caller.
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(solve_point, jb): jb for jb in jobs}
            done = 0
            for fut in as_completed(futs):
                jb = futs[fut]
                rr = fut.result()
                rows.extend(rr)
                done += 1
                print("[zt_solve] %d/%d Delta=%.3f dF=%.2f -> %s res=%.2e"
                      % (done, len(jobs), jb[0], jb[1], rr[0]["status"],
                         rr[0]["residual"]), flush=True)
    else:
        for i, jb in enumerate(jobs):
            rr = solve_point(jb)
            rows.extend(rr)
            print("[zt_solve] %d/%d Delta=%.3f dF=%.2f -> %s res=%.2e"
                  % (i + 1, len(jobs), jb[0], jb[1], rr[0]["status"],
                     rr[0]["residual"]), flush=True)

    meta["wall_s"] = time.time() - t0
    meta["n_jobs"] = len(jobs)
    meta["n_rows"] = len(rows)
    meta["n_converged_rows"] = int(sum(r["converged"] for r in rows))
    tag_out = args.tag
    if args.shard:
        tag_out = "%s_shard%dof%d" % (args.tag, args.shard[0], args.shard[1])
    out = common.P("data", tag_out + ".csv")
    common.write_csv(out, FIELDS, [[r.get(f, "") for f in FIELDS] for r in rows], meta)
    common.write_meta_md(common.P("data", tag_out + ".csv.meta.md"), meta)
    arr = {}
    STR_FIELDS = {"stage", "status", "init_label", "branch", "quad_kind"}
    for f in FIELDS:
        col = [r.get(f) for r in rows]
        if f in STR_FIELDS:
            arr[f] = np.array([str(c) for c in col], dtype=object)
        else:
            arr[f] = np.array([float(c) if c not in ("", None) else np.nan for c in col])
    common.save_npz(common.P("data", tag_out + ".npz"), arr, meta)
    print("[zt_solve] wrote data/%s.csv (+npz) rows=%d converged=%d wall=%.1fs"
          % (tag_out, len(rows), meta["n_converged_rows"], meta["wall_s"]), flush=True)
    return 0


def merge_shards(tag, nshards, script_cmd):
    """Concatenate data/<tag>_shard*of*.csv into data/<tag>.csv (no overwrite)."""
    import glob as _glob
    files = sorted(_glob.glob(common.P("data", tag + "_shard*of*.csv")))
    if not files:
        raise SystemExit("[zt_solve] no shard files for tag " + tag)
    metas, hdr, rows = [], None, []
    for f in files:
        m, h, r = common.read_csv(f)
        metas.append(m)
        if hdr is None:
            hdr = h
        elif h != hdr:
            raise SystemExit("[zt_solve] shard header mismatch: " + f)
        rows.extend(r)
    meta = dict(script="scripts/zt_solve.py", created=common.now_iso(),
                command=script_cmd, merged_from=files, merge_meta=metas,
                tag=tag, n_rows=len(rows),
                n_converged_rows=(int(sum(1 for r in rows
                                           if r[hdr.index("status")] == "converged"))
                                  if "status" in hdr else
                                  int(sum(1 for r in rows
                                          if r[hdr.index("converged")] == "1"))))
    common.write_csv(common.P("data", tag + ".csv"), hdr, rows, meta)
    common.write_meta_md(common.P("data", tag + ".csv.meta.md"), meta)
    print("[zt_solve] merged %d shard files -> data/%s.csv rows=%d"
          % (len(files), tag, len(rows)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
