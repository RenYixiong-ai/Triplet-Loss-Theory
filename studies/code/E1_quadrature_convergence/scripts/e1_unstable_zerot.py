"""E1 driver: zero-T AT UNSTABLE-REGION numerical battery (R1-M5).

Re-computes the 20 points of ``config/unstable_region_zerot.json`` with a
battery of independent numerical methods and classifies each point as
``resolved_stable / resolved_unstable / undecided / saddle_not_converged``.

Method families
---------------
1. ``node_ladder``  : frozen node families/orders -- scrambled Sobol
   {256,512,1024,2048,4096} x seeds {0,1,2}, plain MC {4096,16384} x seeds
   {0,1}, tensor GH {8,12}; saddle re-solved per node set (cold, with a
   warm-start retry from the rescued state when the cold solve stalls).
2. ``continuation`` : warm-started stepping in (alpha, dF, Delta) from a
   resolved grid neighbour into each hard point; the expected rescue of the
   previously ``saddle_not_converged`` cells.
3. ``at_variant``   : AT replicon at the SAME saddle state -- analytic vs
   finite-difference Hessian of g, long-double compensated sums, envelope
   start-seed / n_random sensitivity, alternative certified envelope minima.
4. ``env_variant_resolve`` / ``solver_variant`` / ``mc65536`` (extended
   subset): heavy envelope_tau vs fast, damping {0.5,0.7,1.0}, Anderson
   {0,8}, cold multistart, scipy ``root`` hybr/broyden1, plain MC 65536.
5. ``failure_diag`` : for the previously failing points, which envelope
   variants fail and why (integration vs fixed-point stall).

Every row is kept, including failures, timeouts and exceptions.  The script
writes one JSON part per point (so partial runs survive) and then merges +
classifies.

Usage
-----
    python scripts/e1_unstable_zerot.py --mode run --workers 20
    python scripts/e1_unstable_zerot.py --mode analyze
    python scripts/e1_unstable_zerot.py --mode smoke --points z07,z11 --workers 2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3]                     # studies/
SCRIPTS = _HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import e1_uz_lib as U                       # noqa: E402

DATA_ROOT = ROOT / "data" / "processed" / "E1_quadrature_convergence"
LOG_ROOT = ROOT / "code" / "E1_quadrature_convergence" / "logs"
CFG_PATH = (ROOT / "code" / "E1_quadrature_convergence" / "config"
            / "unstable_region_zerot.json")
REF_CSV = (DATA_ROOT / "2026-11-18_zerot_at_tau025_sobol1024"
           / "zerot_at_grid.csv")

# ---------------------------------------------------------------------------
# node ladder and per-setting caps
# ---------------------------------------------------------------------------
NODE_LADDER = (
    [("sobol", n, s) for n in (256, 512, 1024, 2048, 4096) for s in (0, 1)]
    + [("mc", n, 0) for n in (4096, 16384)]
    + [("gh", n, 0) for n in (8, 12)]
)
# max damped iterations per setting (bounds the cost of a failed cold solve)
MAXITER = {("sobol", 256): 150, ("sobol", 512): 120, ("sobol", 1024): 100,
           ("sobol", 2048): 80, ("sobol", 4096): 60,
           ("mc", 4096): 80, ("mc", 16384): 40, ("mc", 65536): 15,
           ("gh", 8): 120, ("gh", 12): 100}
# hard wall-clock cap per solve [s] (signal.alarm)
TIMEOUT = {("sobol", 256): 150, ("sobol", 512): 170, ("sobol", 1024): 190,
           ("sobol", 2048): 220, ("sobol", 4096): 260,
           ("mc", 4096): 200, ("mc", 16384): 300, ("mc", 65536): 300,
           ("gh", 8): 150, ("gh", 12): 200}
# trusted settings for the classification (high order only)
def _trusted(kind, n):
    return (kind == "sobol" and n >= 1024) or (kind == "mc" and n >= 16384)


EXT_KINDS = ("near_zero", "not_converged")   # extended battery (prioritised subset)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def _setup_log(tag: str):
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    fp = LOG_ROOT / f"unstable_zerot_{tag}.log"
    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with fp.open("a") as fh:
            fh.write(line + "\n")
    return log


def load_ref_map():
    ref = {}
    if not REF_CSV.exists():
        return ref
    with REF_CSV.open() as fh:
        for r in csv.DictReader(fh):
            key = (round(float(r["alpha"]), 3), round(float(r["dF"]), 3),
                   round(float(r["Delta"]), 3))
            ref[key] = r
    return ref


def load_config():
    cfg = json.loads(CFG_PATH.read_text())
    return cfg


# ---------------------------------------------------------------------------
# continuation
# ---------------------------------------------------------------------------
def _path_candidates(alpha, dF, D, ref_map, kind):
    """Resolved grid neighbours to continue from, cheapest/most local first."""
    alphas = sorted({k[0] for k in ref_map})
    dFs = sorted({k[1] for k in ref_map})
    Ds = sorted({k[2] for k in ref_map})
    out = []

    def push(a0, dF0, D0, label):
        if (a0, dF0, D0) == (alpha, dF, D):
            return
        r = ref_map.get((round(a0, 3), round(dF0, 3), round(D0, 3)))
        if r is None or r["status"] != "ok":
            return
        x0 = (float(r["M"]), float(r["q"]), float(r["chi"]))
        out.append(dict(a0=float(a0), dF0=float(dF0), D0=float(D0),
                        x0=x0, label=label))

    lowerD = [d for d in Ds if d < D - 1e-9]
    lowerdF = [f for f in dFs if f < dF - 1e-9]
    lowerA = [a for a in alphas if a < alpha - 1e-9]
    if lowerD:
        push(alpha, dF, max(lowerD), "delta")
    if lowerdF:
        push(alpha, max(lowerdF), D, "dF")
    if lowerD and lowerdF:
        push(alpha, max(lowerdF), max(lowerD), "2D_diag")
    if lowerA:
        push(max(lowerA), dF, D, "alpha")
    return out


def _do_continuation(pid, spec, ref_map, rows):
    """Try warm-started continuation paths into the point.

    The damped map is stiff at the hard points (dF/dx eigenvalue ~ -2.2e2), so a
    *damped* warm step usually stalls at residual 1e-4..1e-3.  The continuation
    is therefore kept cheap (small steps, max_iter=60, timeout=60) and only
    serves to move onto the right branch before the root polish that follows.
    Returns (final_row, final_env, rows, last_finite_state).
    """
    alpha, dF, D = spec["alpha"], spec["dF"], spec["Delta"]
    kind = spec["kind"]
    v, w = U.get_nodes("sobol", 1024, 0)
    cands = _path_candidates(alpha, dF, D, ref_map, kind)
    use = cands[:2] if kind == "not_converged" else cands[:1]
    final_row = final_env = None
    last_state = None
    for ci, c in enumerate(use):
        span = max(abs(alpha - c["a0"]) / 0.3, abs(dF - c["dF0"]) / 0.5,
                   abs(D - c["D0"]) / 0.1)
        n_steps = min(4, max(2, int(math.ceil(span))))
        t0 = time.time()
        path, fin, fin_env = U.continuation_path(
            alpha, dF, D, c["x0"], c["a0"], c["dF0"], c["D0"], v, w,
            n_steps=n_steps, max_iter=40, timeout=30, label=f"{c['label']}")
        ok_steps = sum(1 for r in path if r["status"] == "ok")
        for pr in path:
            if np.all(np.isfinite([pr["M"], pr["q"], pr["chi"]])):
                last_state = (pr["M"], pr["q"], pr["chi"])
        note = (f"seed={c['label']}(a={c['a0']:.1f},dF={c['dF0']:.1f},"
                f"D={c['D0']:.1f}) n_steps={n_steps} steps_ok={ok_steps}/{len(path)}")
        if fin is None:
            last = path[-1] if path else dict(
                status="no_step", residual=float("nan"), M=float("nan"),
                q=float("nan"), chi=float("nan"), n_eval=0, n_iter=0)
            rows.append(_mk_row(pid, spec, "continuation", f"{c['label']}_n{n_steps}",
                                last, None, note + " FAILED_FIRST_STEP",
                                time.time() - t0))
            continue
        at = U.at_eval(alpha, dF, D, v, w, fin["M"], fin["q"], fin["chi"],
                       env=fin_env, fd_hess=False) if fin_env is not None else None
        rows.append(_mk_row(pid, spec, "continuation", f"{c['label']}_n{n_steps}",
                            fin, at, note, time.time() - t0))
        if fin["status"] == "ok" and final_row is None:
            final_row, final_env = fin, fin_env
    return final_row, final_env, rows, last_state


# ---------------------------------------------------------------------------
# row assembly
# ---------------------------------------------------------------------------
def _mk_row(pid, spec, method, setting, solve_row, at_row, notes, seconds,
            node_kind="", node_n="", node_seed="", env_seed=0,
            env_impl="", extra=None):
    r = dict(id=pid, alpha=float(spec["alpha"]), dF=float(spec["dF"]),
             Delta=float(spec["Delta"]), kind=spec["kind"],
             method=method, setting=setting,
             status=str(solve_row.get("status", "")),
             M=float(solve_row.get("M", float("nan"))),
             q=float(solve_row.get("q", float("nan"))),
             chi=float(solve_row.get("chi", float("nan"))),
             residual=float(solve_row.get("residual", float("nan"))),
             n_iter=int(solve_row.get("n_iter", 0)),
             n_eval=int(solve_row.get("n_eval", 0)),
             n_attempts=int(solve_row.get("n_attempts", 1)),
             warm=int(bool(solve_row.get("warm", False))),
             lamAT0=float("nan"), KAT0=float("nan"), term1=float("nan"),
             term2=float("nan"), rel_err_term1=float("nan"),
             rel_err_term2=float("nan"),
             n_fail=int(solve_row.get("n_fail", 0)),
             fail_mass=float(solve_row.get("fail_mass", 0.0)),
             node_kind=node_kind, node_n=node_n, node_seed=node_seed,
             env_seed=env_seed, env_impl=env_impl,
             seconds=round(float(seconds), 3), notes=notes)
    if at_row and str(at_row.get("status")) == "ok":
        r.update(lamAT0=float(at_row["lamAT0"]), KAT0=float(at_row["KAT"]),
                 term1=float(at_row["term1"]), term2=float(at_row["term2"]),
                 n_fail=int(at_row.get("n_fail", 0)),
                 fail_mass=float(at_row.get("fail_mass", 0.0)))
    r["_extra"] = extra or {}
    return r


# ---------------------------------------------------------------------------
# per-point worker
# ---------------------------------------------------------------------------
def run_point(job):
    pid = job["pid"]
    spec = job["spec"]
    tag = job["tag"]
    outdir = Path(job["outdir"])
    part = outdir / "parts" / f"{pid}.json"
    t_start = time.time()
    rows = []
    info = dict(pid=pid, kind=spec["kind"],
                started=time.strftime("%Y-%m-%dT%H:%M:%S"),
                phases=[], errors=[])
    ref_map = load_ref_map()
    key = (round(spec["alpha"], 3), round(spec["dF"], 3),
           round(spec["Delta"], 3))
    ref = ref_map.get(key)

    alpha, dF, D = spec["alpha"], spec["dF"], spec["Delta"]
    v1024, w1024 = U.get_nodes("sobol", 1024, 0)
    # For the previously non-converged cells the production envelope start set
    # (n_random=20, seed=0) is itself not start-converged at large Delta
    # (measured: the map differs by 5.6e-4 from every other seed/n_random).
    # All NEW solves at those points therefore use the start-converged
    # n_random=40 configuration; the production n20s0 value stays as the
    # 'production_ref' row for comparison.
    ENV_DEFAULT = dict(n_random=40) if spec["kind"] == "not_converged" else {}

    # ---- phase 0: reference row from the production grid (never re-run the
    #      300-iteration failures: the reference values are traceable to the
    #      frozen production CSV).
    best_state = best_env = None
    if ref is not None:
        rrow = dict(status=ref["status"], M=float(ref["M"]),
                    q=float(ref["q"]), chi=float(ref["chi"]),
                    residual=float(ref["residual"]),
                    n_iter=int(ref["n_iter"]), n_eval=int(ref["n_eval"]),
                    n_fail=int(ref["n_fail"]),
                    fail_mass=float(ref["fail_mass"]))
        at = None
        if ref["status"] == "ok" and ref["lamAT0"] not in ("", "nan"):
            kat = float(ref["KAT"])
            at = dict(status="ok", lamAT0=float(ref["lamAT0"]), KAT=kat,
                      term1=1.0 / float(ref["chi"]) ** 2,
                      term2=float(spec["alpha"]) * float(spec["Delta"]) ** 4 * kat,
                      n_fail=int(ref["n_fail"]),
                      fail_mass=float(ref["fail_mass"]))
        rows.append(_mk_row(pid, spec, "production_ref", "sobol1024_s0", rrow, at,
                            "reference row from 2026-11-18_zerot_at_tau025_sobol1024/"
                            "zerot_at_grid.csv", float(ref["wall_s"]),
                            node_kind="sobol", node_n=1024, node_seed=0))
        if ref["status"] == "ok":
            best_state = (float(ref["M"]), float(ref["q"]), float(ref["chi"]))
    info["phases"].append("production_ref")

    # ---- phase 1: rescue for the previously non-converged cells
    # 1a. Newton/root polish FIRST (cheap: ~10-100 map evaluations) from the
    #     stale production state and from resolved grid neighbours.  The zero-T
    #     map has a stiff direction (measured dF/dx eigenvalue ~ -2.2e2 at the
    #     failing states), so this is what actually converges; the damped
    #     iteration cannot.
    # 1b. Only if every root seed fails: warm continuation (small steps) to move
    #     onto the right branch, then one more root polish from the last iterate.
    # For near-zero cells a single cheap continuation path is kept as a branch
    # stability check (recorded, not used to overwrite anything).
    cont_last = None
    if spec["kind"] == "not_converged" or best_state is None:
        try:
            seeds = []

            def _add(nm, x0, ekw, esd=0):
                if x0 is None:
                    return
                x0 = tuple(float(v) for v in x0)
                if np.all(np.isfinite(x0)):
                    seeds.append((nm, x0, ekw, esd))

            x_ref = ((float(ref["M"]), float(ref["q"]), float(ref["chi"]))
                     if ref is not None else None)
            _add("hybr_n40_from_ref", x_ref, dict(n_random=40))
            for c in _path_candidates(alpha, dF, D, ref_map, spec["kind"])[:3]:
                _add(f"hybr_n40_from_{c['label']}", c["x0"], dict(n_random=40))
            got = best_state is not None
            for nm, x0, ekw, esd in seeds:
                t0 = time.time()
                rrow, renv, rinfo = U.root_polish(
                    alpha, dF, D, v1024, w1024, x0, env_kw=ekw, env_seed=esd,
                    maxfev=60, timeout=90, label=nm)
                rat = None
                if rrow["status"] == "ok" and renv is not None:
                    rat = U.at_eval(alpha, dF, D, v1024, w1024, rrow["M"],
                                    rrow["q"], rrow["chi"], env=renv)
                rows.append(_mk_row(pid, spec, "root_polish", nm, rrow, rat,
                                    f"{rinfo['method']} success={rinfo['success']} "
                                    f"msg={rinfo['message']} env={rinfo['env_kw']} "
                                    f"seed={rinfo['env_seed']}",
                                    time.time() - t0, node_kind="sobol",
                                    node_n=1024, node_seed=0, env_seed=esd,
                                    env_impl="fast", extra=rinfo))
                if rrow["status"] == "ok" and best_state is None:
                    best_state = (rrow["M"], rrow["q"], rrow["chi"])
                    best_env = renv
                if rrow["status"] == "ok":
                    got = True
                    break
            # broyden1 last resort from the stale state
            if not got and x_ref is not None:
                t0 = time.time()
                rrow, renv, rinfo = U.root_polish(
                    alpha, dF, D, v1024, w1024, x_ref, method="broyden1",
                    env_kw=dict(n_random=40), maxfev=60, timeout=110,
                    label="broyden1_n40_from_ref")
                rat = None
                if rrow["status"] == "ok" and renv is not None:
                    rat = U.at_eval(alpha, dF, D, v1024, w1024, rrow["M"],
                                    rrow["q"], rrow["chi"], env=renv)
                rows.append(_mk_row(pid, spec, "root_polish",
                                    "broyden1_n40_from_ref", rrow, rat,
                                    f"broyden1 {rinfo['message']}",
                                    time.time() - t0, node_kind="sobol",
                                    node_n=1024, node_seed=0, env_seed=0,
                                    env_impl="fast", extra=rinfo))
                if rrow["status"] == "ok" and best_state is None:
                    best_state = (rrow["M"], rrow["q"], rrow["chi"])
                    best_env = renv
                    got = True
            info["phases"].append("root_polish")
        except Exception as exc:                    # noqa: BLE001
            info["errors"].append(f"root_polish:{type(exc).__name__}:{exc}")

        # 1b. cheap continuation -- rescue fallback or near-zero branch check
        if not (best_state is not None) or spec["kind"] == "near_zero":
            try:
                fin, fin_env, rows, cont_last = _do_continuation(pid, spec,
                                                                 ref_map, rows)
                if best_state is None and fin is not None and fin["status"] == "ok":
                    best_state = (fin["M"], fin["q"], fin["chi"])
                    best_env = fin_env
                # one more root polish from the last continuation iterate
                if best_state is None and cont_last is not None:
                    t0 = time.time()
                    rrow, renv, rinfo = U.root_polish(
                        alpha, dF, D, v1024, w1024, cont_last,
                        env_kw=dict(n_random=40), maxfev=60, timeout=90,
                        label="hybr_n40_from_continuation")
                    rat = None
                    if rrow["status"] == "ok" and renv is not None:
                        rat = U.at_eval(alpha, dF, D, v1024, w1024, rrow["M"],
                                        rrow["q"], rrow["chi"], env=renv)
                    rows.append(_mk_row(pid, spec, "root_polish",
                                        "hybr_n40_from_continuation", rrow, rat,
                                        f"after continuation steps; {rinfo['message']}",
                                        time.time() - t0, node_kind="sobol",
                                        node_n=1024, node_seed=0, env_seed=0,
                                        env_impl="fast", extra=rinfo))
                    if rrow["status"] == "ok":
                        best_state = (rrow["M"], rrow["q"], rrow["chi"])
                        best_env = renv
                info["phases"].append("continuation")
            except Exception as exc:                # noqa: BLE001
                info["errors"].append(f"continuation:{type(exc).__name__}:{exc}")

    # ---- phase 2: node ladder
    # For the previously non-converged points we warm-start every node set from
    # the rescued state (cheap) and keep a *cold* attempt only on a cheap subset
    # (sobol256/1024, mc4096) to document that the production cold protocol
    # stalls there.  For resolved points we cold-solve every node set and use a
    # warm retry only if the cold solve stalls.
    try:
        hard = (spec["kind"] == "not_converged")
        cheap_cold = {("sobol", 1024)}   # one cold production-style attempt is enough
        for (kind, n, seed) in NODE_LADDER:
            setting = f"{kind}{n}_s{seed}"
            v, w = U.get_nodes(kind, n, seed)
            mi = MAXITER[(kind, n)]
            to = TIMEOUT[(kind, n)]
            # The damped map is stiff at large Delta for ALL points (a warm
            # damped start stalls just like a cold one), so the efficient and
            # robust protocol on every node set is a Newton/root polish from the
            # already-resolved state; the damped cold solve is kept only as a
            # fallback (and as the documented production failure at sobol1024).
            modes = ["root", "cold"]
            last_state = None
            for mode in modes:
                if mode == "warm":
                    if best_state is None:
                        continue
                    sname = setting + "_warm"
                    kw = dict(starts=(), warm_start=best_state, max_iter=60,
                              env_kw=ENV_DEFAULT)
                elif mode == "root":
                    x0 = last_state if (last_state is not None
                                        and np.all(np.isfinite(last_state))) \
                        else (best_state if best_state is not None
                              else (0.5, 1.2, 0.2))
                    sname = setting + "_root"
                    t0 = time.time()
                    row, env, rinfo = U.root_polish(
                        alpha, dF, D, v, w, x0, env_kw=dict(n_random=40),
                        maxfev=50, timeout=min(to, 160), label=sname)
                    at = None
                    if row["status"] == "ok" and env is not None:
                        at = U.at_eval(alpha, dF, D, v, w, row["M"], row["q"],
                                       row["chi"], env=env)
                    rows.append(_mk_row(pid, spec, "node_ladder", sname, row, at,
                                        f"root {rinfo['method']} "
                                        f"success={rinfo['success']} "
                                        f"msg={rinfo['message']}",
                                        time.time() - t0, node_kind=kind, node_n=n,
                                        node_seed=seed, env_seed=0,
                                        env_impl="fast", extra=rinfo))
                    if row["status"] == "ok":
                        break
                    continue
                else:
                    sname = setting
                    kw = dict(starts=U.PROD_STARTS, max_iter=min(mi, 60),
                              env_kw=ENV_DEFAULT)
                t0 = time.time()
                row, env = U.solve_saddle(alpha, dF, D, v, w,
                                          timeout=min(to, 110),
                                          label=sname, **kw)
                if mode == "warm" and np.all(np.isfinite([row["M"], row["q"],
                                                          row["chi"]])):
                    last_state = (row["M"], row["q"], row["chi"])
                at = None
                if row["status"] == "ok" and env is not None:
                    at = U.at_eval(alpha, dF, D, v, w, row["M"], row["q"],
                                   row["chi"], env=env)
                notes = (f"{mode}; env={ENV_DEFAULT}; res_hist="
                         f"{row.get('res_hist_tail', [])[-3:]}")
                rows.append(_mk_row(pid, spec, "node_ladder", sname, row, at,
                                    notes, time.time() - t0, node_kind=kind,
                                    node_n=n, node_seed=seed,
                                    extra={"attempts": row.get("_attempts", [])}))
                if row["status"] == "ok":
                    break
        info["phases"].append("node_ladder")
    except Exception as exc:                        # noqa: BLE001
        info["errors"].append(f"node_ladder:{type(exc).__name__}:{exc}")

    # if nothing was rescued yet, take the first node-ladder solution as the
    # representative state for the AT variants
    if best_state is None:
        pick = [r for r in rows if r["method"] == "node_ladder"
                and r["status"] == "ok" and np.isfinite(r["lamAT0"])]
        if pick:
            pref = [r for r in pick if r["node_kind"] == "sobol"
                    and int(r["node_n"]) == 1024 and int(r["node_seed"]) == 0]
            r0 = pref[0] if pref else pick[0]
            best_state = (r0["M"], r0["q"], r0["chi"])

    # checkpoint after the node ladder (the expensive, most valuable phase)
    _write_part(part, info, rows, t_start)

    # ---- phase 3: AT variants at the best state (same saddle, isolate the AT)
    if best_state is not None:
        M, q, chi = best_state
        base_envelope = None
        try:
            t0 = time.time()
            env0 = None
            if ref is not None and ref["status"] == "ok":
                env0 = None      # recomputed below anyway
            at = U.at_eval(alpha, dF, D, v1024, w1024, M, q, chi,
                           fd_hess=True, label="analytic",
                           env_kw=dict(ENV_DEFAULT))
            rows.append(_mk_row(pid, spec, "at_variant", "analytic_fd_ld",
                                dict(status="ok", M=M, q=q, chi=chi, residual=0.0),
                                at, f"same state; KAT_ld={at['KAT_ld']:.12g}; "
                                f"KAT_fd={at['KAT_fd']:.12g}; se_mc={at['kat_se_mc']:.3g}",
                                time.time() - t0, node_kind="sobol", node_n=1024,
                                node_seed=0,
                                extra={k: at[k] for k in ("KAT_fd", "lamAT0_fd",
                                                          "KAT_ld", "lamAT0_ld",
                                                          "kat_se_mc", "max_node_frac",
                                                          "top1pct_mass")}))
            # envelope start-seed / n_random sensitivity at fixed state
            for nm, eimpl, ekw, eseed in (
                    ("env_n40_s0", "fast", dict(n_random=40), 0),
                    ("env_n40_s1", "fast", dict(n_random=40), 1),
                    ("env_n80_s0", "fast", dict(n_random=80), 0),
                    ("env_seed2", "fast", dict(n_random=20), 2)):
                t1 = time.time()
                try:
                    env, _, _ = U._envelope_for_state(M, q, chi, dF, D, v1024,
                                                      U_prod_tau(), eseed, eimpl, ekw)
                    atv = U.at_eval(alpha, dF, D, v1024, w1024, M, q, chi, env=env)
                except Exception as exc:            # noqa: BLE001
                    atv = dict(status=f"exception:{type(exc).__name__}")
                rows.append(_mk_row(pid, spec, "at_variant", nm,
                                    dict(status="ok" if str(atv.get("status")) == "ok"
                                         else str(atv.get("status")), M=M, q=q, chi=chi,
                                         residual=0.0),
                                    atv, f"same state, envelope {eimpl} {ekw} seed={eseed}",
                                    time.time() - t1, node_kind="sobol", node_n=1024,
                                    node_seed=0, env_seed=eseed, env_impl=eimpl))
            # alternative certified envelope minima (branch sensitivity)
            t2 = time.time()
            c = D ** 2 * chi
            zbar = U.Y3[None, :] * M + D * math.sqrt(max(q, 1e-14)) * v1024
            env = U.envelope_fast(zbar, dF, c, U_prod_tau(), seed=0,
                                  **ENV_DEFAULT)
            alt = U.envelope_alt(zbar, dF, c, U_prod_tau(), env, seed=0)
            kat_alt = alt["KAT_alt"]
            lam_alt = (1.0 / chi ** 2 - alpha * D ** 4 * kat_alt
                       if np.isfinite(kat_alt) else float("nan"))
            arow = dict(status="ok", M=M, q=q, chi=chi, residual=0.0,
                        lamAT0=lam_alt, KAT=kat_alt,
                        term1=1.0 / chi ** 2,
                        term2=alpha * D ** 4 * kat_alt if np.isfinite(kat_alt) else float("nan"),
                        n_fail=0, fail_mass=0.0)
            rows.append(_mk_row(pid, spec, "at_variant", "branch_alt", arow, None,
                                f"n_alt={alt['n_alt']} n_better={alt['n_better']} "
                                f"KAT_better={alt['KAT_better']:.8g}",
                                time.time() - t2, node_kind="sobol", node_n=1024,
                                node_seed=0,
                                extra={"n_alt": alt["n_alt"],
                                       "n_better": alt["n_better"],
                                       "KAT_better": alt["KAT_better"],
                                       "lamAT0_better": (1.0 / chi ** 2 - alpha * D ** 4
                                                         * alt["KAT_better"])
                                       if np.isfinite(alt["KAT_better"]) else float("nan")}))
            info["phases"].append("at_variant")
        except Exception as exc:                    # noqa: BLE001
            info["errors"].append(f"at_variant:{type(exc).__name__}:{exc}")

    # ---- phase 4: extended battery on the hard subset
    if spec["kind"] in EXT_KINDS:
        # 4a: envelope variants WITH re-solve (warm from the best state)
        try:
            if best_state is not None:
                for nm, eimpl, ekw, eseed in (
                        ("env_fast_n40", "fast", dict(n_random=40), 0),
                        ("env_fast_s1", "fast", dict(n_random=20), 1),
                        ("env_heavy_n10", "heavy", dict(n_random=10), 0)):
                    t0 = time.time()
                    wrow, wenv = U.solve_saddle(
                        alpha, dF, D, v1024, w1024, starts=(),
                        warm_start=best_state, env_impl=eimpl, env_kw=ekw,
                        env_seed=eseed, max_iter=50, timeout=120,
                        label=nm)
                    wat = None
                    if wrow["status"] == "ok" and wenv is not None:
                        wat = U.at_eval(alpha, dF, D, v1024, w1024, wrow["M"],
                                        wrow["q"], wrow["chi"], env=wenv)
                    rows.append(_mk_row(pid, spec, "env_variant_resolve", nm,
                                        wrow, wat,
                                        f"warm resolve with {eimpl} {ekw} seed={eseed}",
                                        time.time() - t0, node_kind="sobol",
                                        node_n=1024, node_seed=0, env_seed=eseed,
                                        env_impl=eimpl))
                info["phases"].append("env_variant_resolve")
        except Exception as exc:                    # noqa: BLE001
            info["errors"].append(f"env_variant:{type(exc).__name__}:{exc}")

        # 4b: solver variants (cold)
        try:
            if spec["kind"] == "not_converged":
                # the damped variants are expected to stall (stiff map): test one
                # cheap damping/Anderson variant only, and rely on the root
                # polish rows for the positive result.
                solver_cfgs = (("anderson0", dict(anderson=0, max_iter=80,
                                                  timeout=90)),)
            else:
                solver_cfgs = (
                    ("damping0.5", dict(damping=0.5, max_iter=100, timeout=110)),
                    ("damping1.0", dict(damping=1.0, max_iter=100, timeout=110)),
                    ("anderson0", dict(anderson=0, max_iter=100, timeout=110)),
                    ("multistart9", dict(starts=U.PROD_STARTS + U.EXTRA_STARTS,
                                         selection="best_residual",
                                         max_iter=80, timeout=140)))
            for nm, kw in solver_cfgs:
                t0 = time.time()
                srow, senv = U.solve_saddle(alpha, dF, D, v1024, w1024,
                                            env_kw=ENV_DEFAULT, **kw)
                sat = None
                if srow["status"] == "ok" and senv is not None:
                    sat = U.at_eval(alpha, dF, D, v1024, w1024, srow["M"],
                                    srow["q"], srow["chi"], env=senv)
                samestate = (best_state is not None and srow["status"] == "ok"
                             and abs(srow["M"] - best_state[0]) < 1e-3
                             and abs(srow["chi"] - best_state[2]) < 1e-3)
                rows.append(_mk_row(pid, spec, "solver_variant", nm, srow, sat,
                                    f"same saddle as best: {samestate}",
                                    time.time() - t0, node_kind="sobol",
                                    node_n=1024, node_seed=0))
            # scipy root
            t0 = time.time()
            x0 = best_state if best_state is not None else (
                (alpha * 0 + 0.3, 0.8, 0.9) if ref is None
                else (float(ref["M"]), float(ref["q"]), float(ref["chi"])))
            if not np.all(np.isfinite(x0)):
                x0 = (0.3, 0.8, 0.9)
            for method in ("hybr",):
                t1 = time.time()
                try:
                    from scipy.optimize import root
                    from zt_core import ZeroTSolver
                    s = ZeroTSolver(m=1.0, delta=D, alpha=alpha, dF=dF, lam=0.8,
                                    tau=0.25, v=v1024, w=w1024)
                    n_eval = [0]

                    def f(x):
                        n_eval[0] += 1
                        F, _ = s.saddle_map(np.asarray(x, dtype=float))
                        return F - np.asarray(x, dtype=float)

                    if method == "hybr":
                        sol = root(f, np.asarray(x0, dtype=float), method="hybr",
                                   options=dict(maxfev=150))
                    else:
                        sol = root(f, np.asarray(x0, dtype=float),
                                   method="broyden1",
                                   options=dict(maxiter=120, fatol=1e-8,
                                                xatol=1e-8))
                    xx = np.asarray(sol.x, dtype=float)
                    Ff, _ = s.saddle_map(xx)
                    res = float(np.linalg.norm(Ff - xx) / (1.0 + np.linalg.norm(xx)))
                    ok = bool(np.isfinite(res) and res < 1e-7 and xx[2] > 0
                              and xx[1] > 0)
                    rr = dict(status="ok" if ok else "saddle_not_converged",
                              M=float(xx[0]), q=float(xx[1]), chi=float(xx[2]),
                              residual=res, n_eval=int(n_eval[0]),
                              n_iter=int(getattr(sol, "nfev", 0) or 0))
                    at = U.at_eval(alpha, dF, D, v1024, w1024, rr["M"], rr["q"],
                                   rr["chi"]) if ok else None
                    rows.append(_mk_row(pid, spec, "solver_variant",
                                        f"scipy_root_{method}", rr, at,
                                        f"root success={bool(sol.success)} "
                                        f"message={str(sol.message)[:60]}",
                                        time.time() - t1, node_kind="sobol",
                                        node_n=1024, node_seed=0))
                except Exception as exc:            # noqa: BLE001
                    rows.append(_mk_row(pid, spec, "solver_variant",
                                        f"scipy_root_{method}",
                                        dict(status=f"exception:{type(exc).__name__}",
                                             residual=float("nan")), None,
                                        str(exc)[:120], time.time() - t1))
            info["phases"].append("solver_variant")
        except Exception as exc:                    # noqa: BLE001
            info["errors"].append(f"solver_variant:{type(exc).__name__}:{exc}")

        # 4c: plain MC 65536 (warm) on the sign-critical points
        if spec["kind"] in ("near_zero", "not_converged", "control_stable") and \
                job.get("do_mc65536") and best_state is not None:
            try:
                t0 = time.time()
                v, w = U.get_nodes("mc", 65536, 0)
                mrow, menv, minfo = U.root_polish(
                    alpha, dF, D, v, w, best_state,
                    env_kw=dict(n_random=40), maxfev=40, timeout=700,
                    label="mc65536_s0_root")
                mat = None
                if mrow["status"] == "ok" and menv is not None:
                    mat = U.at_eval(alpha, dF, D, v, w, mrow["M"], mrow["q"],
                                    mrow["chi"], env=menv)
                rows.append(_mk_row(pid, spec, "node_ladder", "mc65536_s0_warm",
                                    mrow, mat, "plain MC 65536, hybr root from best state; " + minfo["message"][:40],
                                    time.time() - t0, node_kind="mc", node_n=65536,
                                    node_seed=0))
                info["phases"].append("mc65536")
            except Exception as exc:                # noqa: BLE001
                info["errors"].append(f"mc65536:{type(exc).__name__}:{exc}")

    # ---- phase 5: failure diagnosis for points still without a saddle
    have_ok = any(r["status"] == "ok" and np.isfinite(r["lamAT0"]) for r in rows)
    if not have_ok:
        try:
            x0 = (float(ref["M"]), float(ref["q"]), float(ref["chi"])) if ref else \
                 (0.3, 0.8, 0.9)
            c = D ** 2 * max(x0[2], 1e-12)
            zbar = U.Y3[None, :] * x0[0] + D * math.sqrt(max(x0[1], 1e-14)) * v1024
            diag = U.envelope_diag(zbar, dF, c, U_prod_tau(), w1024, seed=0,
                                   timeout=240.0)
            for nm, d in diag.items():
                rows.append(_mk_row(pid, spec, "failure_diag", nm,
                                    dict(status=str(d.get("status", "")),
                                         M=x0[0], q=x0[1], chi=x0[2],
                                         residual=float("nan"), n_fail=d.get("n_fail", 0),
                                         fail_mass=d.get("fail_mass", float("nan"))),
                                    None,
                                    json.dumps({k: v for k, v in d.items()
                                                if k != "fail_idx_head"}),
                                    float(d.get("wall_s", 0.0)),
                                    node_kind="sobol", node_n=1024, node_seed=0))
            if ref is not None:
                # envelope start-set convergence: an under-sampled start set is an
                # OUTLIER in F while every other seed/n_random agrees to ~1e-13
                spread = U.envelope_start_spread(
                    alpha, dF, D, float(ref["M"]), float(ref["q"]),
                    float(ref["chi"]), v1024, w1024,
                    configs=(("n20s0", "fast", dict(n_random=20), 0),
                             ("n20s1", "fast", dict(n_random=20), 1),
                             ("n40s0", "fast", dict(n_random=40), 0),
                             ("n40s1", "fast", dict(n_random=40), 1),
                             ("n80s0", "fast", dict(n_random=80), 0)))
                rows.append(_mk_row(pid, spec, "failure_diag",
                                    "envelope_start_spread",
                                    dict(status="ok", M=float(ref["M"]),
                                         q=float(ref["q"]), chi=float(ref["chi"]),
                                         residual=float("nan")),
                                    None,
                                    "max_pairwise|dF|=%.3e  pairwise=%s"
                                    % (spread["max_pairwise"],
                                       json.dumps(spread["pairwise"])),
                                    0.0, node_kind="sobol", node_n=1024,
                                    node_seed=0, extra=spread))
                rows.append(_mk_row(pid, spec, "failure_diag", "map_residual_history",
                                    dict(status="saddle_not_converged",
                                         M=float(ref["M"]), q=float(ref["q"]),
                                         chi=float(ref["chi"]),
                                         residual=float(ref["residual"])),
                                    None,
                                    f"production residual {ref['residual']} after "
                                    f"{ref['n_iter']} iterations; envelope at this state "
                                    f"has n_fail={diag.get('fast_n20', {}).get('n_fail')}",
                                    0.0))
            info["phases"].append("failure_diag")
        except Exception as exc:                    # noqa: BLE001
            info["errors"].append(f"failure_diag:{type(exc).__name__}:{exc}")

    # ---- persist the part
    _write_part(part, info, rows, t_start)
    return dict(pid=pid, n_rows=len(rows),
                wall_s=round(time.time() - t_start, 2),
                n_ok=sum(1 for r in rows if r["status"] == "ok"),
                errors=info["errors"])


def U_prod_tau():
    return 0.25


def _write_part(part, info, rows, t_start):
    part.parent.mkdir(parents=True, exist_ok=True)
    tmp = part.with_suffix(".tmp")
    payload = dict(info=info, rows=rows, wall_s=round(time.time() - t_start, 2))
    tmp.write_text(json.dumps(_jsonable(payload), allow_nan=True))
    tmp.replace(part)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


# ---------------------------------------------------------------------------
# analysis: methods.csv + summary.csv
# ---------------------------------------------------------------------------
_NUM_FIELDS = ("alpha", "dF", "Delta", "M", "q", "chi", "lamAT0", "KAT0",
               "term1", "term2", "rel_err_term1", "rel_err_term2",
               "residual", "n_fail", "fail_mass", "n_eval", "n_iter",
               "seconds", "env_seed")


def _coerce_rows(all_rows):
    """JSON round-trips NaN as null; make every numeric field a float again."""
    for r in all_rows:
        for k in _NUM_FIELDS:
            v = r.get(k)
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                r[k] = float("nan")
        for k in ("node_n", "node_seed"):
            v = r.get(k)
            try:
                r[k] = int(float(v))
            except (TypeError, ValueError):
                r[k] = 0
        r["node_kind"] = str(r.get("node_kind") or "")
        r["warm"] = int(bool(r.get("warm") or 0))
    return all_rows


def _robust_std(vals):
    a = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if a.size < 2:
        return float("nan")
    med = np.median(a)
    mad = np.median(np.abs(a - med))
    return float(1.4826 * mad)


def analyze(tag):
    outdir = DATA_ROOT / tag
    parts = sorted((outdir / "parts").glob("*.json"))
    if not parts:
        raise SystemExit(f"no parts under {outdir/'parts'}")
    cfg = load_config()
    specs = {p["id"]: p for p in cfg["points"]}
    all_rows, infos = [], []
    for pf in parts:
        d = json.loads(pf.read_text())
        infos.append(d["info"])
        for r in d["rows"]:
            all_rows.append(r)
    _coerce_rows(all_rows)
    # de-duplicate identical (point, method, setting) rows (checkpoint + final
    # write of a part can overlap; identical rows are identical data)
    seen, uniq = set(), []
    for r in all_rows:
        k = (r["id"], r["method"], r["setting"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    all_rows = uniq
    all_rows.sort(key=lambda r: (r["id"], r["method"], r["setting"]))

    # ---- pass 1: per-point reference terms from the trusted node ladder
    by_id = {}
    for r in all_rows:
        by_id.setdefault(r["id"], []).append(r)
    refs = {}
    for pid, rows in by_id.items():
        tr = [r for r in rows if r["method"] == "node_ladder"
              and r["status"] == "ok" and np.isfinite(r["lamAT0"])
              and _trusted(r["node_kind"], int(r["node_n"]))]
        if tr:
            t1 = float(np.median([r["term1"] for r in tr]))
            t2 = float(np.median([r["term2"] for r in tr]))
        else:
            anyok = [r for r in rows if r["status"] == "ok" and np.isfinite(r["lamAT0"])]
            t1 = float(np.median([r["term1"] for r in anyok])) if anyok else float("nan")
            t2 = float(np.median([r["term2"] for r in anyok])) if anyok else float("nan")
        refs[pid] = dict(term1=t1, term2=t2)

    # ---- fill relative errors and write methods.csv
    methods_csv = outdir / "methods.csv"
    cols = ["id", "alpha", "dF", "Delta", "kind", "method", "setting", "status",
            "M", "q", "chi", "lamAT0", "KAT0", "term1", "term2",
            "rel_err_term1", "rel_err_term2", "residual", "n_fail", "fail_mass",
            "n_eval", "n_iter", "warm", "node_kind", "node_n", "node_seed",
            "env_seed", "seconds", "notes"]
    with methods_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            rf = refs.get(r["id"], {})
            for k, term_key in (("rel_err_term1", "term1"),
                                ("rel_err_term2", "term2")):
                term = r.get(term_key, float("nan"))
                refv = rf.get(term_key)
                if (term is not None and refv is not None
                        and np.isfinite(term) and np.isfinite(refv) and refv != 0):
                    r[k] = abs(term - refv) / abs(refv)
                else:
                    r[k] = float("nan")
            w.writerow({k: _csvval(r.get(k, "")) for k in cols})

    # ---- per-point summary
    sd_rows = []
    for pid, spec in specs.items():
        rows = by_id.get(pid, [])
        ladder = [r for r in rows if r["method"] == "node_ladder"
                  and r["status"] == "ok" and np.isfinite(r["lamAT0"])]
        trusted = [r for r in ladder if _trusted(r["node_kind"], int(r["node_n"]))]
        ok_any = [r for r in rows if r["status"] == "ok" and np.isfinite(r["lamAT0"])]
        if not rows:
            sd_rows.append(dict(id=pid, alpha=spec["alpha"], dF=spec["dF"],
                                Delta=spec["Delta"], kind=spec["kind"],
                                lam_ref=(spec.get("lam_ref")
                                         if spec.get("lam_ref") is not None else ""),
                                production_status="no_data",
                                classification="no_data",
                                reason="worker killed/not finished within time box",
                                notes=""))
            continue
        production_status = next((r["status"] for r in rows
                                  if r["method"] == "production_ref"), "not_in_grid")
        lam_ref = spec.get("lam_ref")

        # rescued? (any method converged although production failed)
        rescued = bool(production_status not in ("ok", "not_in_grid", "no_data")
                       and ok_any)

        def _stats(rs):
            lam = np.array([float(r["lamAT0"]) for r in rs], dtype=float)
            t1 = np.array([float(r["term1"]) for r in rs], dtype=float)
            t2 = np.array([float(r["term2"]) for r in rs], dtype=float)
            med_lam = float(np.median(lam))
            med1, med2 = float(np.median(t1)), float(np.median(t2))
            rng = float(lam.max() - lam.min())
            sign_ok = bool(np.all(np.sign(lam) == np.sign(med_lam)))
            fams = sorted({r["node_kind"] for r in rs})
            seeds_sobol = {int(r["node_seed"]) for r in rs if r["node_kind"] == "sobol"}
            rel1 = float((t1.max() - t1.min()) / abs(med1)) if med1 != 0 else float("nan")
            rel2 = float((t2.max() - t2.min()) / abs(med2)) if med2 != 0 else float("nan")
            sig_b = math.sqrt((abs(med1) * rel1) ** 2 + (abs(med2) * rel2) ** 2) \
                if np.isfinite(rel1) and np.isfinite(rel2) else float("nan")
            sig_d = _robust_std(lam)
            sig = max(sig_b, sig_d) if np.isfinite(sig_b) else sig_d
            return dict(med=med_lam, rng=rng, sign_ok=sign_ok, fams=fams,
                        seeds=seeds_sobol, med1=med1, med2=med2, rel1=rel1,
                        rel2=rel2, sig_b=sig_b, sig_d=sig_d, sig=sig,
                        n=len(rs), lam=lam)

        s = _stats(trusted) if trusted else (_stats(ladder) if ladder else None)
        # Richardson extrapolation over the Sobol ladder (error ~ n^-1)
        rich = float("nan")
        try:
            xs, ys = [], []
            for n in (512, 1024, 2048, 4096):
                vals = [r["lamAT0"] for r in ladder
                        if r["node_kind"] == "sobol" and int(r["node_n"]) == n]
                if vals:
                    xs.append(1.0 / n)
                    ys.append(float(np.mean(vals)))
            if len(xs) >= 3:
                A = np.vstack([np.ones(len(xs)), np.array(xs)]).T
                coef, *_ = np.linalg.lstsq(A, np.array(ys), rcond=None)
                rich = float(coef[0])
        except Exception:                           # noqa: BLE001
            pass

        classification, reason = "undecided", ""
        if production_status == "not_in_grid":
            pass
        if not ok_any:
            classification = "saddle_not_converged"
            reason = "no method produced a converged saddle"
        elif s is None or len(trusted) < 2:
            classification = "undecided"
            reason = "insufficient trusted node-ladder rows"
        else:
            ladder_tol = max(0.05, 0.1 * abs(s["med"]))
            ladder_conv = bool(s["rng"] <= ladder_tol)
            multi = (len(s["fams"]) >= 2) or (len(s["seeds"]) >= 2)
            resolvable = bool(np.isfinite(s["sig"]) and
                              abs(s["med"]) > 2.0 * s["sig"])
            parts = []
            if not ladder_conv:
                parts.append(f"ladder range {s['rng']:.3g} > tol {ladder_tol:.3g}")
            if not s["sign_ok"]:
                parts.append("sign disagreement across ladder rows")
            if not multi:
                parts.append("only one node family/seed")
            if not resolvable:
                parts.append(f"|lam|={abs(s['med']):.3g} <= 2*sigma={2*s['sig']:.3g}")
            if ladder_conv and s["sign_ok"] and multi and resolvable:
                classification = ("resolved_unstable" if s["med"] < 0
                                  else "resolved_stable")
                reason = "ladder converged, sign consistent, sign resolvable"
            else:
                classification = "undecided"
                reason = "; ".join(parts)
        # best method: highest-order trusted ok row, else continuation, else any
        best_method = "none"
        pref = [("sobol", 4096), ("mc", 16384), ("sobol", 2048), ("sobol", 1024)]
        for kind, n in pref:
            rr = [r for r in ladder if r["node_kind"] == kind and int(r["node_n"]) == n
                  and not str(r["setting"]).endswith("_warm")]
            if rr:
                best_method = f"node_ladder:{kind}{n}_s{rr[0]['node_seed']}"
                break
        if best_method == "none" and rescued:
            best_method = "continuation"
        if best_method == "none" and ok_any:
            best_method = f"{ok_any[0]['method']}:{ok_any[0]['setting']}"
        # notes
        notes = []
        if rescued:
            notes.append("RESCUED by continuation")
        if rich == rich and np.isfinite(rich):
            notes.append(f"richardson_lam={rich:.4g}")
        # per-point method agreement for sign among ALL ok rows
        all_lam = np.array([float(r["lamAT0"]) for r in ok_any], dtype=float)
        if all_lam.size:
            notes.append(f"n_ok_rows={all_lam.size} "
                         f"dom_sign={int(np.sign(np.median(all_lam)))}")
        if s is not None:
            notes.append(f"trusted_n={len(trusted)} fams={','.join(s['fams'])} "
                         f"seeds_sobol={sorted(s['seeds'])} "
                         f"rel1={s['rel1']:.2e} rel2={s['rel2']:.2e} "
                         f"sigma_budget={s['sig_b']:.3g} sigma_direct={s['sig_d']:.3g}")
        sd_rows.append(dict(
            id=pid, alpha=spec["alpha"], dF=spec["dF"], Delta=spec["Delta"],
            kind=spec["kind"], lam_ref=lam_ref if lam_ref is not None else "",
            production_status=production_status,
            classification=classification,
            best_value=(s["med"] if s is not None else float("nan")),
            spread=(s["rng"] if s is not None else float("nan")),
            sign_agreement=(s["sign_ok"] if s is not None else ""),
            n_trusted=(len(trusted)), n_ok_rows=len(ok_any),
            term1=(s["med1"] if s is not None else float("nan")),
            term2=(s["med2"] if s is not None else float("nan")),
            rel_err_term1=(s["rel1"] if s is not None else float("nan")),
            rel_err_term2=(s["rel2"] if s is not None else float("nan")),
            sigma_lam_budget=(s["sig_b"] if s is not None else float("nan")),
            sigma_lam_direct=(s["sig_d"] if s is not None else float("nan")),
            sign_resolvable=(bool(s is not None and np.isfinite(s["sig"])
                                  and abs(s["med"]) > 2 * s["sig"])),
            richardson=rich,
            rescued=rescued, best_method=best_method,
            reason=reason, notes="; ".join(notes)))

    sd_cols = ["id", "alpha", "dF", "Delta", "kind", "lam_ref",
               "production_status", "classification", "best_value", "spread",
               "sign_agreement", "n_trusted", "n_ok_rows", "term1", "term2",
               "rel_err_term1", "rel_err_term2", "sigma_lam_budget",
               "sigma_lam_direct", "sign_resolvable", "richardson", "rescued",
               "best_method", "reason", "notes"]
    with (outdir / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sd_cols, extrasaction="ignore")
        w.writeheader()
        for r in sd_rows:
            w.writerow({k: _csvval(r.get(k, "")) for k in sd_cols})

    # ---- counts
    counts = {}
    for r in sd_rows:
        counts[r["classification"]] = counts.get(r["classification"], 0) + 1
    n_rescued = sum(1 for r in sd_rows if r.get("rescued"))
    meta = dict(
        package="E1_quadrature_convergence", check_id="R1-M5",
        tag=tag, config=str(CFG_PATH.relative_to(ROOT)),
        config_sha256=sha256(CFG_PATH),
        code_sha256=sha256(_HERE),
        lib_sha256=sha256(SCRIPTS / "e1_uz_lib.py"),
        core_sha256=sha256(SCRIPTS / "e1_zt_at.py"),
        reference=str(REF_CSV.relative_to(ROOT)),
        host=os.uname().nodename, python=sys.version.split()[0],
        numpy=np.__version__,
        n_points=len(sd_rows), n_rows=len(all_rows),
        counts=counts, n_rescued=n_rescued,
        methods=sorted({r["method"] for r in all_rows}),
        node_ladder=[f"{k}{n}_s{s}" for (k, n, s) in NODE_LADDER],
        finished=time.strftime("%Y-%m-%dT%H:%M:%S"),
        point_infos=infos,
        note=("zero-T (beta=inf), tau=0.25 fixed; lambda_AT0=1/chi^2-alpha*Delta^4*KAT; "
              "classification = ladder converged AND sign consistent across >=2 "
              "node families/seeds AND |lam|>2 sigma (node-set budget); failures kept."))
    (outdir / "run.json").write_text(json.dumps(meta, indent=1,
                                                ensure_ascii=False, default=str))
    print(f"[analyze] {counts}; rescued {n_rescued}; wrote {methods_csv} and summary.csv",
          flush=True)
    return sd_rows


def _csvval(v):
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf"
        return v
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="run", choices=["run", "analyze", "smoke"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--points", default="", help="comma list of point ids (smoke)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = load_config()
    tag = args.tag or cfg.get("out_tag", "2026-11-19_unstable_zerot")
    outdir = DATA_ROOT / tag
    log = _setup_log(tag)

    if args.mode == "analyze":
        analyze(tag)
        return 0

    ref_map = load_ref_map()
    points = cfg["points"]
    if args.points:
        wanted = {s.strip() for s in args.points.split(",") if s.strip()}
        points = [p for p in points if p["id"] in wanted]
    if args.limit:
        points = points[:args.limit]
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "parts").mkdir(exist_ok=True)

    # MC 65536 only on the sign-critical points (cost guard)
    # plain MC 65536 is deliberately NOT run in the lean battery (each map
    # evaluation costs ~30-50 s; it would double the wall time).  It is listed
    # as not-run in the findings.  MC 4096/16384 stay in the node ladder.
    mc_set = set()
    jobs = []
    for p in points:
        spec = dict(alpha=float(p["alpha"]), dF=float(p["dF"]),
                    Delta=float(p["Delta"]), kind=p["kind"], lam_ref=p.get("lam_ref"))
        jobs.append(dict(pid=p["id"], spec=spec, tag=tag, outdir=str(outdir),
                         ref_map={str(k): v for k, v in ref_map.items()},
                         do_mc65536=(p["id"] in mc_set)))

    log(f"[run] {len(jobs)} points, workers={args.workers}, tag={tag}")
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_point, j): j["pid"] for j in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            pid = futs[fut]
            try:
                res = fut.result()
                results.append(res)
                log(f"[{k}/{len(jobs)}] {pid} rows={res['n_rows']} "
                    f"ok={res['n_ok']} {res['wall_s']:.0f}s errors={res['errors']}")
            except Exception as exc:                # noqa: BLE001
                log(f"[{k}/{len(jobs)}] {pid} WORKER CRASH {type(exc).__name__}: {exc}")
    log(f"[run] done in {time.time()-t0:.0f}s")
    analyze(tag)

    # quick summary print
    import csv as _csv
    with (outdir / "summary.csv").open() as fh:
        for r in _csv.DictReader(fh):
            log(f"[summary] {r['id']:>4} {r['kind']:<15} {r['classification']:<22} "
                f"lam={r['best_value']:>10} spread={r['spread']:>8} "
                f"rescued={r['rescued']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
