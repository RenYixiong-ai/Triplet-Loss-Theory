"""Shared helpers for the RS zero-temperature / beta-convergence task.

Notation contract (authoritative source: publication/physica_a_submission/main.tex,
Eqs. (zeroT_scaling)-(zeroT_saddle), version read 2026-09-21):

    M    : class-mean alignment order parameter (M >= 0 convention)
    Q    : SELF-overlap (diagonal), Q >= q >= M^2
    q    : inter-replica overlap
    chi  : beta (Q - q),  the zero-temperature susceptibility (O(1) as beta -> inf)

The vendored finite-beta solver (scripts/vendor/rs_core.py) uses the OPPOSITE
letters for the two overlaps (its 'q' is the self-overlap, its 'Q' is the
inter-replica overlap).  Every record written by this package stores Q/q in the
main.tex convention; the mapping is applied in exactly two places
(finite_record() below and nothing else).

All paths resolve against this task directory; configurable output paths are
boundary-checked so that nothing can be written outside it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
VENDOR = HERE / "vendor"
DATA = TASK / "data"
LOGS = TASK / "logs"
OUT = TASK / "output"
CONFIG = TASK / "config"
TMP = TASK / "tmp"

for _d in (DATA, LOGS, OUT, CONFIG, TMP, TMP / "matplotlib", TMP / "cache"):
    _d.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("MPLCONFIGDIR", str(TMP / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(TMP / "cache"))
os.environ.setdefault("TMPDIR", str(TMP))
sys.dont_write_bytecode = True
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

# Workspace-local third-party libraries.  The execution sandbox of this machine
# forbids the named pipes that pip uses for its temporary directories, so
# matplotlib and its missing dependencies were installed by extracting the
# wheels into tmp/pylibs (see README section "Environment").  Appending (not
# inserting) keeps the interpreter's numpy/scipy in front.
_LIBS = TMP / "pylibs"
if _LIBS.is_dir() and str(_LIBS) not in sys.path:
    sys.path.append(str(_LIBS))

RES_TOL = 1e-10          # saddle acceptance threshold (PLAN section 4.2)
BETA_REF = 5.0           # lowest scanned beta: base restarts are physical there


# ---------------------------------------------------------------------------
# path safety
# ---------------------------------------------------------------------------
def within(path) -> Path:
    """Resolve *path* and refuse anything that escapes the task directory."""
    p = Path(path)
    if not p.is_absolute():
        p = TASK / p
    rp = Path(os.path.realpath(p))
    rt = Path(os.path.realpath(TASK))
    if rp != rt and rt not in rp.parents:
        raise SystemExit(f"refusing to write outside the task directory: {rp}")
    return rp


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(name="config.json") -> dict:
    with open(CONFIG / name) as fh:
        return json.load(fh)


def dump_json(obj, path):
    p = within(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=False, default=str)
    return p


# ---------------------------------------------------------------------------
# restart protocol (PLAN section 4.1)
# ---------------------------------------------------------------------------
def make_restarts(n: int, seed: int, beta_ref: float = BETA_REF) -> list[dict]:
    """Deterministic independent restart set, shared by every beta.

    Base variables (M0, q0_inter, chi0) are drawn in the physically admissible
    region M >= 0, q_self > q_inter >= M^2, chi > 0; the self-overlap at the
    reference (lowest) beta is q_self0 = q_inter0 + chi0/beta_ref, so that the
    SAME base triple is physical for every scanned beta >= beta_ref.  The
    composition (weak alignment / strong alignment / generic) is fixed by the
    index blocks below and is recorded verbatim for every run.
    """
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        if k < 4:                       # weak-alignment block
            M0 = float(rng.uniform(0.005, 0.05))
        elif k < 6:                     # strong-alignment block
            M0 = float(rng.uniform(0.90, 1.20))
        else:                           # generic block
            M0 = float(rng.uniform(0.05, 0.90))
        qint0 = float(rng.uniform(M0 * M0 + 0.02, 1.6))
        chi0 = float(rng.uniform(0.15, 2.5))
        qself0 = qint0 + chi0 / beta_ref
        out.append(dict(restart_id=k, M0=M0, qint0=qint0, chi0=chi0,
                        qself0=qself0))
    return out


def finite_start(base: dict, beta: float):
    """(M0, q_self0, q_inter0) at inverse temperature *beta*."""
    return np.array([base["M0"], base["qself0"],
                     base["qself0"] - base["chi0"] / beta], dtype=float)


# ---------------------------------------------------------------------------
# finite-beta solver wrapper (vendored rs_core, Laplace-matched Gauss-Hermite)
# ---------------------------------------------------------------------------
def recheck_finite(core, x):
    """Recompute the full RS map at *x*; return (residual, F)."""
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)):
        return math.inf, None
    F, _ = core.rs_map(x)
    if F is None or not np.all(np.isfinite(F)):
        return math.inf, None
    return float(np.linalg.norm(F - x) / (1.0 + np.linalg.norm(x))), F


FINITE_FIELDS = [
    "run_id", "point_id", "delta", "dF", "alpha", "m", "lam", "tau",
    "beta", "n_v", "n_u", "tol", "max_iter", "damping", "anderson",
    "restart_seed", "restart_id", "M0", "qself0", "qint0", "chi0",
    "status", "failure", "iterations", "flipped",
    "n_attempts", "solver_mode", "status_first", "res_first",
    "M", "Qself", "qinter", "chi", "A", "KAT", "lamAT",
    "kappa", "accuracy", "Dminus2", "Dplus2",
    "res_solver", "res_final", "physical", "accepted", "branch_raw", "wall_s",
]


def solve_finite_one(job: dict) -> dict:
    """One cold-started finite-beta RS solve; full record returned."""
    from rs_core import Params, RSCore

    t0 = time.time()
    x0 = finite_start(job, job["beta"])
    p = Params(m=job["m"], beta=job["beta"], lam=job["lam"], tau=job["tau"],
               alpha=job["alpha"], dF=job["dF"], delta=job["delta"],
               n_v=job["n_v"], n_u=job["n_u"])
    core = RSCore(p)
    # Documented solver protocol for ONE independent restart: first try Anderson
    # acceleration; if that fails, repeat the SAME initial state with plain
    # damped Picard (and, if needed, a smaller damping and a longer budget).
    # The initial state - the physical content of the restart - never changes;
    # the first attempt's diagnostics are kept in the record.
    if job.get("root_polish"):
        # Documented protocol of the low-accuracy extension (see solve_map_root):
        # Picard warm-up followed by a scipy hybrid root find on the same map.
        n_warm = int(job.get("root_warmup", 30))
        out = solve_map_root(core, x0, n_warm=n_warm,
                             maxfev=int(job.get("root_maxfev", 200)),
                             tol=job["tol"])
        mode = "picard" + str(n_warm) + "+root"
        n_att = 1
        first = dict(status=out.get("status", "failed"),
                     residual=float(out.get("residual", np.nan)))
    else:
        protocol = [
            ("anderson", job["damping"], int(job["anderson"]), int(job["max_iter"])),
            ("picard", job["damping"], 0, int(job["max_iter"])),
            ("picard_small", 0.25, 0, 2 * int(job["max_iter"])),
        ]
        out, first, mode, n_att = None, None, "", 0
        for mode_i, damp, and_, mit in protocol:
            n_att += 1
            out = core._solve_once(x0=x0, tol=job["tol"], max_iter=mit,
                                   damping=damp, anderson=and_)
            if first is None:
                first = dict(status=out.get("status", "failed"),
                             residual=float(out.get("residual", np.nan)))
            mode = mode_i
            if out.get("status") == "converged":
                break
    wall = time.time() - t0

    rec = {k: job.get(k, np.nan) for k in FINITE_FIELDS}
    rec.update(dict(delta=job["delta"], dF=job["dF"], alpha=job["alpha"],
                    m=job["m"], lam=job["lam"], tau=job["tau"],
                    beta=job["beta"], n_v=job["n_v"], n_u=job["n_u"],
                    tol=job["tol"], max_iter=job["max_iter"],
                    damping=job["damping"], anderson=job["anderson"],
                    restart_seed=job["restart_seed"],
                    restart_id=job["restart_id"], M0=job["M0"],
                    qself0=job["qself0"], qint0=job["qint0"],
                    chi0=job["chi0"], wall_s=wall))

    # rs_core letters -> main.tex letters
    M, Qself, qinter = float(out.get("M", np.nan)), float(out.get("q", np.nan)), \
        float(out.get("Q", np.nan))
    rec.update(dict(status=out.get("status", "failed"),
                    iterations=int(out.get("iterations", 0)),
                    flipped=bool(out.get("flipped", False)),
                    n_attempts=int(n_att), solver_mode=mode,
                    status_first=first["status"], res_first=first["residual"],
                    M=M, Qself=Qself, qinter=qinter,
                    A=float(out.get("A", np.nan)),
                    KAT=float(out.get("KAT", np.nan)),
                    lamAT=float(out.get("lamAT", np.nan)),
                    kappa=float(out.get("kappa", np.nan)),
                    accuracy=float(out.get("accuracy", np.nan)),
                    Dminus2=float(out.get("Dminus2", np.nan)),
                    Dplus2=float(out.get("Dplus2", np.nan)),
                    res_solver=float(out.get("residual", np.nan))))

    chi = job["beta"] * (Qself - qinter) if np.isfinite(Qself) and np.isfinite(qinter) else np.nan
    rec["chi"] = chi
    res_final, _ = recheck_finite(core, [M, Qself, qinter])
    rec["res_final"] = res_final

    physical = bool(np.isfinite(M) and np.isfinite(Qself) and np.isfinite(qinter)
                    and np.isfinite(chi)
                    and Qself >= qinter - 1e-9 and qinter >= M * M - 1e-9
                    and chi > 0.0)
    rec["physical"] = physical
    if not np.isfinite(res_final):
        failure = "map_failed"
    elif res_final > RES_TOL:
        failure = "residual_above_tol"
    elif not physical:
        failure = "unphysical_state"
    else:
        failure = ""
    rec["failure"] = failure
    rec["accepted"] = bool(failure == "" and rec["status"] == "converged")
    rec["branch_raw"] = ("unresolved" if not np.all(np.isfinite([M, Qself, qinter]))
                         else ("M=0" if abs(M) < 1e-3 else "nontrivial"))
    return rec




def solve_map_root(core, x0, n_warm=30, maxfev=200, tol=1e-11):
    """Picard warm-up followed by a scipy hybrid root find on the SAME map.

    Documented iteration scheme of the low-accuracy extension (config_lowacc.json,
    solver.root_polish): the initial state is untouched, only the iteration
    scheme differs from rs_core's Andersson/Picard loop.  Returns an
    _solve_once-compatible record (status, residual, iterations, M, q, Q, ...).
    """
    from scipy.optimize import root as scipy_root

    calls = 0
    x = np.asarray(x0, dtype=float).copy()
    for _ in range(int(n_warm)):
        F, _st = core.rs_map(x)
        calls += 1
        if F is None or not np.all(np.isfinite(F)):
            break
        x = x + 0.5 * (F - x)

    def _G(xv):
        nonlocal calls
        calls += 1
        F, _st = core.rs_map(np.asarray(xv, dtype=float))
        if F is None or not np.all(np.isfinite(F)):
            return np.full(3, 1e6)
        return F - np.asarray(xv, dtype=float)

    sol = scipy_root(_G, x, method="hybr",
                     options={"maxfev": int(maxfev), "xtol": 1e-12})
    xf = np.asarray(sol.x, dtype=float) \
        if (sol.success and np.all(np.isfinite(sol.x))) else x
    F, st = core.rs_map(xf)
    rr = (float(np.linalg.norm(F - xf) / (1.0 + np.linalg.norm(xf)))
          if (F is not None and np.all(np.isfinite(F))) else np.inf)
    return core._finalize(xf, st or {}, rr, calls,
                          "converged" if rr <= tol else "max_iter")


# ---------------------------------------------------------------------------
# zero-temperature tau-envelope solver wrapper
# ---------------------------------------------------------------------------
ZEROT_FIELDS = [
    "run_id", "point_id", "delta", "dF", "alpha", "m", "lam", "tau",
    "n_gh", "tol", "max_iter", "damping", "anderson", "restart_seed",
    "restart_id", "M0", "q0", "chi0",
    "status", "failure", "iterations", "flipped", "n_fail", "root_polish", "root_success",
    "M", "q", "chi", "e0", "kappa", "accuracy", "Dminus2", "Dplus2",
    "res_iter", "res_final", "physical", "accepted", "branch_raw", "wall_s",
]


def recheck_zeroT(solver, x):
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)):
        return math.inf, None, {}
    F, obs = solver.saddle_map(x)
    if F is None or not np.all(np.isfinite(F)):
        return math.inf, None, obs or {}
    return float(np.linalg.norm(F - x) / (1.0 + np.linalg.norm(x))), F, obs


def solve_zeroT_one(job: dict) -> dict:
    """One cold-started zero-T tau-envelope solve (multi-start inside the
    envelope, independent restart outside), polished by a root find on the
    SAME deterministic map, then re-checked at the final state."""
    from scipy.optimize import root as scipy_root
    from zero_T_tau import ZeroTTauSolver
    from zero_T_core import observables

    t0 = time.time()
    x0 = np.array([job["M0"], job["q0"], job["chi0"]], dtype=float)
    solver = ZeroTTauSolver(m=job["m"], delta=job["delta"], alpha=job["alpha"],
                            dF=job["dF"], lam=job["lam"], tau=job["tau"],
                            use_gh=True, n_gh=job["n_gh"])
    x, conv, it, res_iter, obs = solver.solve(
        x0=x0, max_iter=job["max_iter"], tol=job["tol_iter"],
        damping=job["damping"], anderson=job["anderson"])

    # root polish on the same deterministic map (accepted protocol of
    # limit_zero/code/m1_beta_convergence.py)
    root_success = False
    root_used = False
    if np.all(np.isfinite(x)):
        def G(xv):
            F, _ = solver.saddle_map(np.asarray(xv, float))
            if F is None or not np.all(np.isfinite(F)):
                return np.full(3, 1e6)
            return F - np.asarray(xv, float)
        sol = scipy_root(G, np.asarray(x, float), method="hybr",
                         options={"maxfev": 200, "xtol": 1e-13})
        if sol.success and np.all(np.isfinite(sol.x)) and sol.x[1] > 0 and sol.x[2] > 0:
            x = np.asarray(sol.x, float)
            root_success = True
            root_used = True
    wall = time.time() - t0

    M, q, chi = (float(x[0]), float(x[1]), float(x[2])) if np.all(np.isfinite(x)) \
        else (np.nan, np.nan, np.nan)
    # sign convention M >= 0 (the map is equivariant under (M, Mhat) -> (-M, -Mhat),
    # so the flipped state is an equally exact fixed point); the residual is then
    # recomputed at the flipped state, exactly as for the finite-beta runs.
    flipped = False
    if np.isfinite(M) and M < 0.0:
        M = -M
        flipped = True
    res_final, F, obs2 = recheck_zeroT(solver, [M, q, chi])

    rec = {k: job.get(k, np.nan) for k in ZEROT_FIELDS}
    rec.update(dict(delta=job["delta"], dF=job["dF"], alpha=job["alpha"],
                    m=job["m"], lam=job["lam"], tau=job["tau"],
                    n_gh=job["n_gh"], tol=job["tol_iter"],
                    max_iter=job["max_iter"], damping=job["damping"],
                    anderson=job["anderson"], restart_seed=job["restart_seed"],
                    restart_id=job["restart_id"], M0=job["M0"], q0=job["q0"],
                    chi0=job["chi0"], wall_s=wall, root_polish=root_used,
                    root_success=root_success, iterations=int(it), flipped=flipped,
                    n_fail=int(obs2.get("n_fail", obs.get("n_fail", -1))),
                    e0=float(obs2.get("e0", np.nan))))
    # carry over the map-level failure diagnostics of the fixed-point stage
    map_status = obs.get("status", "")
    rec["status"] = ("converged" if np.isfinite(res_final) and res_final <= RES_TOL
                     else ("integration_failed" if map_status == "integration_failed"
                           else "unconverged"))
    rec.update(dict(M=M, q=q, chi=chi, res_iter=float(res_iter), res_final=res_final,
                    kappa=np.nan, accuracy=np.nan, Dminus2=np.nan, Dplus2=np.nan))

    if np.isfinite(res_final) and res_final <= RES_TOL:
        ob = observables(M, q, chi, job["m"], job["delta"], job["dF"],
                         job["alpha"], job["lam"])
        rec.update({k: float(ob[k]) for k in
                    ("kappa", "accuracy", "Dplus2", "Dminus2")})

    physical = bool(np.isfinite(M) and np.isfinite(q) and np.isfinite(chi)
                    and q >= M * M - 1e-9 and chi > 0.0)
    rec["physical"] = physical
    if not np.isfinite(res_final):
        failure = "map_failed"
    elif rec["n_fail"] > 0:
        failure = "integration_failed"
    elif res_final > RES_TOL:
        failure = "residual_above_tol"
    elif not physical:
        failure = "unphysical_state"
    else:
        failure = ""
    rec["failure"] = failure
    rec["accepted"] = bool(failure == "")
    rec["branch_raw"] = ("unresolved" if not np.all(np.isfinite([M, q, chi]))
                         else ("M=0" if abs(M) < 1e-3 else "nontrivial"))
    return rec


# ---------------------------------------------------------------------------
# generic parallel driver + CSV helpers
# ---------------------------------------------------------------------------
def run_jobs(worker, jobs, workers=1, progress=None):
    """Map *worker* over *jobs*, optionally in parallel (spawn-safe)."""
    if workers <= 1:
        out = []
        for i, j in enumerate(jobs):
            out.append(worker(j))
            if progress:
                progress(i + 1, len(jobs))
        return out
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(worker, jobs, chunksize=1))


def write_csv(path, rows, fields):
    import csv
    p = within(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    return p


def read_csv(path):
    import csv
    with open(within(path), newline="") as fh:
        return list(csv.DictReader(fh))

def write_meta_md(path, meta: dict, title: str = "Dataset metadata"):
    """Human-readable companion (.meta.md) for a data file (project convention)."""
    p = within(path)
    lines = [f"# {title}", ""]
    for k, v in meta.items():
        if isinstance(v, dict):
            lines.append(f"- {k}:")
            for kk, vv in v.items():
                lines.append(f"    - {kk}: {vv}")
        elif isinstance(v, (list, tuple)):
            lines.append(f"- {k}: {', '.join(str(x) for x in v)}")
        else:
            lines.append(f"- {k}: {v}")
    lines.append("")
    p.write_text("\n".join(lines), encoding="utf-8")
    return p
