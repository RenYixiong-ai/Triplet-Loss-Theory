"""Continue Figure 6 from the saved profiles. Keep the original first crossings.

Run with one BLAS thread per worker. The predictor uses the same frozen
quadrature as the reference implementation. Only reference-verified states
can enter the sign test. Each job writes its own append-only checkpoint.
"""
import argparse
import csv
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import root

import e1_zt_trace_at_line as ref
from e1_zt_predict import trial_envelope


CONF = Path(__file__).resolve().parents[1] / "config" / "zt_at_extension_20261227.json"
FIELDS = ref.PROFILE_FIELDS + ["stage", "method", "seconds", "evaluations"]


def read(path):
    with path.open() as fh:
        return list(csv.DictReader(fh))


def key(row):
    return float(row["alpha"]), float(row["dF"])


def state(row):
    return np.array([float(row[k]) for k in ("M", "q", "chi")])


def solve(a, f, d, x0, v, w, backup, cfg, stage):
    start = time.monotonic()
    s = ref.ZeroTSolver(m=ref.MODEL["m"], delta=d, alpha=a, dF=f,
                        lam=ref.MODEL["lam"], tau=ref.MODEL["tau"],
                        v=v, w=w, env_seed=0, env_kw=ref.ENV_KW)
    row = dict(alpha=a, dF=f, Delta=d, M=np.nan, q=np.nan, chi=np.nan,
               status="saddle_not_converged", lamAT0=np.nan, residual=np.inf,
               n_iter=0, stage=stage, method="failed")

    def verify(x, method):
        if not (np.isfinite(x).all() and x[1] > 1e-14 and x[1] >= x[0]**2-1e-10
                and x[2] > 1e-10):
            return False
        # No acceleration in the verification step or replicon evaluation.
        y, obs = s.saddle_map(x)
        res = np.linalg.norm(y-x)/(1+np.linalg.norm(x))
        if not obs["map_ok"] or not res < ref.TOL:
            return False
        at = ref._lam0(*x, d, a, f, v, w)
        if at["status"] != "ok" or not math.isfinite(at["lamAT0"]):
            return False
        row.update(M=x[0], q=x[1], chi=x[2], lamAT0=at["lamAT0"],
                   residual=res, status="ok", method=method)
        return True

    def residual(x):
        y, _ = s.saddle_map(x)
        return y-x if np.isfinite(y).all() else np.full(3, 1e3)

    # Fixed-point continuation first. If the iteration stalls, polish the
    # nearby root and retry with damping before considering a cold restart.
    for damping in (1., .5):
        with patch("zt_quad.envelope_fast", trial_envelope):
            trial = s.solve(x0, max_iter=cfg["warm_iterations"], tol=ref.TOL,
                            damping=damping)
        row["n_iter"] += trial["n_iter"]
        if trial["converged"] and verify(np.array(trial["x"]), f"continued_{damping}"):
            break
        guess = trial["x"] if trial["obs"]["physical"] else x0
        with patch("zt_quad.envelope_fast", trial_envelope):
            sol = root(residual, guess, method="hybr",
                       options={"eps": 1e-12, "maxfev": cfg["polish_evaluations"]})
        if np.linalg.norm(sol.fun) < ref.TOL*(1+np.linalg.norm(sol.x)):
            if verify(sol.x, f"polished_{damping}"):
                break
    else:
        # The old trace also uses cold restarts. Use only a checked root at
        # the same parameters and explicitly record any switch of initial state.
        if backup is None or not verify(backup, "grid_restart"):
            with patch("zt_quad.envelope_fast", trial_envelope):
                sol = root(residual, x0, method="hybr",
                           options={"eps": 1e-12, "maxfev": cfg["polish_evaluations"]})
            verify(sol.x, "local_root")
    row.update(seconds=round(time.monotonic()-start, 3), evaluations=s.n_eval)
    return row


def run_line(cfg, a, f, previous, grid, out):
    path = out / "checkpoints" / f"a{a:g}_f{f:g}.csv"
    cache = {(r["stage"], float(r["Delta"])): r for r in read(path)} if path.exists() else {}
    v, w = ref.core.make_nodes(**ref.NODE)
    def sample(d, prev, stage):
        if (stage, d) in cache:
            return cache[stage, d]
        r = solve(a, f, d, state(prev), v, w, grid.get(d), cfg, stage)
        with path.open("a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            if fh.tell() == 0:
                writer.writeheader()
            writer.writerow(r)
        return r

    n = round((cfg["delta_max"]-ref.D1)/ref.DSTEP)
    for i in range(1, n+1):
        d = round(ref.D1 + i*ref.DSTEP, 6)
        curr = sample(d, previous, "grid")
        if curr["status"] != "ok":
            continue
        if float(curr["lamAT0"]) * float(previous["lamAT0"]) <= 0:
            lo, hi = previous, curr
            for _ in range(cfg["bisections"]):
                mid = .5*(float(lo["Delta"])+float(hi["Delta"]))
                rr = sample(mid, lo, "bisection")
                if rr["status"] != "ok":
                    return "unresolved_bracket"
                if float(rr["lamAT0"])*float(lo["lamAT0"]) > 0:
                    lo = rr
                else:
                    hi = rr
            return "crossed"
        previous = curr
    return "complete" if curr["status"] == "ok" else "incomplete"


def inputs(cfg):
    summaries, profiles = {}, {}
    for tag in cfg["inputs"]:
        path = ref.DATA_ROOT / tag
        meta = json.loads((path / "run.json").read_text())
        for name, expected in (("model", ref.MODEL), ("tol", ref.TOL), ("node", ref.NODE),
                               ("env_kw", ref.ENV_KW), ("dstep", ref.DSTEP),
                               ("delta_window", [ref.D0, ref.D1])):
            if meta[name] != expected:
                raise ValueError(f"Incompatible {name} in {tag}")
        for r in read(path / "zt_at_line.csv"):
            if key(r) in summaries:
                raise ValueError("Duplicate input trace")
            summaries[key(r)] = r
        for r in read(path / "zt_at_line_profile.csv"):
            profiles.setdefault(key(r), []).append(r)
    return summaries, profiles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONF)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    out = ref.DATA_ROOT / cfg["tag"]
    if (out / "run.json").exists():
        raise SystemExit("Use a new tag for a new run")
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    spec = out / "config.json"
    if spec.exists() and json.loads(spec.read_text()) != cfg:
        raise SystemExit("Cannot reuse checkpoints with different settings")
    spec.write_text(json.dumps(cfg, indent=2))
    summaries, profiles = inputs(cfg)
    grid = {}
    for r in read(ref.DATA_ROOT / cfg["fallback_grid"] / "zerot_at_grid.csv"):
        if r["AT_status"] == "ok":
            grid.setdefault(key(r), {})[float(r["Delta"])] = state(r)
    jobs = [k for k, r in summaries.items() if r["status"] != "crossed"]
    print(time.strftime("%FT%T"), len(jobs), "traces to extend", flush=True)
    with ProcessPoolExecutor(cfg["workers"]) as pool:
        pending = {}
        for a, f in sorted(jobs, reverse=True):
            prev = max((r for r in profiles[a, f] if r["status"] == "ok"),
                       key=lambda r: float(r["Delta"]))
            job = pool.submit(run_line, cfg, a, f, prev, grid.get((a, f), {}), out)
            pending[job] = a, f
        for job in as_completed(pending):
            print(time.strftime("%FT%T"), pending[job], job.result(), flush=True)


if __name__ == "__main__":
    main()
