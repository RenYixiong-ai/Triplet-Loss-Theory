"""Retry incomplete endpoints and test new sign brackets in both directions."""
import csv
import hashlib
import json
import platform
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numba
import numpy as np
import scipy
from scipy.optimize import root

from e1_extend_zt_at import CONF, FIELDS, inputs, read, ref, solve, state, trial_envelope


def D(row):
    return float(row["Delta"])


def lam(row):
    return float(row["lamAT0"])


def bracket(rows):
    good = sorted((r for r in rows if r["status"] == "ok"), key=D)
    return next(((x, y) for x, y in zip(good, good[1:]) if lam(x)*lam(y) < 0), None)


def refine(job):
    a, f, old, cfg, out = job
    name = f"a{a:g}_f{f:g}.csv"
    rows = old + read(out / "checkpoints" / name)
    if not bracket(rows) and D(rows[-1]) < cfg["delta_max"]:
        raise ValueError(f"Unfinished initial trace {name}")
    if not bracket(rows) and rows[-1]["status"] == "ok":
        return
    path = out / "checks" / name
    v, w = ref.core.make_nodes(**ref.NODE)
    cache = {(r["stage"], D(r)): r for r in read(path)} if path.exists() else {}

    def store(r):
        with path.open("a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            if fh.tell() == 0:
                writer.writeheader()
            writer.writerow(r)
        cache[r["stage"], D(r)] = r
        return r

    def retry(d, guesses, stage):
        if (stage, d) in cache:
            return cache[stage, d]
        t0 = time.monotonic()
        s = ref.ZeroTSolver(delta=d, alpha=a, dF=f, v=v, w=w,
                            env_seed=0, env_kw=ref.ENV_KW, **ref.MODEL)
        r = dict(alpha=a, dF=f, Delta=d, status="saddle_not_converged",
                 M=np.nan, q=np.nan, chi=np.nan, lamAT0=np.nan, residual=np.inf,
                 stage=stage, method="failed", n_iter=0)
        for i, guess in enumerate(guesses):
            with patch("zt_quad.envelope_fast", trial_envelope):
                fit = root(lambda x: s.saddle_map(x)[0]-x, guess, method="hybr",
                           options={"eps": 1.e-12, "maxfev": cfg["polish_evaluations"]})
            x = fit.x
            if (not np.linalg.norm(fit.fun) < ref.TOL*(1+np.linalg.norm(x))
                    or x[1] < x[0]**2-1.e-10 or x[2] <= 0):
                continue
            y, diag = s.saddle_map(x)
            residual = np.linalg.norm(x-y)/(1+np.linalg.norm(x))
            if not diag["map_ok"] or not residual < ref.TOL:
                continue
            at = ref._lam0(*x, d, a, f, v, w)
            if at["status"] == "ok" and np.isfinite(at["lamAT0"]):
                r.update(status="ok", M=x[0], q=x[1], chi=x[2], residual=residual,
                         lamAT0=at["lamAT0"], method=f"local_root_{i}")
                break
        r.update(seconds=round(time.monotonic()-t0, 3), evaluations=s.n_eval)
        return store(r)

    # Predict from the last two converged grid states. A guess alone is
    # never recorded as a saddle, even when no solution can be recovered.
    if not bracket(rows):
        good = [r for r in rows if r["status"] == "ok"]
        for d in sorted(D(r) for r in rows if D(r)>D(good[-1])):
            x, y = good[-2:]
            pred = state(y)+(state(y)-state(x))*(d-D(y))/(D(y)-D(x))
            guesses = [pred, state(y)]
            for m in [0., .025, -.025, .05, -.05]:
                guesses.append([m, pred[1], pred[2]])
            z = retry(d, guesses, "endpoint_retry")
            if z["status"] == "ok":
                rows.append(z)
                good.append(z)
                if bracket(rows):
                    break
        if not bracket(rows) and D(good[-1]) < cfg["delta_max"]:
            d = cfg["delta_max"]
            z = cache.get(("full_budget", d))
            if z is None:
                z = store(solve(a, f, d, state(good[-1]), v, w, None,
                                dict(cfg, warm_iterations=ref.MAX_ITER), "full_budget"))
            rows.append(z)
    if not bracket(rows):
        print(name, "last converged", max(D(r) for r in rows if r["status"]=="ok"), flush=True)
        return

    target = ref.DSTEP / 2**cfg["bisections"]
    for _ in range(cfg["bisections"]+3):
        lo, hi = bracket(rows)
        if D(hi)-D(lo) <= target*1.00001:
            break
        # A failed midpoint cannot be assigned a sign. Try alternate interior
        # points, retaining a verified opposite-sign pair throughout.
        for t in (.5, .25, .75):
            mid = D(lo) + t*(D(hi)-D(lo))
            guesses = [state(lo), state(hi), (1-t)*state(lo)+t*state(hi)]
            z = retry(mid, guesses, "bracket_retry")
            if z["status"] == "ok":
                rows.append(z)
                break
        else:
            break
    lo, hi = bracket(rows)
    forward = retry(D(hi), [state(lo)], "from_low")
    reverse = retry(D(lo), [state(hi)], "from_high")
    print(name, D(lo), D(hi), lam(lo), lam(hi), "direction checks",
          lam(forward), lam(reverse), flush=True)


def write_csv(path, fields, rows):
    with path.open("x", newline="") as fh:
        writer = csv.DictWriter(fh, fields)
        writer.writeheader()
        writer.writerows(rows)


def assemble(cfg, out, summary, profiles):
    """Build a figure input without changing the original solution files."""
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    combined, attempts = [], []
    for (a, f), r in sorted(summary.items()):
        base = profiles[a, f]
        saved = [dict(x, method="original", stage="grid") for x in base]
        if r["status"] != "crossed":
            name = f"a{a:g}_f{f:g}.csv"
            added = read(out / "checkpoints" / name)
            checks = out / "checks" / name
            if checks.exists():
                added.extend(read(checks))
            attempts.extend(added)
            for z in added:
                if z["status"] == "ok" and not (
                        float(z["residual"]) < ref.TOL and np.isfinite(lam(z))):
                    raise ValueError(f"Invalid state in {name}")
            saved += [z for z in added if z["stage"] not in ("from_low", "from_high")]
            ok = [z for z in saved if z["status"] == "ok"]
            r.update(n_solve=int(r["n_solve"])+len(added),
                     seconds=float(r["seconds"])+sum(float(z["seconds"]) for z in added),
                     max_residual=max([float(r["max_residual"])] +
                                      [float(z["residual"]) for z in ok]))
            pair = bracket(saved)
            if pair is None:
                if max(map(D, saved)) != cfg["delta_max"]:
                    raise ValueError(f"Unfinished extension {name}")
                r["status"] = ("no_crossing_in_window" if max(map(D, ok)) == cfg["delta_max"]
                               else "no_crossing_before_nonconvergence")
            else:
                lo, hi = pair
                check = {(z["stage"], D(z)): z for z in added}
                left = check["from_high", D(lo)]
                right = check["from_low", D(hi)]
                r.update(delta_lo=D(lo), delta_hi=D(hi), lam_lo=lam(lo), lam_hi=lam(hi),
                         lam_lo_reverse=lam(left), lam_hi_forward=lam(right))
                if (lam(left)*lam(lo)>0 and lam(right)*lam(hi)>0 and
                        D(hi)-D(lo) <= ref.DSTEP / 2**cfg["bisections"] * 1.00001):
                    r.update(status="crossed", delta_AT0=(D(lo)+D(hi))/2,
                             slope=(lam(hi)-lam(lo))/(D(hi)-D(lo)))
                else:
                    # Keep branch-sensitive brackets out of the plotted AT line.
                    r.update(status="unresolved_bracket", delta_AT0=np.nan, slope=np.nan)
        combined.extend(sorted(saved, key=D))

    rows = [summary[k] for k in sorted(summary)]
    if len(rows) != 60 or any(float(r["max_residual"]) >= ref.TOL for r in rows):
        raise ValueError("Unexpected grid or excessive residual")
    fields = ref.LINE_FIELDS + ["delta_lo", "delta_hi", "lam_lo_reverse", "lam_hi_forward"]
    write_csv(out / "zt_at_line.csv", fields, rows)
    write_csv(out / "zt_at_line_profile.csv", FIELDS, combined)
    sources = [ref.DATA_ROOT / tag / file for tag in cfg["inputs"]
               for file in ("zt_at_line.csv", "zt_at_line_profile.csv", "run.json")]
    sources.append(ref.DATA_ROOT / cfg["fallback_grid"] / "zerot_at_grid.csv")
    meta = dict(cfg, package="E1_quadrature_convergence", check_id="R1-M5(d), R2-Q7",
                scripts=["e1_extend_zt_at.py", "e1_zt_predict.py", "e1_check_zt_extension.py"],
                date=timestamp, python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, numba=numba.__version__, host=platform.node(),
                model=ref.MODEL, node=ref.NODE, env_kw=ref.ENV_KW, env_seed=0,
                tol=ref.TOL, max_iter=ref.MAX_ITER, delta_window=[ref.D0, cfg["delta_max"]],
                dstep=ref.DSTEP, alphas=sorted({a for a, _ in summary}),
                dF=sorted({f for _, f in summary}), n_lines=len(rows),
                status_counts=Counter(r["status"] for r in rows),
                method_counts=Counter(r["method"] for r in attempts),
                source_sha256={str(p.relative_to(ref.DATA_ROOT)): hashlib.sha256(
                    p.read_bytes()).hexdigest() for p in sources},
                note="Retain prior first crossings. Extend remaining traces from last valid state. "
                     "Check new sign brackets from both directions. No interpolation. "
                     "Original files contain additional bisection information only as summaries. "
                     "The checks directory preserves directional trials and failed attempts.")
    (out / "run.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(out, meta["status_counts"])


if __name__ == "__main__":
    cfg = json.loads(CONF.read_text())
    out = ref.DATA_ROOT / cfg["tag"]
    if (out / "run.json").exists() or (out / "zt_at_line.csv").exists():
        raise SystemExit("Use a new tag for a new run")
    if cfg != json.loads((out / "config.json").read_text()):
        raise SystemExit("Configuration does not match saved checkpoints")
    (out / "checks").mkdir(exist_ok=True)
    summary, profiles = inputs(cfg)
    jobs = [(a, f, profiles[a, f], cfg, out) for (a, f), r in sorted(summary.items(), reverse=True)
            if r["status"] != "crossed"]
    with ProcessPoolExecutor(cfg["workers"]) as pool:
        list(pool.map(refine, jobs))
    assemble(cfg, out, summary, profiles)
