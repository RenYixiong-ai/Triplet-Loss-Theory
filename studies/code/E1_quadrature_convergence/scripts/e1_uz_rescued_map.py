"""E1 follow-up: RESCUED zero-temperature AT map (R1-M5).

One-shot run requested by the Lead after the 20-point battery:
re-evaluate the sign-critical part of the production zero-T AT grid with the
stabilized protocol found in ``2026-11-19_unstable_zerot``:

  * frozen production node set Sobol 1024 seed 0;
  * START-CONVERGED envelope (n_random=40, seed 0) -- the production
    n_random=20/seed=0 start set is measurably not converged at large Delta
    (F differs by 5.6e-4 from every other configuration);
  * scipy ``root`` (hybr) on x -> F(x)-x from the stale production state,
    with a cheap warm continuation in Delta (then dF) as fallback;
  * ONE node-set check on Sobol 2048 seed 0, same protocol;
  * term-wise error budget at both saddles.

Points (union, deduplicated): the 51 ``saddle_not_converged`` cells, the 43
negative-lambda cells, all cells with |lambda_AT0| < 0.2, plus the 2 controls.

Output
------
    data/processed/E1_quadrature_convergence/2026-11-19_zerot_rescued_map/
        rescued.csv      one row per point (every failure kept)
        parts/<key>.json intermediate per-point records
        run.json         config / code sha256 / versions / host / timings

Usage
-----
    python scripts/e1_uz_rescued_map.py --workers 20
    python scripts/e1_uz_rescued_map.py --mode analyze
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3]
SCRIPTS = _HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import e1_uz_lib as U                       # noqa: E402

DATA_ROOT = ROOT / "data" / "processed" / "E1_quadrature_convergence"
LOG_ROOT = ROOT / "code" / "E1_quadrature_convergence" / "logs"
REF_CSV = (DATA_ROOT / "2026-11-18_zerot_at_tau025_sobol1024"
           / "zerot_at_grid.csv")
CFG_PATH = (ROOT / "code" / "E1_quadrature_convergence" / "config"
            / "unstable_region_zerot.json")
TAG = "2026-11-19_zerot_rescued_map"
OUTDIR = DATA_ROOT / TAG

N20 = dict(n_random=20)
N40 = dict(n_random=40)
LAM_TOL = 0.2           # near-zero band selection threshold


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def load_ref():
    ref = {}
    with REF_CSV.open() as fh:
        for r in csv.DictReader(fh):
            key = (round(float(r["alpha"]), 3), round(float(r["dF"]), 3),
                   round(float(r["Delta"]), 3))
            ref[key] = r
    return ref


def fnum(x):
    try:
        v = float(x)
        return v
    except (TypeError, ValueError):
        return float("nan")


def _fin(x):
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def select_points(ref, cfg):
    """Union of not_converged + negative + |lam|<0.2 + controls, deduplicated."""
    pts = {}
    for key, r in ref.items():
        lam = fnum(r.get("lamAT0"))
        kind = None
        if r["status"] != "ok":
            kind = "not_converged"
        elif np.isfinite(lam) and lam < 0:
            kind = "negative"
        elif np.isfinite(lam) and abs(lam) < LAM_TOL:
            kind = "near_zero"
        if kind is None:
            continue
        pts[key] = dict(alpha=key[0], dF=key[1], Delta=key[2], kind=kind,
                        stale_status=r["status"], stale_lam=lam,
                        stale_M=fnum(r["M"]), stale_q=fnum(r["q"]),
                        stale_chi=fnum(r["chi"]),
                        stale_residual=fnum(r["residual"]))
    for p in cfg["points"]:
        if p["kind"] == "control_stable":
            key = (round(p["alpha"], 3), round(p["dF"], 3),
                   round(p["Delta"], 3))
            pts[key] = dict(alpha=p["alpha"], dF=p["dF"], Delta=p["Delta"],
                            kind="control", stale_status="not_in_grid",
                            stale_lam=p.get("lam_ref"), stale_M=float("nan"),
                            stale_q=float("nan"), stale_chi=float("nan"),
                            stale_residual=float("nan"))
    return pts


def _neighbours(ref, key):
    a, dF, D = key
    out = []
    lowerD = [k for k in ref if k[0] == a and k[1] == dF and k[2] < D - 1e-9]
    if lowerD:
        k = max(lowerD, key=lambda z: z[2])
        out.append((f"delta_D{k[2]:.1f}", k))
    lowerdF = [k for k in ref if k[0] == a and k[2] == D and k[1] < dF - 1e-9]
    if lowerdF:
        k = max(lowerdF, key=lambda z: z[1])
        out.append((f"dF_{k[1]:.1f}", k))
    lowerA = [k for k in ref if k[1] == dF and k[2] == D and k[0] < a - 1e-9]
    if lowerA:
        k = max(lowerA, key=lambda z: z[0])
        out.append((f"alpha_{k[0]:.1f}", k))
    res = []
    for nm, k in out:
        r = ref.get(k)
        if r is not None and r["status"] == "ok":
            res.append((nm, (fnum(r["M"]), fnum(r["q"]), fnum(r["chi"]))))
    return res


def rescue_point(job):
    """One point: root polish + node check + AT budget."""
    key = tuple(job["key"])
    spec = job["spec"]
    ref_map = load_ref()
    a, dF, D = spec["alpha"], spec["dF"], spec["Delta"]
    v, w = U.get_nodes("sobol", 1024, 0)
    t0 = time.time()
    rows = []
    info = dict(key=key, kind=spec["kind"], phases=[], errors=[])

    # ---- 1. root polish from the stale production state
    best = None
    stale = None
    if np.all(np.isfinite([spec["stale_M"], spec["stale_q"], spec["stale_chi"]])):
        stale = (spec["stale_M"], spec["stale_q"], spec["stale_chi"])

    def _try_root(nm, x0, env_kw, maxfev=100, timeout=200, method="hybr",
                  node_kind="sobol", n=1024, vv=None, ww=None):
        rrow, renv, rinfo = U.root_polish(
            a, dF, D, vv if vv is not None else v, ww if ww is not None else w,
            x0, method=method, env_kw=env_kw, maxfev=maxfev, timeout=timeout,
            label=nm)
        return rrow, renv, rinfo

    def _at(state, env, vv, ww):
        return U.at_eval(a, dF, D, vv, ww, state[0], state[1], state[2],
                         env=env, fd_hess=False)

    if stale is not None:
        rrow, renv, rinfo = _try_root("root_hybr_n40_from_stale", stale, N40)
        rows.append(dict(phase="rescue", setting="root_hybr_n40_from_stale",
                         row=rrow, info=rinfo, stale=True))
        if rrow["status"] == "ok":
            best = (rrow["M"], rrow["q"], rrow["chi"])
            best_env = renv
        else:
            # fall back: broyden1 from stale (continuation + root in step 1b)
            rrow, renv, rinfo = _try_root("root_broyden1_n40_from_stale", stale,
                                          N40, maxfev=120, timeout=260,
                                          method="broyden1")
            rows.append(dict(phase="rescue", setting="root_broyden1_n40_from_stale",
                             row=rrow, info=rinfo, stale=True))
            if rrow["status"] == "ok":
                best = (rrow["M"], rrow["q"], rrow["chi"])
                best_env = renv

    # ---- 1b. continuation in Delta then dF, then root polish (only if needed)
    if best is None:
        nb = _neighbours(ref_map, key)
        for nm, x0 in nb[:2]:
            # reconstruct neighbour parameters from the name
            if nm.startswith("delta_"):
                a0, dF0, D0 = a, dF, float(nm.split("D")[1])
            elif nm.startswith("dF_"):
                a0, dF0, D0 = a, float(nm.split("_")[1]), D
            else:
                a0, dF0, D0 = float(nm.split("_")[1]), dF, D
            span = max(abs(a - a0) / 0.3, abs(dF - dF0) / 0.5, abs(D - D0) / 0.1)
            n_steps = min(4, max(2, int(math.ceil(span))))
            path, fin, fin_env = U.continuation_path(
                a, dF, D, x0, a0, dF0, D0, v, w, n_steps=n_steps,
                max_iter=40, timeout=30, label=nm)
            rows.append(dict(phase="rescue", setting=f"continuation_{nm}_n{n_steps}",
                             path=[dict(status=p["status"], residual=p["residual"])
                                   for p in path],
                             row=(fin if fin is not None else path[-1] if path else
                                  dict(status="no_step", residual=float("nan"),
                                       M=float("nan"), q=float("nan"),
                                       chi=float("nan"), n_iter=0, n_eval=0)),
                             info={"ok_steps": sum(1 for p in path
                                                   if p["status"] == "ok"),
                                   "n_steps": n_steps}, stale=False))
            last = None
            for p in path:
                if np.all(np.isfinite([p["M"], p["q"], p["chi"]])):
                    last = (p["M"], p["q"], p["chi"])
            if last is not None:
                rrow, renv, rinfo = _try_root(
                    f"root_hybr_n40_after_{nm}", last, N40, maxfev=100,
                    timeout=200)
                rows.append(dict(phase="rescue",
                                 setting=f"root_hybr_n40_after_{nm}", row=rrow,
                                 info=rinfo, stale=False))
                if rrow["status"] == "ok":
                    best = (rrow["M"], rrow["q"], rrow["chi"])
                    best_env = renv
                    break

    # ---- 2. node-set check on Sobol 2048 (same protocol)
    # Only the sign-critical near-zero cells get the second node family (the
    # deep-negative/not-converged cells are dominated by the KAT heavy tail;
    # one node family is reported there and the classification stays
    # 'reported_*', not 'resolved_*').
    node_lam = float("nan")
    node_res = float("nan")
    node_kat = float("nan")
    node_status = "not_run"
    if best is not None and spec["kind"] in ("near_zero", "control"):
        v2, w2 = U.get_nodes("sobol", 2048, 0)
        rrow, renv, rinfo = _try_root("node_check_sobol2048", best, N40,
                                      maxfev=80, timeout=240, node_kind="sobol",
                                      n=2048, vv=v2, ww=w2)
        node_status = rrow["status"]
        node_res = rrow["residual"]
        if rrow["status"] == "ok":
            at2 = _at((rrow["M"], rrow["q"], rrow["chi"]), renv, v2, w2)
            node_lam = at2["lamAT0"]
            node_kat = at2["KAT"]
        else:
            node_kat = float("nan")

    # ---- 3. AT at the rescued Sobol-1024 saddle + term budget
    out = dict(key=key, spec=spec, rows=rows, info=info,
               wall_s=round(time.time() - t0, 2))
    if best is not None:
        at = _at(best, best_env, v, w)
        out["at"] = at
        out["state"] = best
        out["node_lam"] = node_lam
        out["node_status"] = node_status
        out["node_res"] = node_res
        out["node_kat"] = node_kat
    out["residual"] = (rows[0]["row"]["residual"] if rows else float("nan"))
    out["status"] = "ok" if best is not None else "saddle_not_converged"
    return out


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def classify(state_ok, lam, node_lam, node_checked=True):
    if not state_ok:
        return "saddle_not_converged"
    lam, node_lam = fnum(lam), fnum(node_lam)
    if not node_checked:
        # single (production) node family, n40 envelope + Newton polish only
        return "reported_unstable" if lam < 0 else "reported_stable"
    if not (np.isfinite(lam) and np.isfinite(node_lam)):
        return "undecided"
    d = abs(node_lam - lam)
    tol = max(0.05, 0.1 * abs(lam))
    same = (np.sign(node_lam) == np.sign(lam))
    if same and d <= tol:
        return "resolved_unstable" if lam < 0 else "resolved_stable"
    return "undecided"


def run_all(workers, limit=0):
    cfg = json.loads(CFG_PATH.read_text())
    ref = load_ref()
    pts = select_points(ref, cfg)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "parts").mkdir(exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    logfp = LOG_ROOT / f"rescued_map_{TAG}.log"

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with logfp.open("a") as fh:
            fh.write(line + "\n")

    jobs = []
    for key, spec in sorted(pts.items()):
        if limit and len(jobs) >= limit:
            break
        tag = f"a{key[0]}_dF{key[1]}_D{key[2]}"
        jobs.append(dict(key=list(key), spec=spec, tag=tag))
    log(f"[map] {len(jobs)} points (union of 51 not_converged + 43 negative "
        f"+ |lam|<{LAM_TOL} + 2 controls), workers={workers}")
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(rescue_point, j): j for j in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            j = futs[fut]
            try:
                res = fut.result()
                results.append(res)
                tag = j["tag"]
                (OUTDIR / "parts" / f"{tag}.json").write_text(
                    json.dumps(_jsonable(res), allow_nan=True))
                if k % 10 == 0 or k == len(jobs):
                    log(f"[map] {k}/{len(jobs)} done, {time.time()-t0:.0f}s")
            except Exception as exc:                # noqa: BLE001
                log(f"[map] {j['tag']} WORKER CRASH {type(exc).__name__}: {exc}")
    log(f"[map] computed {len(results)}/{len(jobs)} points in "
        f"{time.time()-t0:.0f}s; analysing")
    analyze()
    return 0


def analyze():
    parts = sorted((OUTDIR / "parts").glob("*.json"))
    if not parts:
        raise SystemExit(f"no parts under {OUTDIR/'parts'}")
    # controls (not on the grid) from the 20-point config
    recs = [json.loads(p.read_text()) for p in parts]
    cols = ["alpha", "dF", "Delta", "kind", "stale_status", "stale_lamAT0",
            "status", "residual", "M", "q", "chi", "lamAT0", "KAT0",
            "term1", "term2", "rel_err(lambda)", "node_check_status",
            "node_check_lamAT0", "node_check_delta", "classification",
            "frac_KAT_top1pct", "se_mc", "seconds", "note"]
    rows = []
    for rec in recs:
        spec = rec["spec"]
        k = tuple(rec["key"])
        at = rec.get("at") or {}
        state = rec.get("state") or (float("nan"),) * 3
        lam = fnum(at.get("lamAT0"))
        nlam = fnum(rec.get("node_lam"))
        node_ok = rec.get("node_status") == "ok"
        rel = (abs(nlam - lam) / abs(lam)) if (np.isfinite(lam) and lam != 0
                                               and np.isfinite(nlam)) else float("nan")
        cls = classify(rec["status"] == "ok", lam,
                       nlam if node_ok else float("nan"),
                       node_checked=(rec.get("node_status") != "not_run"))
        note = "; ".join(r["setting"] for r in rec["rows"]
                         if r.get("row", {}).get("status") == "ok")
        rows.append(dict(
            alpha=spec["alpha"], dF=spec["dF"], Delta=spec["Delta"],
            kind=spec["kind"], stale_status=spec["stale_status"],
            stale_lamAT0=spec["stale_lam"],
            status=rec["status"], residual=rec.get("residual", float("nan")),
            M=state[0], q=state[1], chi=state[2],
            lamAT0=lam, KAT0=fnum(at.get("KAT")),
            term1=fnum(at.get("term1")),
            term2=fnum(at.get("term2")),
            **{"rel_err(lambda)": rel},
            node_check_status=rec.get("node_status", "not_done"),
            node_check_lamAT0=nlam,
            node_check_delta=(nlam - lam) if (np.isfinite(nlam) and np.isfinite(lam))
            else float("nan"),
            classification=cls,
            frac_KAT_top1pct=fnum(at.get("top1pct_mass")),
            se_mc=fnum(at.get("kat_se_mc")),
            seconds=rec.get("wall_s", float("nan")),
            note=note))
    rows.sort(key=lambda r: (r["classification"], r["alpha"], r["dF"],
                             r["Delta"]))
    csv_path = OUTDIR / "rescued.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if (isinstance(r[k], float) and math.isnan(r[k]))
                            else r[k]) for k in cols})

    counts = {}
    for r in rows:
        counts[r["classification"]] = counts.get(r["classification"], 0) + 1
    kinds = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    # sign changes vs the stale production value
    n_sign_change = 0
    n_stale_fail_rescued = 0
    for r in rows:
        if r["stale_status"] != "ok" and r["status"] == "ok":
            n_stale_fail_rescued += 1
        sl, lm = fnum(r["stale_lamAT0"]), fnum(r["lamAT0"])
        if (np.isfinite(sl) and np.isfinite(lm)
                and sl != 0 and lm != 0
                and np.sign(sl) != np.sign(lm)):
            n_sign_change += 1
    meta = dict(
        package="E1_quadrature_convergence", check_id="R1-M5",
        tag=TAG, config=str(CFG_PATH.relative_to(ROOT)),
        config_sha256=sha256(CFG_PATH),
        code_sha256=sha256(_HERE),
        lib_sha256=sha256(SCRIPTS / "e1_uz_lib.py"),
        reference=str(REF_CSV.relative_to(ROOT)),
        host=os.uname().nodename, python=sys.version.split()[0],
        numpy=np.__version__,
        n_points=len(rows), counts=counts, kinds=kinds,
        n_stale_fail_rescued=n_stale_fail_rescued,
        n_sign_change_vs_stale=n_sign_change,
        protocol=dict(node_set="sobol 1024 seed 0 (production); check sobol 2048 seed 0",
                      envelope="n_random=40 seed=0 (start-converged)",
                      solver="scipy root hybr on x->F(x)-x; broyden1 fallback; "
                             "cheap warm continuation in Delta/dF as needed",
                      at="lambda_AT0 = 1/chi^2 - alpha*Delta^4*KAT (same-tau envelope)"),
        finished=time.strftime("%Y-%m-%dT%H:%M:%S"),
        note=("union of the 51 saddle_not_converged cells, the 43 negative cells, "
              "all |lambda_AT0|<0.2 cells and the 2 controls of the 2026-11-18 "
              "production zero-T grid; every failure kept; classification = same "
              "sign as the Sobol-2048 node check AND |dlam| <= max(0.05, 10%|lam|)."))
    (OUTDIR / "run.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False,
                                                default=str))
    print(f"[map] counts={counts}")
    print(f"[map] kinds={kinds}")
    print(f"[map] rescued {n_stale_fail_rescued} previously-failing cells; "
          f"{n_sign_change} sign changes vs stale production value")
    print(f"[map] wrote {csv_path}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="run", choices=["run", "analyze"])
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    if args.mode == "analyze":
        analyze()
        return 0
    return run_all(args.workers, args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
