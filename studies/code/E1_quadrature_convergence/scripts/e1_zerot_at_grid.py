"""E1 driver: zero-temperature AT replicon on a (alpha, dF, Delta) grid.

Usage
-----
    python scripts/e1_zerot_at_grid.py --config config/zerot_at_tau025.json \
        --workers 16 --tag 2026-11-18_zerot_at_tau025_gh8

Outputs (never overwrites a previous tag):
    <ROOT>/data/processed/E1_quadrature_convergence/<tag>/zerot_at_grid.csv
    <ROOT>/data/processed/E1_quadrature_convergence/<tag>/run.json
    <ROOT>/data/processed/E1_quadrature_convergence/<tag>/points.jsonl

Every row is one (alpha, dF, Delta) point evaluated with a FROZEN node set, the
saddle re-solved from cold starts (no warm tracking across points), and the
same-tau replicon evaluated at that saddle.  Failures are kept as rows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3]                     # studies/
sys.path.insert(0, str(_HERE.parent))
import e1_zt_at as core                     # noqa: E402

DATA_ROOT = ROOT / "data" / "processed" / "E1_quadrature_convergence"

FIELDS = ["alpha", "dF", "Delta", "tau", "m", "lam", "node_kind", "node_n",
          "node_seed", "env_seed", "status", "AT_status", "branch",
          "M", "q", "chi", "kappa", "Acc", "Dm2", "Dp2",
          "lamAT0", "KAT", "n_fail", "fail_mass", "residual", "n_iter",
          "n_eval", "wall_s"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def build_points(cfg):
    g = cfg["grid"]
    nodes_cfg = cfg["node"]
    solver = cfg["solver"]
    pts = []
    for alpha in g["alpha"]:
        for dF in g["dF"]:
            for delta in g["Delta"]:
                pts.append(dict(
                    dF=float(dF), delta=float(delta), alpha=float(alpha),
                    m=float(cfg["model"]["m"]), lam=float(cfg["model"]["lam"]),
                    tau=float(cfg["model"]["tau"]),
                    kind=nodes_cfg["kind"], n=int(nodes_cfg["n"]),
                    seed=int(nodes_cfg.get("seed", 0)),
                    env_seed=int(solver.get("env_seed", 0)),
                    tol=float(solver["tol"]), max_iter=int(solver["max_iter"]),
                    x0=tuple(solver.get("x0", (0.5, 1.2, 0.2))))
                )
    return pts


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def run_one(p):
    """Solve one point, with a hard per-point wall-clock cap."""
    t0 = time.time()
    cap = int(p.pop("_timeout", 0) or 0)
    try:
        if cap > 0:
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(cap)
        row = core.solve_point(**p)
    except _Timeout:
        row = dict(alpha=p["alpha"], dF=p["dF"], Delta=p["delta"],
                   tau=p["tau"], status="timeout",
                   lamAT0=float("nan"), KAT=float("nan"))
    except Exception as exc:                    # a crash is data too
        row = dict(alpha=p["alpha"], dF=p["dF"], Delta=p["delta"],
                   tau=p["tau"], status=f"exception:{type(exc).__name__}:{exc}",
                   lamAT0=float("nan"), KAT=float("nan"))
    finally:
        if cap > 0:
            signal.alarm(0)
    row["wall_s"] = float(row.get("wall_s") or (time.time() - t0))
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "code" / "E1_quadrature_convergence"
                                            / "config" / "zerot_at_tau025.json"))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--point-timeout", type=int, default=0,
                    help="hard wall-clock cap per point in seconds (0 = none)")
    args = ap.parse_args(argv)

    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text())
    tag = args.tag or cfg["out_tag"]
    outdir = DATA_ROOT / tag
    if outdir.exists() and (outdir / "zerot_at_grid.csv").exists():
        raise SystemExit(f"refusing to overwrite existing results in {outdir}")
    outdir.mkdir(parents=True, exist_ok=True)

    points = build_points(cfg)
    for p in points:
        p["_timeout"] = args.point_timeout
    if args.limit:
        points = points[:args.limit]
    print(f"[e1] {len(points)} points, workers={args.workers}, tag={tag}", flush=True)

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, p): i for i, p in enumerate(points)}
        for k, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            rows.append(row)
            if k % max(1, len(points) // 20) == 0 or k == len(points):
                ok = sum(1 for r in rows if r.get("AT_status") == "ok")
                print(f"[e1] {k}/{len(points)} done, AT ok {ok}, "
                      f"{time.time()-t0:.0f}s", flush=True)
    # deterministic order in the CSV
    rows.sort(key=lambda r: (r["alpha"], r["dF"], r["Delta"]))

    csv_path = outdir / "zerot_at_grid.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})

    ok = sum(1 for r in rows if r.get("AT_status") == "ok")
    neg = sum(1 for r in rows if r.get("AT_status") == "ok"
              and np.isfinite(r.get("lamAT0", np.nan)) and r["lamAT0"] < 0)
    meta = dict(
        package="E1_quadrature_convergence", check_id="R1-M5(d)",
        tag=tag, config=str(cfg_path.relative_to(ROOT)),
        config_sha256=sha256(cfg_path),
        code_sha256=sha256(_HERE),
        core_sha256=sha256(_HERE.parent / "e1_zt_at.py"),
        host=os.uname().nodename, python=sys.version.split()[0],
        numpy=np.__version__, n_points=len(points), n_AT_ok=ok, n_negative=neg,
        wall_s=round(time.time() - t0, 2), started=time.strftime("%Y-%m-%dT%H:%M:%S"),
        workers=args.workers,
        node=cfg["node"], model=cfg["model"],
        grid=cfg["grid"],
        note=("frozen node set; cold start per point; failures kept; "
              "lambda_AT0 = 1/chi^2 - alpha*Delta^4*KAT (zero-T, same tau)."),
    )
    (outdir / "run.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    with (outdir / "points.jsonl").open("w") as fh:
        for p in points:
            fh.write(json.dumps({k: (list(v) if isinstance(v, tuple) else v)
                                 for k, v in p.items()}) + "\n")
    print(f"[e1] wrote {csv_path}  (AT ok {ok}/{len(points)}, negative {neg}, "
          f"{meta['wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
