"""Finite-beta multi-restart RS scan for the two representative parameter points.

For every (point, beta) pair the task runs cfg['n_restarts'] INDEPENDENT cold
starts (fixed seed, identical base triples across beta, see zt_common.
make_restarts).  Each run records its own initial state, status, iteration
count, final state, and the residual RECOMPUTED by a fresh map call at that
final state.  No continuation, no warm start between restarts.

Usage (from the task directory):
    python scripts/run_finite_scan.py --workers 12
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime

import numpy as np

import zt_common as Z


def parse():
    ap = argparse.ArgumentParser(description="finite-beta RS multi-restart scan")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tag", default="finite_runs")
    ap.add_argument("--n-restarts", type=int, default=None)
    ap.add_argument("--betas", default=None,
                    help="comma-separated override of the beta list")
    ap.add_argument("--points", default=None,
                    help="comma-separated subset of point ids")
    ap.add_argument("--n-v", type=int, default=None)
    ap.add_argument("--n-u", type=int, default=None)
    ap.add_argument("--max-iter", type=int, default=None)
    return ap.parse_args()


def main():
    args = parse()
    cfg = Z.load_config(args.config)
    q = cfg["production_quadrature"]
    n_v = args.n_v or q["n_v"]
    n_u = args.n_u or q["n_u"]
    n_restarts = args.n_restarts or cfg["n_restarts"]
    betas = ([float(b) for b in args.betas.split(",")] if args.betas
             else [float(b) for b in cfg["betas"]])
    points = cfg["points"]
    if args.points:
        keep = set(args.points.split(","))
        points = [p for p in points if p["id"] in keep]
    restarts = Z.make_restarts(n_restarts, int(cfg["restart_seed"]))
    subset = cfg.get("restart_subset")
    if subset:
        keep = {int(s) for s in subset}
        restarts = [r for r in restarts if r["restart_id"] in keep]

    jobs = []
    for pt in points:
        for beta in betas:
            for b in restarts:
                job = dict(b)
                job.update(dict(
                    point_id=pt["id"], delta=float(pt["delta"]), dF=float(pt["dF"]),
                    alpha=float(cfg["fixed"]["alpha"]), m=float(cfg["fixed"]["m"]),
                    lam=float(cfg["fixed"]["lam"]), tau=float(cfg["fixed"]["tau"]),
                    beta=float(beta), n_v=int(n_v), n_u=int(n_u),
                    tol=float(cfg["solver"]["tol"]),
                    max_iter=int(args.max_iter or cfg["solver"]["max_iter"]),
                    damping=float(cfg["solver"]["damping"]),
                    anderson=int(cfg["solver"]["anderson"]),
                    restart_seed=int(cfg["restart_seed"]),
                    root_polish=bool(cfg["solver"].get("root_polish", False)),
                    root_warmup=int(cfg["solver"].get("root_warmup", 30)),
                    root_maxfev=int(cfg["solver"].get("root_maxfev", 200))))
                job["run_id"] = f"{pt['id']}_beta{beta:g}_r{b['restart_id']:02d}"
                jobs.append(job)

    print(f"[finite] {len(jobs)} runs: {len(points)} points x {len(betas)} betas "
          f"x {n_restarts} restarts, quadrature (n_v,n_u)=({n_v},{n_u}), "
          f"workers={args.workers}", flush=True)
    t0 = time.time()
    rows = Z.run_jobs(Z.solve_finite_one, jobs, workers=args.workers)
    wall = time.time() - t0

    csv = Z.write_csv(Z.DATA / f"{args.tag}.csv", rows, Z.FINITE_FIELDS)
    nacc = sum(1 for r in rows if r["accepted"])
    nconv = sum(1 for r in rows if r["status"] == "converged")
    print(f"[finite] {nconv}/{len(rows)} solver-converged, {nacc} accepted "
          f"(res_final <= {Z.RES_TOL:g}); wall {wall:.1f}s", flush=True)
    for r in rows:
        if not r["accepted"]:
            print(f"   REJECT {r['run_id']}: status={r['status']} failure={r['failure']} "
                  f"res_final={r['res_final']:.3e}", flush=True)

    meta = dict(
        script="scripts/run_finite_scan.py",
        command=" ".join(sys.argv),
        created=datetime.now().isoformat(timespec="seconds"),
        tag=args.tag,
        csv=str(csv.relative_to(Z.TASK)),
        config=args.config,
        config_sha256=Z.sha256_file(Z.CONFIG / args.config),
        vendor={"rs_core.py": Z.sha256_file(Z.VENDOR / "rs_core.py")},
        python=sys.version,
        numpy=np.__version__,
        points=[p["id"] for p in points], betas=betas, n_restarts=n_restarts,
        restart_seed=int(cfg["restart_seed"]),
        quadrature=dict(n_v=n_v, n_u=n_u),
        solver=dict(tol=cfg["solver"]["tol"], max_iter=cfg["solver"]["max_iter"],
                    damping=cfg["solver"]["damping"],
                    anderson=cfg["solver"]["anderson"]),
        acceptance=dict(res_final_max=Z.RES_TOL,
                        constraints="Q >= q >= M^2, chi > 0"),
        n_runs=len(rows), n_solver_converged=nconv, n_accepted=nacc,
        wall_s=wall)
    Z.dump_json(meta, Z.DATA / f"{args.tag}.meta.json")
    Z.write_meta_md(Z.DATA / f"{args.tag}.csv.meta.md", meta,
                    title=f"Metadata for data/{args.tag}.csv")

    # compact npz mirror for downstream analysis
    arr = {}
    for f in Z.FINITE_FIELDS:
        vals = [r.get(f, np.nan) for r in rows]
        try:
            arr[f] = np.array(vals, dtype=float)
        except (TypeError, ValueError):
            arr[f] = np.array([str(v) for v in vals], dtype=object)
    np.savez_compressed(Z.within(Z.DATA / f"{args.tag}.npz"), **arr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
