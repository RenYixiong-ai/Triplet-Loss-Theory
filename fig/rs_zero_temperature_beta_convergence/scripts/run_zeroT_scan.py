"""Zero-temperature (tau-envelope) multi-restart RS reference solve.

Solves the SAME tau = 0.25 model at beta = infinity through the Moreau-envelope
map of zero_T_tau.ZeroTTauSolver (vendored verbatim from limit_zero/code).
Every restart is an independent cold start; the returned state is polished by a
scipy root on the SAME deterministic map and the residual is then recomputed by
a fresh map call at that final state (the accepted protocol of
limit_zero/code/m1_beta_convergence.py).

Usage (from the task directory):
    python scripts/run_zeroT_scan.py --workers 12
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime

import numpy as np

import zt_common as Z


def parse():
    ap = argparse.ArgumentParser(description="zero-T tau-envelope multi-restart scan")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tag", default="zeroT_runs")
    ap.add_argument("--n-restarts", type=int, default=None)
    ap.add_argument("--n-gh", type=int, default=None)
    ap.add_argument("--points", default=None)
    ap.add_argument("--max-iter", type=int, default=250)
    ap.add_argument("--tol-iter", type=float, default=1e-6)
    return ap.parse_args()


def main():
    args = parse()
    cfg = Z.load_config(args.config)
    n_gh = args.n_gh or cfg["production_zeroT"]["n_gh"]
    n_restarts = args.n_restarts or cfg["n_restarts"]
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
        for b in restarts:
            job = dict(b)
            job.update(dict(
                point_id=pt["id"], delta=float(pt["delta"]), dF=float(pt["dF"]),
                alpha=float(cfg["fixed"]["alpha"]), m=float(cfg["fixed"]["m"]),
                lam=float(cfg["fixed"]["lam"]), tau=float(cfg["fixed"]["tau"]),
                n_gh=int(n_gh), tol_iter=float(args.tol_iter),
                max_iter=int(args.max_iter),
                damping=float(cfg["solver"]["damping"]),
                anderson=int(cfg["solver"]["anderson"]),
                restart_seed=int(cfg["restart_seed"]),
                q0=float(b["qself0"])))
            job["run_id"] = f"{pt['id']}_zeroT_r{b['restart_id']:02d}"
            jobs.append(job)

    print(f"[zeroT] {len(jobs)} runs: {len(points)} points x {n_restarts} restarts, "
          f"n_gh={n_gh}, workers={args.workers}", flush=True)
    t0 = time.time()
    rows = Z.run_jobs(Z.solve_zeroT_one, jobs, workers=args.workers)
    wall = time.time() - t0

    csv = Z.write_csv(Z.DATA / f"{args.tag}.csv", rows, Z.ZEROT_FIELDS)
    nacc = sum(1 for r in rows if r["accepted"])
    print(f"[zeroT] {nacc}/{len(rows)} accepted (res_final <= {Z.RES_TOL:g}); "
          f"wall {wall:.1f}s", flush=True)
    for r in rows:
        if not r["accepted"]:
            print(f"   REJECT {r['run_id']}: status={r['status']} failure={r['failure']} "
                  f"res_final={r['res_final']:.3e}", flush=True)

    meta = dict(
        script="scripts/run_zeroT_scan.py",
        command=" ".join(sys.argv),
        created=datetime.now().isoformat(timespec="seconds"),
        tag=args.tag,
        csv=str(csv.relative_to(Z.TASK)),
        config=args.config,
        config_sha256=Z.sha256_file(Z.CONFIG / args.config),
        vendor={"zero_T_core.py": Z.sha256_file(Z.VENDOR / "zero_T_core.py"),
                "zero_T_tau.py": Z.sha256_file(Z.VENDOR / "zero_T_tau.py")},
        python=sys.version, numpy=np.__version__,
        points=[p["id"] for p in points], n_restarts=n_restarts,
        restart_seed=int(cfg["restart_seed"]), n_gh=n_gh, tau=cfg["fixed"]["tau"],
        v_quadrature="3-D tensor Gauss-Hermite, n_gh nodes per dimension",
        solver=dict(tol_iter=args.tol_iter, max_iter=args.max_iter,
                    damping=cfg["solver"]["damping"],
                    anderson=cfg["solver"]["anderson"]),
        acceptance=dict(res_final_max=Z.RES_TOL,
                        constraints="q >= M^2, chi > 0"),
        n_runs=len(rows), n_accepted=nacc, wall_s=wall)
    Z.dump_json(meta, Z.DATA / f"{args.tag}.meta.json")
    Z.write_meta_md(Z.DATA / f"{args.tag}.csv.meta.md", meta,
                    title=f"Metadata for data/{args.tag}.csv")

    arr = {}
    for f in Z.ZEROT_FIELDS:
        vals = [r.get(f, np.nan) for r in rows]
        try:
            arr[f] = np.array(vals, dtype=float)
        except (TypeError, ValueError):
            arr[f] = np.array([str(v) for v in vals], dtype=object)
    np.savez_compressed(Z.within(Z.DATA / f"{args.tag}.npz"), **arr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
