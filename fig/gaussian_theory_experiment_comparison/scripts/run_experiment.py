#!/usr/bin/env python3
"""Full experimental scan: 1200 trainings, 10 margins x 10 repeats per cell.

2 alpha x 2 Delta x 3 N x 10 repeats = 120 jobs; each job generates one
training set / init / test set (seeded) and trains all 10 margins from the
same init (no warm-start across margins).  Results are saved per job so the
scan can be resumed.  Everything stays inside this task directory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
os.environ.setdefault("TMPDIR", os.path.join(ROOT, "tmp"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "tmp", "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(ROOT, "tmp", "cache"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import experiment as E  # noqa: E402

RUNS = os.path.join(ROOT, "data", "runs")
LOGS = os.path.join(ROOT, "logs")
CFG = E.CFG


def job_key(alpha, Delta, N, repeat):
    return f"a{alpha}_D{Delta}_N{N}_r{repeat}"


def job_path(alpha, Delta, N, repeat):
    return os.path.join(RUNS, job_key(alpha, Delta, N, repeat) + ".npz")


def all_jobs():
    jobs = []
    for alpha in CFG.alphas:
        for Delta in CFG.deltas:
            for N in CFG.Ns:
                for repeat in CFG.repeats:
                    jobs.append((alpha, Delta, N, repeat))
    return jobs


def save_job(res: dict) -> str:
    path = job_path(res["alpha"], res["Delta"], res["N"], res["repeat"])
    margins = res["margins"]
    n = len(margins)
    N = res["N"]
    W = np.stack([m["w"] for m in margins])
    arrays = {
        "dF": np.array([m["dF"] for m in margins]),
        "Acc": np.array([m["Acc"] for m in margins]),
        "Dplus2": np.array([m["Dplus2"] for m in margins]),
        "Dminus2": np.array([m["Dminus2"] for m in margins]),
        "M_emp": np.array([m["M_emp"] for m in margins]),
        "Q_emp": np.array([m["Q_emp"] for m in margins]),
        "M_emp_before": np.array([m["M_emp_before"] for m in margins]),
        "grad_norm_Lsum_rel": np.array([m["grad_norm_Lsum_rel"] for m in margins]),
        "loss_final": np.array([m["loss_final"] for m in margins]),
        "adam_steps_used": np.array([m["adam_steps_used"] for m in margins]),
        "lbfgs_nit": np.array([m["lbfgs_nit"] for m in margins]),
        "converged": np.array([m["converged"] for m in margins]),
        "flipped": np.array([m["flipped"] for m in margins]),
        "S_train_after": np.array([m["S_train_after"] for m in margins]),
    }
    meta = json.dumps(dict(CFG.to_dict(),
                           data_seed=E.derive_seed("data", res["alpha"], res["Delta"], N, res["repeat"]),
                           init_seed=E.derive_seed("init", res["alpha"], res["Delta"], N, res["repeat"]),
                           test_seed=E.derive_seed("test", 0.0, res["Delta"], N, res["repeat"])))
    np.savez_compressed(path, alpha=res["alpha"], Delta=res["Delta"], N=N, P=res["P"],
                        repeat=res["repeat"], w0=res["w0"], ya=res["ya"], W=W,
                        **arrays, meta=meta)
    return path


def worker(job):
    alpha, Delta, N, repeat = job
    t0 = time.time()
    res = E.run_repeat(alpha, Delta, N, repeat, CFG)
    path = save_job(res)
    acc = [m["Acc"] for m in res["margins"]]
    conv = [m["converged"] for m in res["margins"]]
    return dict(job=job, path=path, seconds=time.time() - t0,
                n_conv=sum(conv), acc=acc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="process only first N jobs")
    ap.add_argument("--resume", action="store_true", help="skip jobs already saved")
    args = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)

    jobs = all_jobs()
    if args.limit > 0:
        jobs = jobs[:args.limit]
    if args.resume:
        jobs = [j for j in jobs if not os.path.exists(job_path(*j))]
    print(f"[run_experiment] {len(jobs)} jobs, workers={args.workers}", flush=True)

    t0 = time.time()
    if args.workers == 1:
        results = [worker(j) for j in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(worker, jobs))
    wall = time.time() - t0

    total_conv = sum(r["n_conv"] for r in results)
    total_margins = len(results) * 10
    # write a run log
    with open(os.path.join(LOGS, "run_experiment.log"), "w") as fh:
        fh.write(f"# run_experiment.py {datetime.now().isoformat(timespec='seconds')}" + chr(10))
        fh.write(f"workers={args.workers} jobs={len(results)} wall={wall:.1f}s" + chr(10))
        fh.write(f"converged margins {total_conv}/{total_margins}" + chr(10))
        fh.write(json.dumps(CFG.to_dict(), indent=2) + chr(10))
        for r in sorted(results, key=lambda x: x["job"]):
            fh.write(f"{r['job']} t={r['seconds']:.1f}s conv={r['n_conv']}/10 "
                     f"acc={[round(a,3) for a in r['acc']]}" + chr(10))
    print(f"[run_experiment] done {len(results)} jobs in {wall:.1f}s; "
          f"converged margins {total_conv}/{total_margins}", flush=True)
    # quick coverage check
    missing = [j for j in all_jobs() if not os.path.exists(job_path(*j))]
    print(f"[run_experiment] missing jobs after run: {len(missing)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
