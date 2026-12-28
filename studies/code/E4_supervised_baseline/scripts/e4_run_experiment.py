#!/usr/bin/env python3
"""E4 supervised-baseline training scan.

Main grid: 2 alpha x 2 Delta x 3 N x 2 encodings x 2 losses x 10 repeats
= 480 trainings.  Kappa sensitivity: kappa in {0.5, 2.0} on hinge at
(alpha=0.3, Delta=0.6, N=500), 2 encodings x 2 kappas x 10 repeats = 40
trainings.  Total 520 jobs, one seeded dataset/init/test per job, results
saved per job so the scan is resumable.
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
PKG = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PKG))  # studies
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
os.environ.setdefault("TMPDIR", os.path.join(PKG, "tmp"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(PKG, "tmp", "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(PKG, "tmp", "cache"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import e4_common as E  # noqa: E402

CFG = E.CFG
TAG = "2026-11-18_main"
RUNS = os.path.join(ROOT, "data", "processed", "E4_supervised_baseline", TAG, "runs")
LOGS = os.path.join(PKG, "logs")


def job_name(alpha, Delta, N, repeat, encoding, loss, kappa=1.0):
    k = "" if kappa == 1.0 else f"_k{kappa}"
    return f"{encoding}_{loss}_a{alpha}_D{Delta}_N{N}_r{repeat}{k}"


def job_path(alpha, Delta, N, repeat, encoding, loss, kappa=1.0):
    return os.path.join(RUNS, job_name(alpha, Delta, N, repeat, encoding, loss, kappa) + ".npz")


def all_jobs():
    jobs = []
    for alpha in (0.3, 1.2):
        for Delta in (0.3, 0.6):
            for N in (100, 200, 500):
                for enc in ("aggregated", "raw3p"):
                    for loss in ("logistic", "hinge"):
                        for rep in range(10):
                            jobs.append((alpha, Delta, N, rep, enc, loss, 1.0))
    for kappa in (0.5, 2.0):
        for enc in ("aggregated", "raw3p"):
            for rep in range(10):
                jobs.append((0.3, 0.6, 500, rep, enc, "hinge", kappa))
    return jobs


def save_job(res: dict) -> str:
    path = job_path(res["alpha"], res["Delta"], res["N"], res["repeat"],
                    res["encoding"], res["loss"], res["kappa"])
    meta = json.dumps(dict(
        task="e4_supervised_baseline", tag=TAG,
        seed_base=CFG.seed_base,
        data_seed=E.derive_seed("data", res["alpha"], res["Delta"], res["N"], res["repeat"]),
        init_seed=E.derive_seed("init", res["alpha"], res["Delta"], res["N"], res["repeat"]),
        test_seed=E.derive_seed("test", 0.0, res["Delta"], res["N"], res["repeat"]),
        m=CFG.m, lam=CFG.lam, tau_c=CFG.tau_c, kappa=res["kappa"],
        encoding=res["encoding"], loss=res["loss"]))
    np.savez_compressed(
        path,
        alpha=res["alpha"], Delta=res["Delta"], N=res["N"], P=res["P"],
        n_train=res["n_train"], repeat=res["repeat"],
        encoding=res["encoding"], loss=res["loss"], kappa=res["kappa"],
        w0=res["w0"], w=res["w"], info=json.dumps(res["info"]),
        winfo=json.dumps(res["winfo"]),
        Acc=res["Acc"], M_emp=res["M_emp"], Q_emp=res["Q_emp"],
        align=res["align"], Dplus2=res["Dplus2"], Dminus2=res["Dminus2"],
        meta=meta)
    return path


def worker(job):
    alpha, Delta, N, rep, enc, loss, kappa = job
    t0 = time.time()
    res = E.run_cell(alpha, Delta, N, rep, enc, loss, CFG, kappa=None if kappa == 1.0 else kappa)
    res["kappa"] = kappa
    path = save_job(res)
    return dict(job=job, path=path, seconds=time.time() - t0,
                converged=bool(res["info"]["converged"]),
                grad=res["info"]["grad_norm_Lsum_rel"],
                Acc=res["Acc"], M=res["M_emp"], Q=res["Q_emp"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="process only first N jobs")
    ap.add_argument("--resume", action="store_true", help="skip jobs already saved")
    ap.add_argument("--tag", default=TAG)
    args = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)

    jobs = all_jobs()
    if args.limit > 0:
        jobs = jobs[:args.limit]
    if args.resume:
        jobs = [j for j in jobs if not os.path.exists(job_path(*j))]
    print(f"[e4_run_experiment] {len(jobs)} jobs, workers={args.workers}", flush=True)

    t0 = time.time()
    if args.workers == 1:
        results = [worker(j) for j in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(worker, jobs))
    wall = time.time() - t0

    n_conv = sum(r["converged"] for r in results)
    with open(os.path.join(LOGS, "e4_run_experiment.log"), "w") as fh:
        fh.write(f"# e4_run_experiment.py {datetime.now().isoformat(timespec='seconds')}\n")
        fh.write(f"workers={args.workers} jobs={len(results)} wall={wall:.1f}s\n")
        fh.write(f"converged {n_conv}/{len(results)}\n")
        for r in sorted(results, key=lambda x: x["job"]):
            fh.write(f"{r['job']} t={r['seconds']:.1f}s conv={r['converged']} "
                     f"grad={r['grad']:.3e} Acc={r['Acc']:.5f} "
                     f"M={r['M']:.5f} Q={r['Q']:.5f}\n")
    print(f"[e4_run_experiment] done {len(results)} jobs in {wall:.1f}s; "
          f"converged {n_conv}/{len(results)}", flush=True)
    missing = [j for j in all_jobs() if not os.path.exists(job_path(*j))]
    print(f"[e4_run_experiment] missing jobs after run: {len(missing)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
