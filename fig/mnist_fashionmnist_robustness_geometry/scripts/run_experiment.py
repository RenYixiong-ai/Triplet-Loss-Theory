#!/usr/bin/env python3
"""Driver for the MNIST / FashionMNIST robustness-geometry experiment.

Modes:
  --mode pilot : two datasets x d_F in {0.5, 2.0, 4.0} x one repeat
                 (6 encoders + 6 classifiers, PLAN.md Sec. 12 step 3).
  --mode full  : two datasets x all 10 margins x 10 repeats
                 (200 encoders + 200 classifiers).

Each (dataset, repeat) job trains every margin from the same initial encoder
weights and the same training random stream (no warm start across margins),
fits one frozen linear classifier per margin on the clean train embeddings,
then evaluates Clean / Gaussian (K=5, averaged inside the model) / FGSM on the
official test set.  Jobs are saved under data/runs/ and can be resumed with
--resume.  Everything stays inside this task directory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch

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

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

import experiment as E  # noqa: E402

RUNS = E.RUNS_DIR
LOGS = os.path.join(ROOT, "logs")

PILOT_MARGINS = [0.5, 2.0, 4.0]


def all_jobs(mode):
    datasets = E.CFG["datasets"]
    if mode == "pilot":
        margins = PILOT_MARGINS
        repeats = [0]
    else:
        margins = E.MARGIN_GRID
        repeats = E.REPEATS
    jobs = []
    for ds in datasets:
        for r in repeats:
            jobs.append((ds, r, margins))
    return jobs


def device_of(args):
    if args.device:
        return torch.device(args.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def write_env_log(device):
    os.makedirs(LOGS, exist_ok=True)
    info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.executable,
        "torch": torch.__version__,
        "torchvision": getattr(__import__("torchvision"), "__version__", "n/a"),
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cudnn_version": torch.backends.cudnn.version(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "dtype_training": "float32",
        "dtype_distance": "float64",
    }
    with open(os.path.join(LOGS, "environment.log"), "w") as fh:
        json.dump(info, fh, indent=2)
        fh.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--resume", action="store_true", help="skip jobs already saved")
    ap.add_argument("--dataset", type=str, default=None, help="restrict to one dataset")
    ap.add_argument("--repeat", type=int, default=None, help="restrict to one repeat")
    ap.add_argument("--device", type=str, default=None, help="cuda / cpu / cuda:0")
    args = ap.parse_args()

    device = device_of(args)
    os.makedirs(RUNS, exist_ok=True)
    write_env_log(device)

    jobs = all_jobs(args.mode)
    if args.dataset:
        jobs = [j for j in jobs if j[0] == args.dataset]
    if args.repeat is not None:
        jobs = [j for j in jobs if j[1] == args.repeat]
    if args.resume:
        jobs = [j for j in jobs if not os.path.exists(E.job_path(j[0], j[1]))]

    print(f"[run_experiment] mode={args.mode} device={device} jobs={len(jobs)}", flush=True)
    t0 = time.time()
    results = []
    for ds, r, margins in jobs:
        path = E.job_path(ds, r)
        if args.mode == "pilot":
            # pilot writes to a separate file so it never collides with full runs
            path = os.path.join(RUNS, f"PILOT_{ds}_r{r}.npz")
        jt0 = time.time()
        res = E.run_job(ds, r, device, margins=margins)
        E.save_job(res, path)
        dt = time.time() - jt0
        acc = [res[f"Acc_clean"][i] for i in range(len(margins))]
        results.append((ds, r, dt, acc))
        print(f"[run_experiment] saved {os.path.basename(path)} in {dt:.1f}s", flush=True)

    wall = time.time() - t0
    with open(os.path.join(LOGS, "run_experiment.log"), "w") as fh:
        fh.write(f"# run_experiment.py {datetime.now().isoformat(timespec='seconds')}\n")
        fh.write(f"mode={args.mode} device={device} jobs={len(results)} wall={wall:.1f}s\n")
        for ds, r, dt, acc in results:
            fh.write(f"{ds} r{r} t={dt:.1f}s cleanAcc={[round(a,4) for a in acc]}\n")
    print(f"[run_experiment] done {len(results)} jobs in {wall:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
