"""e2_outlier.py -- diagnosis of the d_F = 1.5 outlier of the trained Gaussian models.

Background (R1-M1 verification):
`fig/gaussian_theory_experiment_comparison` reports, for alpha=0.3, Delta=0.6,
N=500, Acc = 0.8681 +- 0.0907 at d_F=1.5, against +-0.007 at the neighbouring
margins.  The scatter is caused by ONE of the ten training realizations landing
in a different basin (higher loss, weak alignment).  This script:

  1. reads the ten stored realizations and tabulates loss / gradient / alignment
     at d_F=1.5 (read-only, no new training);
  2. runs N_NEW additional realizations with NEW seeds (repeat = 10..10+N_NEW-1),
     same protocol (identical data/init seeds structure, same optimizer settings),
     and extracts d_F=1.5;
  3. reports the basin statistics (mean, sd, median, fraction of low-accuracy
     basins) over old, new, and combined samples.

Nothing in the source task is modified; new results go to
data/processed/E2_zero_temperature/<tag>/outlier_df15.csv.

Usage:
  python scripts/e2_outlier.py --tag 2026-11-18_outlier --n-new 10 --workers 10
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import e2_io as IO

TASK = IO.repo_path("fig", "gaussian_theory_experiment_comparison")
sys.path.insert(0, os.path.join(TASK, "scripts"))
os.environ.setdefault("TMPDIR", os.path.join(TASK, "tmp"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(TASK, "tmp", "matplotlib"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import experiment as E                                   # noqa: E402

DF = 1.5


def _row_from_npz(path, repeat):
    d = np.load(path, allow_pickle=True)
    dF = list(np.asarray(d["dF"]).round(6))
    i = dF.index(round(DF, 6))
    return dict(source="stored", alpha=float(d["alpha"]) if "alpha" in d else 0.3,
                Delta=0.6, N=500, repeat=int(repeat), dF=DF,
                Acc=float(d["Acc"][i]), converged=int(d["converged"][i]),
                loss_final=float(d["loss_final"][i]),
                grad_norm_rel=float(d["grad_norm_Lsum_rel"][i]),
                M_emp=float(d["M_emp"][i]), Q_emp=float(d["Q_emp"][i]),
                lbfgs_nit=int(d["lbfgs_nit"][i]))


def _worker(args):
    alpha, Delta, N, repeat = args
    t0 = time.time()
    res = E.run_repeat(alpha, Delta, N, repeat, E.CFG)
    margins = res["margins"]
    dF = [round(float(m["dF"]), 6) for m in margins]
    i = dF.index(round(DF, 6))
    m = margins[i]
    return dict(source="new", alpha=alpha, Delta=Delta, N=N, repeat=repeat, dF=DF,
                Acc=float(m["Acc"]), converged=int(m["converged"]),
                loss_final=float(m["loss_final"]),
                grad_norm_rel=float(m["grad_norm_Lsum_rel"]),
                M_emp=float(m["M_emp"]), Q_emp=float(m["Q_emp"]),
                lbfgs_nit=int(m["lbfgs_nit"]), wall_s=time.time() - t0)


def stats(rows, label):
    acc = np.array([r["Acc"] for r in rows], float)
    low = acc < 0.85
    return dict(sample=label, n=len(acc), mean=float(acc.mean()),
                sd=float(acc.std(ddof=1)) if len(acc) > 1 else float("nan"),
                median=float(np.median(acc)), min=float(acc.min()),
                max=float(acc.max()), n_low_basin=int(low.sum()),
                mean_excl_low=float(acc[~low].mean()) if (~low).any() else float("nan"))


FIELDS = ["source", "alpha", "Delta", "N", "repeat", "dF", "Acc", "converged",
          "loss_final", "grad_norm_rel", "M_emp", "Q_emp", "lbfgs_nit", "wall_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--Delta", type=float, default=0.6)
    ap.add_argument("--N", type=int, default=500)
    ap.add_argument("--n-new", type=int, default=10)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    stored = sorted(glob.glob(os.path.join(TASK, "data", "runs",
                                           "a%.1f_D%.1f_N%d_r*.npz"
                                           % (args.alpha, args.Delta, args.N))))
    old = [_row_from_npz(p, int(os.path.basename(p).split("_r")[-1].split(".")[0]))
           for p in stored]
    print("[e2-outlier] stored realizations: %d" % len(old), flush=True)

    jobs = [(args.alpha, args.Delta, args.N, 10 + k) for k in range(args.n_new)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        new = list(ex.map(_worker, jobs))
    print("[e2-outlier] new realizations: %d in %.1fs" % (len(new), time.time() - t0),
          flush=True)

    rows = old + new
    s_all = [stats(old, "stored"), stats(new, "new"), stats(rows, "combined")]
    tag_dir = IO.run_dir(args.tag)
    IO.write_csv(os.path.join(tag_dir, "outlier_df15.csv"), FIELDS, rows,
                 dict(task="E2 dF=1.5 outlier diagnosis",
                      script="code/E2_zero_temperature/scripts/e2_outlier.py",
                      created=IO.now_iso(), command=" ".join(sys.argv),
                      source_task="fig/gaussian_theory_experiment_comparison",
                      protocol="same E.run_repeat; new seeds repeat=10..",
                      stats=s_all, environment=IO.env_info()))
    IO.write_json(os.path.join(tag_dir, "outlier_df15_stats.json"), s_all)
    for s in s_all:
        print(s)
    low = [r for r in rows if r["Acc"] < 0.85]
    print("[e2-outlier] low-accuracy basins: %d/%d -> repeats %s"
          % (len(low), len(rows), [r["repeat"] for r in low]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
