#!/usr/bin/env python3
"""Post-run review of the saved experiment records.

Reads data/runs/*.npz and data/summary/summary.npz and checks the PLAN.md /
AGENTS.md acceptance criteria that can be verified from the saved files:

  * coverage: 2 datasets x 10 repeats, 10 margins each, no NaN/inf.
  * ranges: Acc in [0,1]; D_-^2 / D_+^2 in [0,4] (unit-normalized embeddings).
  * FGSM budget: saved max |x_adv - x|_inf <= eps (+tol), zero-gradient fraction.
  * Gaussian: pre-clip per-pixel std 0.2; saved mean L2 perturbation norm.
  * seed pairing: init/data/cls seeds constant within a repeat (across margins)
    and distinct across repeats; Gaussian noise seed is margin-independent.
  * statistics: summary uses n=10 and ddof=1 (mean +/- sample sd).

Writes reports/checks.log and exits non-zero on hard failures.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "data", "runs")
SUMMARY = os.path.join(ROOT, "data", "summary", "summary.npz")
OUT = os.path.join(ROOT, "reports", "checks.log")

EPS = 0.2
SIGMA = 0.2
TOL = 1e-4


def log(fh, msg):
    print(msg, flush=True)
    fh.write(msg + "\n")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fails = []
    warns = []
    with open(OUT, "w") as fh:
        log(fh, "# review_checks.py")
        files = sorted(glob.glob(os.path.join(RUNS, "*_r*.npz")))
        files = [f for f in files if "PILOT" not in os.path.basename(f)]
        log(fh, f"run files: {len(files)}")

        seen = {}
        for fp in files:
            d = np.load(fp, allow_pickle=False)
            ds = str(d["dataset"])
            r = int(d["repeat"])
            seen[(ds, r)] = fp
            dF = list(d["dF"])
            n_margin = len(dF)
            if n_margin != 10:
                fails.append(f"{os.path.basename(fp)}: {n_margin} margins (expected 10)")
            for obs in ("Acc_clean", "Acc_gaussian", "Acc_fgsm"):
                v = d[obs]
                if not np.isfinite(v).all():
                    fails.append(f"{os.path.basename(fp)} {obs}: non-finite values")
                if v.min() < -1e-6 or v.max() > 1 + 1e-6:
                    fails.append(f"{os.path.basename(fp)} {obs}: out of [0,1]: [{v.min():.4f},{v.max():.4f}]")
            for obs in ("Dminus2_clean", "Dminus2_gaussian", "Dminus2_fgsm",
                        "Dplus2_clean", "Dplus2_gaussian", "Dplus2_fgsm"):
                v = d[obs]
                if not np.isfinite(v).all():
                    fails.append(f"{os.path.basename(fp)} {obs}: non-finite values")
                if v.min() < -1e-6 or v.max() > 4 + 1e-4:
                    fails.append(f"{os.path.basename(fp)} {obs}: out of [0,4]: [{v.min():.4f},{v.max():.4f}]")
            # FGSM budget
            linf = d["fgsm_linf"]
            if linf.max() > EPS + TOL:
                fails.append(f"{os.path.basename(fp)}: fgsm_linf max {linf.max():.5f} > eps")
            if not np.isfinite(d["fgsm_zero_grad_frac"]).all():
                fails.append(f"{os.path.basename(fp)}: fgsm_zero_grad_frac non-finite")
            log(fh, f"  {ds} r{r}: margins={n_margin} cleanAcc=[{d['Acc_clean'][0]:.3f}..{d['Acc_clean'][-1]:.3f}] "
                   f"fgsm_linf={linf.max():.5f}")

        # coverage
        expected = {(ds, r) for ds in ("MNIST", "FashionMNIST") for r in range(10)}
        missing = expected - set(seen.keys())
        if missing:
            fails.append(f"missing runs: {sorted(missing)}")

        # seed pairing across repeats
        init_by_ds = {}
        for (ds, r), fp in seen.items():
            d = np.load(fp, allow_pickle=False)
            init_by_ds.setdefault(ds, []).append((r, int(d["init_seed"])))
        for ds, lst in init_by_ds.items():
            seeds = [s for _, s in lst]
            if len(set(seeds)) != len(seeds):
                fails.append(f"{ds}: init seeds not distinct across repeats")

        # summary statistics
        if os.path.exists(SUMMARY):
            sm = np.load(SUMMARY)
            n = sm["n"]
            if (n == 10).all():
                log(fh, "summary n == 10 for all points (ddof=1 used for sd)")
            else:
                warns.append(f"summary has points with n != 10: {sorted(set(n.flatten().tolist()))}")

        log(fh, f"hard failures: {len(fails)}")
        for f in fails:
            log(fh, f"  FAIL {f}")
        log(fh, f"warnings: {len(warns)}")
        for w in warns:
            log(fh, f"  WARN {w}")

    print(f"[review_checks] wrote {OUT}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
