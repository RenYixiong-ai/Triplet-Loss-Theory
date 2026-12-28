#!/usr/bin/env python3
"""E4 robustness extension: Gaussian and FGSM attacks on the supervised
baselines vs the triplet model.

Attacks follow the manuscript's conventions exactly:
  Gaussian:  x_tilde = x + (sigma/sqrt(N)) zeta,  zeta ~ N(0,I_N),
             averaged over 5 noise realizations, PAIRED across models of the
             same cell (manuscript convention: noise draws paired across
             margins/strengths).
  FGSM:      |delta x_k| <= eps/N,  delta x_k = -(y eps/N) sgn(w_k)
             (eqs. eq:fgsm_budget / eq:fgsm_direction); field displacement
             eps * ||w||_1 / N.

Fair metric: conditional accuracy = fraction of clean-correct test samples
still correct under the attack (per noise draw, then averaged); raw attacked
accuracy reported alongside.

Models: supervised baselines (main grid, N=500) + triplet reference
(read-only fig/gaussian_theory_experiment_comparison, N=500, 10 margins),
same seeded test sets.
"""
from __future__ import annotations

import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PKG))  # studies
REPO = os.path.dirname(ROOT)  # repo root
sys.path.insert(0, HERE)
import e4_common as E  # noqa: E402

TAG = "2026-11-18_main"
DATA = os.path.join(ROOT, "data", "processed", "E4_supervised_baseline", TAG)
RUNS = os.path.join(DATA, "runs")
TRIPLET_RUNS = os.path.join(REPO, "fig", "gaussian_theory_experiment_comparison",
                            "data", "runs")
SIGMA_C = (0.5, 1.0)
EPS_VALS = (0.5, 1.0, 2.0)
N_NOISE = 5
N_TEST = 10000


def noise_draws(Delta, N, repeat, seed=20261118):
    """5 paired zeta matrices per cell (n_test x N), shared by all models."""
    rng = np.random.default_rng(seed + 997 * (repeat + 1)
                                + int(round(100 * Delta)))
    return [rng.standard_normal((2 * N_TEST, N)) for _ in range(N_NOISE)]


def eval_model(w, alpha, Delta, N, repeat, x_test, y_test, zetas, h_clean):
    a1 = float(np.mean(np.abs(w)))
    row = dict(alpha=alpha, Delta=Delta, N=N, repeat=repeat,
               M=float(w.mean()), Q=float(w @ w / N), a1=a1,
               Acc=float(np.mean(np.sign(h_clean) == y_test)))
    clean_ok = (np.sign(h_clean) == y_test)
    for c in SIGMA_C:
        sigma = c * Delta
        accs, conds = [], []
        for k in range(N_NOISE):
            h_a = h_clean + (sigma / math.sqrt(N)) * (zetas[k] @ w)
            adv_ok = (np.sign(h_a) == y_test)
            accs.append(float(np.mean(adv_ok)))
            conds.append(float(np.sum(adv_ok & clean_ok) / np.sum(clean_ok)))
        row[f"G_c{c}_Acc"] = float(np.mean(accs))
        row[f"G_c{c}_Cond"] = float(np.mean(conds))
    for eps in EPS_VALS:
        h_a = h_clean - y_test * eps * a1          # field shift eps*||w||_1/N
        adv_ok = (np.sign(h_a) == y_test)
        row[f"F_e{eps}_Acc"] = float(np.mean(adv_ok))
        row[f"F_e{eps}_Cond"] = float(np.sum(adv_ok & clean_ok) / np.sum(clean_ok))
    return row


def main():
    os.makedirs(DATA, exist_ok=True)
    rows = []
    cells = [(a, d) for a in (0.3, 1.2) for d in (0.3, 0.6)]
    for alpha, Delta in cells:
        N = 500
        for rep in range(10):
            x_test, y_test = E.make_test(Delta, N, rep, N_TEST)
            zetas = noise_draws(Delta, N, rep)
            for enc in ("aggregated", "raw3p"):
                for loss in ("logistic", "hinge"):
                    p = os.path.join(RUNS,
                                     f"{enc}_{loss}_a{alpha}_D{Delta}_N{N}_r{rep}.npz")
                    z = np.load(p, allow_pickle=False)
                    rows.append(dict(model="baseline", encoding=enc, loss=loss,
                                     **eval_model(z["w"], alpha, Delta, N, rep,
                                                  x_test, y_test, zetas,
                                                  x_test @ z["w"])))
            tp = os.path.join(TRIPLET_RUNS, f"a{alpha}_D{Delta}_N500_r{rep}.npz")
            if not os.path.exists(tp):
                print(f"[e4_robustness] MISSING triplet run {tp}", flush=True)
                continue
            zt = np.load(tp, allow_pickle=False)
            for m, dFm in enumerate(zt["dF"]):
                w = zt["W"][m]
                rows.append(dict(model="triplet", encoding="triplet", loss="triplet",
                                 dF=float(dFm),
                                 **eval_model(w, alpha, Delta, N, rep,
                                              x_test, y_test, zetas, x_test @ w)))
    path = os.path.join(DATA, "robustness_summary.csv")
    keys = ["model", "encoding", "loss", "dF", "alpha", "Delta", "N", "repeat",
            "M", "Q", "a1", "Acc",
            "G_c0.5_Acc", "G_c0.5_Cond", "G_c1.0_Acc", "G_c1.0_Cond",
            "F_e0.5_Acc", "F_e0.5_Cond", "F_e1.0_Acc", "F_e1.0_Cond",
            "F_e2.0_Acc", "F_e2.0_Cond"]
    with open(path, "w", newline="") as fh:
        dw = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        dw.writeheader()
        dw.writerows(rows)
    print(f"[e4_robustness] wrote {path} ({len(rows)} rows)", flush=True)

    agg = {}
    for r in rows:
        if r["model"] == "triplet":
            key = (r["alpha"], r["Delta"], "triplet", round(float(r["dF"]), 2))
        else:
            key = (r["alpha"], r["Delta"], f"{r['encoding']}_{r['loss']}", "")
        agg.setdefault(key, []).append(r)
    out = []
    for key, recs in agg.items():
        row = dict(alpha=key[0], Delta=key[1], model=key[2], dF=key[3])
        for f in ("Acc", "G_c0.5_Cond", "G_c1.0_Cond",
                  "F_e0.5_Cond", "F_e1.0_Cond", "F_e2.0_Cond",
                  "F_e0.5_Acc", "F_e1.0_Acc", "F_e2.0_Acc"):
            vals = np.array([float(r[f]) for r in recs])
            row[f"{f}_mean"] = float(vals.mean())
            row[f"{f}_sd"] = float(vals.std(ddof=1))
        out.append(row)
    p2 = os.path.join(DATA, "robustness_cell_summary.csv")
    with open(p2, "w", newline="") as fh:
        dw = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        dw.writeheader()
        dw.writerows(out)
    print(f"[e4_robustness] wrote {p2} ({len(out)} cells)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
