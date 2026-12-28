#!/usr/bin/env python3
"""Noise-precision diagnostic (PLAN.md Sec. 7.3).

On the fixed audit points (repeat 0, margins {0,2,4.5}, sigma in {0.1,0.2,0.3})
evaluate K=20 independent Gaussian-noise realisations for:
  - all 12 Gaussian (alpha, Delta, N) combos;
  - both image datasets.
Reports the within-model sample sd over 20 realisations and the implied
standard error of the K=5 mean (sd/sqrt(5)); escalation to K=20 is triggered
when sd/sqrt(5) > 0.002 (Acc) or > 0.01 (either distance).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, out_path, derive_seed, load_config, atomic_write_json
import gaussian_core as gc
import image_core as ic
import image_attack as ia

REPO = os.path.realpath(os.path.join(ROOT, "..", ".."))
GAUSS_RUNS = os.path.join(REPO, "fig", "gaussian_theory_experiment_comparison", "data", "runs")
IMAGE_RUNS = os.path.join(REPO, "fig", "mnist_fashionmnist_robustness_geometry", "data", "runs")
DATASETS_DIR = os.path.join(REPO, "fig", "mnist_fashionmnist_robustness_geometry", "data", "datasets")

K = 20
ACC_TH = 0.002
DIST_TH = 0.01


def gaussian_noise_precision(cfg):
    g = cfg["gaussian"]
    margins = cfg["noise_precision"]["gaussian"]["margins"]
    sigmas = cfg["noise_precision"]["gaussian"]["sigmas"]
    repeat = cfg["noise_precision"]["gaussian"]["repeat"]
    rows = []
    for alpha in g["alphas"]:
        for Delta in g["deltas"]:
            for N in g["Ns"]:
                X, y = gc.make_test(Delta, N, repeat, g["test_per_class"])
                rec = gc.load_weights(GAUSS_RUNS, alpha, Delta, N, repeat)
                W = rec["W"]
                # K=20 base noise projections per margin
                ZETA = np.stack([
                    np.random.default_rng(derive_seed("gaussian_noise", "noise", Delta=Delta, N=N, repeat=repeat, k=k)).standard_normal((2 * g["test_per_class"], N))
                    for k in range(K)])
                for m in margins:
                    fi = int(np.where(np.isclose(rec["dF"], m))[0][0])
                    w = W[fi]
                    h = X @ w
                    proj = (ZETA @ w) / np.sqrt(N)  # (K, n); PLAN 12.1 scaling
                    for sigma in sigmas:
                        accs = []; dps = []; dms = []
                        for k in range(K):
                            h_adv = h + sigma * proj[k]
                            emb = np.tanh(h_adv)
                            accs.append(float(np.mean((y * h_adv > 0).astype(float))))
                            dp, dm = gc.distance_moments_scalar(emb, y)
                            dps.append(dp); dms.append(dm)
                        accs = np.array(accs); dps = np.array(dps); dms = np.array(dms)
                        rows.append(dict(
                            kind="gaussian", alpha=alpha, Delta=Delta, N=N, dF=m, sigma=sigma,
                            acc_mean=float(accs.mean()), acc_sd=float(accs.std(ddof=1)),
                            acc_se5=float(accs.std(ddof=1) / np.sqrt(5)),
                            Dp_sd=float(dps.std(ddof=1)), Dp_se5=float(dps.std(ddof=1) / np.sqrt(5)),
                            Dm_sd=float(dms.std(ddof=1)), Dm_se5=float(dms.std(ddof=1) / np.sqrt(5)),
                            escalate=bool(accs.std(ddof=1) / np.sqrt(5) > ACC_TH
                                          or dps.std(ddof=1) / np.sqrt(5) > DIST_TH
                                          or dms.std(ddof=1) / np.sqrt(5) > DIST_TH)))
    return rows


def image_noise_precision(cfg):
    margins = cfg["noise_precision"]["image"]["margins"]
    sigmas = cfg["noise_precision"]["image"]["sigmas"]
    repeat = cfg["noise_precision"]["image"]["repeat"]
    rows = []
    device = torch.device("cpu")
    for ds in cfg["image"]["datasets"]:
        _tx, _ty, test_x, test_y = ic.load_dataset(DATASETS_DIR, ds)
        noise = ic.make_gaussian_noise(ds, repeat, len(test_x), K)
        for m in margins:
            fi = cfg["image"]["margins"].index(m)
            enc, clf = ic.load_model(IMAGE_RUNS, ds, repeat, fi, device)
            enc.eval(); clf.eval()
            for sigma in sigmas:
                accs = []; dps = []; dms = []
                for k in range(K):
                    xg = torch.clamp(test_x + sigma * noise[k], 0.0, 1.0)
                    with torch.no_grad():
                        Z, L = ia.forward(enc, clf, xg, 512)
                    met = ia._metrics_from_logits(L, test_y)
                    geo = ia._geometry(Z, test_y)
                    accs.append(met["acc"]); dps.append(geo["Dplus2"]); dms.append(geo["Dminus2"])
                accs = np.array(accs); dps = np.array(dps); dms = np.array(dms)
                rows.append(dict(
                    kind="image", dataset=ds, dF=m, sigma=sigma,
                    acc_mean=float(accs.mean()), acc_sd=float(accs.std(ddof=1)),
                    acc_se5=float(accs.std(ddof=1) / np.sqrt(5)),
                    Dp_sd=float(dps.std(ddof=1)), Dp_se5=float(dps.std(ddof=1) / np.sqrt(5)),
                    Dm_sd=float(dms.std(ddof=1)), Dm_se5=float(dms.std(ddof=1) / np.sqrt(5)),
                    escalate=bool(accs.std(ddof=1) / np.sqrt(5) > ACC_TH
                                  or dps.std(ddof=1) / np.sqrt(5) > DIST_TH
                                  or dms.std(ddof=1) / np.sqrt(5) > DIST_TH)))
    return rows


def main():
    cfg = load_config()
    torch.set_num_threads(int(cfg["environment"]["torch_threads"]))
    t0 = time.time()
    g = gaussian_noise_precision(cfg)
    i = image_noise_precision(cfg)
    all_rows = g + i
    n_esc = sum(1 for r in all_rows if r["escalate"])
    result = dict(
        check="noise_precision_7.3", K=K, acc_threshold=ACC_TH, dist_threshold=DIST_TH,
        n_points=len(all_rows), n_escalate=n_esc, rows=all_rows,
        note="escalate to K=20 if sd/sqrt(5) exceeds thresholds",
        elapsed_s=round(time.time() - t0, 2))
    atomic_write_json(out_path("data", "diagnostics", "noise_precision.json"), result)
    print(f"[noise_precision] {len(all_rows)} points, {n_esc} escalate, {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
