#!/usr/bin/env python3
"""Hinge-active fraction for the reused K=10 MNIST runs (R1-M4 evidence).

The original K=10 summary does not contain the hinge-active fraction; we
recompute it from the stored encoder weights (read-only). Output:
    data/processed/E6_multiclass_geometry/2026-11-18_main/k10_hinge.csv
"""
from __future__ import annotations
import glob, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
PR_ROOT = os.path.abspath(os.path.join(PKG, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(PR_ROOT, ".."))
sys.path.insert(0, HERE)
import e6_subset_experiment as e6

RUNS = os.path.join(REPO_ROOT, "fig", "mnist_fashionmnist_robustness_geometry", "data", "runs")
OUT = os.path.join(PR_ROOT, "data", "processed", "E6_multiclass_geometry", "2026-11-18_main", "k10_hinge.csv")


def main():
    files = sorted(glob.glob(os.path.join(RUNS, "MNIST_r*.npz")))
    print(f"[runs] {len(files)}")
    acc = {}
    geo = {}
    margins = None
    for f in files:
        d = np.load(f, allow_pickle=True)
        margins = np.array(d["dF"], dtype=float)
        _, _, te_x, te_y = e6.load_dataset_raw("MNIST")
        n_rep = len(margins)
        for j, dF in enumerate(margins):
            model = e6.Encoder(784, 256, 64, 1e-12)
            model.load_state_dict({
                "fc1.weight": torch.tensor(d["fc1_w"][j]),
                "fc1.bias": torch.tensor(d["fc1_b"][j]),
                "fc2.weight": torch.tensor(d["fc2_w"][j]),
                "fc2.bias": torch.tensor(d["fc2_b"][j]),
            })
            model.eval()
            Z = e6.compute_embeddings(model, te_x, "cpu")
            seed = 1234 + 17 * j + int(d["repeat"])
            haf, _ = e6.hinge_active_fraction(Z, te_y, float(dF), seed)
            acc.setdefault(float(dF), []).append(haf)
            dm = e6.distance_moments(Z, te_y, 10)
            geo.setdefault(float(dF), []).append((dm["mu2"], dm["mmin"]))
        print(f"[done] {os.path.basename(f)}")
    rows = []
    for dF in sorted(acc):
        vals = np.array(acc[dF])
        rows.append((dF, vals.mean(), vals.std(ddof=1)))
    geo_rows = []
    for dF in sorted(acc):
        vals = np.array(geo[dF])
        geo_rows.append((dF, vals[:, 0].mean(), vals[:, 1].mean()))
    with open(OUT, "w") as fh:
        fh.write("dF,hinge_active_mean,hinge_active_sd,mu2_mean,mmin_mean\n")
        for (dF, m, s), (_, mu2, mmin) in zip(rows, geo_rows):
            fh.write(f"{dF:.1f},{m:.6f},{s:.6f},{mu2:.6f},{mmin:.6f}\n")
    print(f"[write] {OUT}")
    for (dF, m, s), (_, mu2, mmin) in zip(rows, geo_rows):
        print(f"  dF={dF:4.1f} haf={m:.3f}±{s:.3f} mu2={mu2:.2e} mmin={mmin:.3f}")


if __name__ == "__main__":
    main()
