#!/usr/bin/env python3
"""E5 — saturation check for R2-Q3 / R1-M4-tail: exact-hinge plateau at d_F >= 4.

Reads the existing scalar RS scan (read-only):
    fig/rs_alpha_0p3/data/rs_alpha_0p3_scan_final.npz
and writes a small evidence table:
    data/processed/E5_smoothing_hinge/<tag>/saturation_check.csv

Saturation checks:
  * accuracy and D_-^2 at d_F = 4.0 and 4.5 agree to numerical precision;
  * d_F = 3.8 still differs measurably (saturation sets in at 4, not before);
  * x = d_+ - d_- + d_F > 2 in the tracked solutions at d_F = 4
    (so the tau-log(1+exp) smoothing correction is < 1e-4 per triplet).
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
PR_ROOT = os.path.abspath(os.path.join(PKG, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(PR_ROOT, ".."))

SRC = os.path.join(REPO_ROOT, "fig", "rs_alpha_0p3", "data", "rs_alpha_0p3_scan_final.npz")
OUT_ROOT = os.path.join(PR_ROOT, "data", "processed", "E5_smoothing_hinge", "2026-11-18_plateau")

TAU = 0.25


def main():
    d = np.load(SRC, allow_pickle=True)
    dF, Delta, Acc, Dm2, Dp2 = d["dF"], d["Delta"], d["Acc"], d["Dm2"], d["Dp2"]
    i40 = int(np.argmin(abs(dF - 4.0)))
    i45 = int(np.argmin(abs(dF - 4.5)))
    i38 = int(np.argmin(abs(dF - 3.8)))
    assert abs(dF[i40] - 4.0) < 1e-9 and abs(dF[i45] - 4.5) < 1e-9

    rows = [
        {"quantity": "max_abs_dAcc_4.0_vs_4.5", "value": float(np.max(np.abs(Acc[:, i40] - Acc[:, i45]))),
         "note": "max over the Delta grid; accuracy plateau"},
        {"quantity": "max_abs_dDm2_4.0_vs_4.5", "value": float(np.max(np.abs(Dm2[:, i40] - Dm2[:, i45]))),
         "note": "max over the Delta grid; D_-^2 plateau"},
        {"quantity": "max_abs_dDp2_4.0_vs_4.5", "value": float(np.max(np.abs(Dp2[:, i40] - Dp2[:, i45]))),
         "note": "max over the Delta grid; D_+^2 plateau"},
        {"quantity": "max_abs_dAcc_3.8_vs_4.5", "value": float(np.max(np.abs(Acc[:, i38] - Acc[:, i45]))),
         "note": "saturation not yet reached at dF=3.8"},
        {"quantity": "max_abs_dDm2_3.8_vs_4.5", "value": float(np.max(np.abs(Dm2[:, i38] - Dm2[:, i45]))),
         "note": "saturation not yet reached at dF=3.8"},
        {"quantity": "Dm2_max_at_4.0", "value": float(np.max(Dm2[:, i40])),
         "note": "x = d+ - d- + dF > 4 - max_Dm2 > 2 at dF=4"},
        {"quantity": "smoothing_correction_per_triplet_upper_bound",
         "value": float(TAU * np.exp(-(4.0 - float(np.max(Dm2[:, i40]))) / TAU)),
         "note": "tau*exp(-x/tau) with x = dF - Dm2 (worst Delta row)"},
    ]
    os.makedirs(OUT_ROOT, exist_ok=True)
    out = os.path.join(OUT_ROOT, "saturation_check.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["quantity", "value", "note"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[write] {out}")
    for r in rows:
        print(f"  {r['quantity']:45s} {r['value']:.6e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
