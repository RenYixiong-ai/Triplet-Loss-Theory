# =============================================================================
# e8_r2q2_response_figure.py -- combined 2-panel figure for the R2-Q2 reply.
#
# Panel (a): trace vs spectrum -- clean accuracy vs margin for isotropic and
#             power-law spectra lambda_k ~ k^{-gamma} at fixed trace 0.36.
# Panel (b): signal-eigenbasis angle -- clean accuracy vs margin for a two-scale
#             spectrum with the signal rotated across the low/high-noise blocks.
#
# Usage:
#   cd code/E8_anisotropic
#   python3 scripts/e8_r2q2_response_figure.py --config config/config.json
# =============================================================================
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.dirname(HERE)

sys.path.insert(0, os.path.abspath(os.path.join(PACKAGE, "..", "common")))
import response_style  # noqa: E402


def load(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def fv(r, k):
    try:
        return float(r[k])
    except (ValueError, TypeError):
        return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config) as fh:
        cfg = json.load(fh)
    tag = cfg["output"]["tag"]
    data = os.path.join(PACKAGE, cfg["output"]["data_dir"], tag)

    spec_cases = load(os.path.join(data, "special_cases.csv"))
    spec_scan = load(os.path.join(data, "spectral_scan.csv"))

    response_style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(response_style.FIG_WIDTH, 5.2))

    # --- (a) trace vs spectrum ---
    ax = axes[0]
    iso = [r for r in spec_cases if r["case"] == "isotropic"]
    ax.plot([fv(r, "dF") for r in iso], [fv(r, "accuracy") for r in iso],
            "ko-", ms=4.5, label=r"isotropic ($\mathrm{Tr}\Sigma_0/N=\Delta^2$)")
    for gamma in ["0.5", "1.0", "2.0"]:
        r = [x for x in spec_scan
             if x["family"] == "powerlaw" and abs(fv(x, "key") - float(gamma)) < 1e-9]
        ax.plot([fv(x, "dF") for x in r], [fv(x, "accuracy") for x in r],
                "o-", ms=4.5, label=rf"power-law $\gamma={gamma}$")
    ax.set_xlabel(r"margin $d_F$")
    ax.set_ylabel("clean accuracy")
    ax.set_title("(a) trace vs spectrum (fixed trace)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)

    # --- (b) signal-eigenbasis angle ---
    ax = axes[1]
    for sfrac in ["0.0", "0.25", "0.5", "0.75", "1.0"]:
        r = [x for x in spec_scan
             if x["family"] == "signal_angle" and abs(fv(x, "key") - float(sfrac)) < 1e-9]
        ax.plot([fv(x, "dF") for x in r], [fv(x, "accuracy") for x in r],
                "o-", ms=4.5, label=rf"signal frac hi-noise $={sfrac}$")
    ax.set_xlabel(r"margin $d_F$")
    ax.set_ylabel("clean accuracy")
    ax.set_title("(b) signal-eigenbasis angle (two-scale)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)

    fig.subplots_adjust(left=0.085, right=0.99, top=0.93, bottom=0.36, wspace=0.30)
    out = os.path.join(PACKAGE, cfg["output"]["figure_dir"],
                       "fig_anisotropic_r2q2_response.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    print(f"[E8] wrote {out}")


if __name__ == "__main__":
    main()
