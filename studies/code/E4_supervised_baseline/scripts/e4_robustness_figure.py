#!/usr/bin/env python3
"""E4 robustness figure: conditional accuracy under Gaussian / FGSM attacks.

Panels (Delta = 0.6): rows alpha = 0.3, 1.2; columns:
  G sigma=0.3 (0.5 Delta), G sigma=0.6 (1.0 Delta),
  FGSM eps=0.5, FGSM eps=1.0.
x = triplet margin d_F; triplet conditional accuracy (mean +- sd over 10
repeats) as the curve; the four supervised baselines as horizontal lines
(mean +- sd, N=500).  Conditional accuracy = fraction of clean-correct
samples still correct under the attack (fair metric across different clean
accuracies).  Reads robustness_cell_summary.csv.
"""
from __future__ import annotations

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PKG))  # studies
TAG = "2026-11-18_main"
DATA = os.path.join(ROOT, "data", "processed", "E4_supervised_baseline", TAG)
FIG = os.path.join(ROOT, "figure", "E4_supervised_baseline")


def load(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def main():
    os.makedirs(FIG, exist_ok=True)
    rows = load(os.path.join(DATA, "robustness_cell_summary.csv"))
    colors = {"aggregated_logistic": "#2ca02c", "aggregated_hinge": "#98df8a",
              "raw3p_logistic": "#d62728", "raw3p_hinge": "#ff9896"}
    panels = [(r"Gaussian $\sigma{=}0.5\Delta$", "G_c0.5_Cond"),
              (r"Gaussian $\sigma{=}1.0\Delta$", "G_c1.0_Cond"),
              (r"FGSM $\epsilon{=}0.5$", "F_e0.5_Cond"),
              (r"FGSM $\epsilon{=}1.0$", "F_e1.0_Cond")]
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.2))
    for i, alpha in enumerate((0.3, 1.2)):
        trip = sorted([r for r in rows if float(r["alpha"]) == alpha
                       and float(r["Delta"]) == 0.6 and r["model"] == "triplet"],
                      key=lambda r: float(r["dF"]))
        dF = [float(r["dF"]) for r in trip]
        for c, (title, f) in enumerate(panels):
            ax = axes[i][c]
            y = [float(r[f"{f}_mean"]) for r in trip]
            sd = [float(r[f"{f}_sd"]) for r in trip]
            first = (i == 0 and c == 0)
            ax.plot(dF, y, color="#1f77b4", lw=2.2,
                    label=(r"triplet (margin $d_{\rm F}$)" if first else None))
            ax.fill_between(dF, [a - b for a, b in zip(y, sd)],
                            [a + b for a, b in zip(y, sd)],
                            color="#1f77b4", alpha=0.15)
            for enc in ("aggregated", "raw3p"):
                for loss in ("logistic", "hinge"):
                    key = f"{enc}_{loss}"
                    r = [r for r in rows if float(r["alpha"]) == alpha
                         and float(r["Delta"]) == 0.6 and r["model"] == key][0]
                    m = float(r[f"{f}_mean"])
                    s = float(r[f"{f}_sd"])
                    ax.axhline(m, color=colors[key], lw=1.7,
                               ls="--" if loss == "logistic" else ":",
                               label=(f"{enc} {loss}" if first else None))
                    ax.fill_between([0, 4.5], m - s, m + s,
                                    color=colors[key], alpha=0.08)
            ax.set_title(f"{title}", fontsize=10)
            ax.set_xlabel(r"margin $d_{\rm F}$")
            if c == 0:
                ax.set_ylabel(rf"$\alpha={alpha}$: conditional accuracy")
            if first:
                ax.legend(fontsize=7, loc="lower left", framealpha=0.9)
    fig.suptitle("Conditional accuracy under test-time attacks (Delta = 0.6, N = 500): "
                 "triplet vs supervised baselines\n"
                 "conditional = fraction of clean-correct samples still correct "
                 "under the attack (fair across clean accuracies)",
                 fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_robustness_E4.{ext}"), dpi=160)
    plt.close(fig)
    print(f"[e4_robustness_figure] wrote {FIG}/fig_robustness_E4.{{pdf,png}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
