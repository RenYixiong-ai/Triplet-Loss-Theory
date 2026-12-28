#!/usr/bin/env python3
"""Draw the 2x3 Gaussian theory-vs-experiment comparison figure.

Reads only saved results (data/theory/theory_lines.npz and
data/summary/summary.npz); this script never runs a training or theory solve.

Layout (PLAN.md Sec. 2): top row alpha=0.3, bottom row alpha=1.2; columns
Acc, D_-^2, D_+^2; x-axis d_F everywhere.  Per panel: two beta=20 finite-T RS
theory curves (Delta=0.3 blue #0072B2, Delta=0.6 orange #D55E00, thick solid)
and six experiment series (N=100 circle, N=200 square, N=500 triangle; thin
dashed, hollow markers, error bars = mean +/- sample sd with ddof=1).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
THEORY = os.path.join(ROOT, "data", "theory", "theory_lines.npz")
SUMMARY = os.path.join(ROOT, "data", "summary", "summary.npz")
OUT_DIR = os.path.join(ROOT, "output")

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
MARKERS = {100: "o", 200: "s", 500: "^"}
# theory_lines.npz stores distances as Dm2/Dp2; summary uses Dminus2/Dplus2
TH_OBS = {"Acc": "Acc", "Dminus2": "Dm2", "Dplus2": "Dp2"}

PANEL = [(0, 0, "Acc"), (0, 1, "Dm2"), (0, 2, "Dp2"),
         (1, 0, "Acc"), (1, 1, "Dm2"), (1, 2, "Dp2")]
PANEL_LABEL = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
YLABEL = {"Acc": "Accuracy", "Dm2": r"$D_-^2$", "Dp2": r"$D_+^2$"}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    th = np.load(THEORY)
    sm = np.load(SUMMARY)
    alphas = [float(a) for a in sm["alphas"]]
    deltas = [float(d) for d in sm["deltas"]]
    Ns = [int(n) for n in sm["Ns"]]
    dF = sm["dF"]

    plt.rcParams.update({"font.size": 10, "mathtext.fontset": "cm",
                         "axes.labelsize": 11, "axes.titlesize": 11})
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True,
                             constrained_layout=True)

    # ---- draw theory lines (shared across both rows) ----
    th_dF = th["dF"]
    for row, alpha in enumerate(alphas):
        for col, obs in enumerate(("Acc", "Dminus2", "Dplus2")):
            ax = axes[row][col]
            ai = row
            for dj, dl in enumerate(deltas):
                color = C_BLUE if dj == 0 else C_ORANGE
                ax.plot(th_dF, th[TH_OBS[obs]][ai, dj, :], color=color, lw=2.2,
                        ls="-", zorder=3)

    # ---- draw experiment series ----
    for row, alpha in enumerate(alphas):
        for col, obs in enumerate(("Acc", "Dminus2", "Dplus2")):
            ax = axes[row][col]
            ai = row
            for dj, dl in enumerate(deltas):
                color = C_BLUE if dj == 0 else C_ORANGE
                for nk, N in enumerate(Ns):
                    mean = sm[f"{obs}_mean"][ai, dj, nk, :]
                    sd = sm[f"{obs}_sd"][ai, dj, nk, :]
                    ax.errorbar(dF, mean, yerr=sd, color=color, lw=1.1,
                                ls="--", marker=MARKERS[N], ms=4.5,
                                mfc="white", mec=color, mew=1.1,
                                capsize=2.0, capthick=0.8, elinewidth=0.9,
                                zorder=4, alpha=0.95)

    # ---- common y-limits per column (same for both rows) ----
    ylim = {0: (0.5, 1.02), 1: None, 2: None}
    for col, obs in enumerate(("Acc", "Dminus2", "Dplus2")):
        if obs == "Acc":
            lo, hi = 0.5, 1.02
        else:
            vals = []
            for ai in range(len(alphas)):
                for dj in range(len(deltas)):
                    vals.extend(th[TH_OBS[obs]][ai, dj, :])
                    for nk in range(len(Ns)):
                        vals.extend(sm[f"{obs}_mean"][ai, dj, nk, :])
                        vals.extend(sm[f"{obs}_mean"][ai, dj, nk, :]
                                   + sm[f"{obs}_sd"][ai, dj, nk, :])
            v = np.array(vals, dtype=float)
            v = v[np.isfinite(v)]
            hi = float(np.nanmax(v)) * 1.08 + 1e-6
            lo = 0.0
        ylim[col] = (lo, hi)
        for row in range(2):
            axes[row][col].set_ylim(lo, hi)

    # ---- labels, titles, panel labels ----
    for row in range(2):
        axes[row][0].set_ylabel(r"$\alpha = $" + f"{alphas[row]:g}",
                                fontsize=12)
        for col in range(3):
            ax = axes[row][col]
            ax.grid(True, alpha=0.18, lw=0.5)
            ax.axvline(4.0, color="0.45", ls=":", lw=1.1, zorder=1)
            ax.text(0.03, 0.96, PANEL_LABEL[row * 3 + col], transform=ax.transAxes,
                    va="top", ha="left", fontsize=11, fontweight="bold")
            if row == 1:
                ax.set_xlabel(r"$d_{\rm F}$")

    # column titles (top row)
    titles = {"Acc": "Accuracy", "Dminus2": r"$D_-^2$", "Dplus2": r"$D_+^2$"}
    for col, obs in enumerate(("Acc", "Dminus2", "Dplus2")):
        axes[0][col].set_title(titles[obs], fontsize=12)

    # ---- shared legend ----
    handles = []
    handles.append(Line2D([], [], color=C_BLUE, lw=2.2, label=r"$\Delta=0.3$"))
    handles.append(Line2D([], [], color=C_ORANGE, lw=2.2, label=r"$\Delta=0.6$"))
    handles.append(Line2D([], [], color="0.25", lw=2.2, ls="-",
                          label=r"RS theory ($\beta=20$)"))
    for N in Ns:
        handles.append(Line2D([], [], color="0.25", lw=1.1, ls="--",
                              marker=MARKERS[N], ms=4.5, mfc="white", mec="0.25",
                              label=f"$N={N}$"))
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=10)

    pdf = os.path.join(OUT_DIR, "gaussian_theory_experiment_comparison.pdf")
    png = os.path.join(OUT_DIR, "gaussian_theory_experiment_comparison.png")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight", dpi=300)
    print(f"[make_figure] wrote {pdf}", flush=True)
    print(f"[make_figure] wrote {png}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
