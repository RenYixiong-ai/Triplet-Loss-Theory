#!/usr/bin/env python3
"""Redraw the ten-class geometry figure with the K=10 capacity scale b_K marked.

The original summary is read-only; the three conditions and the two datasets
are unchanged.  Only the vertical reference line is replaced: the per-pair
bound 4 is replaced by b_10 = 2K/(K-1) = 20/9, as required for the multiclass
comparison.  Output goes to figure/E6_multiclass_geometry/fig_geometry_bK_E6/.
"""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve()
PHYSA_ROOT = HERE.parents[3]
REPO_ROOT = HERE.parents[4]
SUMMARY = (REPO_ROOT / "fig" / "mnist_fashionmnist_robustness_geometry"
           / "data" / "summary" / "summary.npz")
OUT_DIR = (PHYSA_ROOT / "figure" / "E6_multiclass_geometry"
           / "fig_geometry_bK_E6")

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_e6_bk")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


DATASETS = ["MNIST", "FashionMNIST"]
CONDITIONS = ["clean", "gaussian", "fgsm"]
OBS = ["Acc", "Dminus2", "Dplus2"]

STYLE = {
    "clean": {"label": "Clean", "color": "#333333", "ls": "-", "marker": "o"},
    "gaussian": {"label": r"Gaussian, $\sigma=0.2$", "color": "#0072B2",
                 "ls": "--", "marker": "s"},
    "fgsm": {"label": r"FGSM, $\varepsilon=0.2$", "color": "#D55E00",
             "ls": "-.", "marker": "^"},
}

OBS_LABEL = {"Acc": "Accuracy", "Dminus2": r"$D_-^2$",
             "Dplus2": r"$D_+^2$"}
PANEL_LABEL = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sm = np.load(SUMMARY)
    datasets = list(sm["datasets"])
    dF = sm["dF"]
    conds = list(sm["conditions"])
    obs = list(sm["obs"])
    didx = {ds: datasets.index(ds) for ds in DATASETS}
    cidx = {c: conds.index(c) for c in CONDITIONS}
    oidx = {o: obs.index(o) for o in OBS}
    mean = sm["mean"]
    sd = sm["sd"]

    plt.rcParams.update({"font.size": 10, "mathtext.fontset": "cm",
                         "axes.labelsize": 11, "axes.titlesize": 11})
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True,
                             constrained_layout=True)

    for ri, ds in enumerate(DATASETS):
        for ci, ob in enumerate(OBS):
            ax = axes[ri][ci]
            for cond in CONDITIONS:
                st = STYLE[cond]
                m = mean[didx[ds], cidx[cond], oidx[ob], :]
                s = sd[didx[ds], cidx[cond], oidx[ob], :]
                ax.errorbar(dF, m, yerr=s, color=st["color"], lw=1.3,
                            ls=st["ls"], marker=st["marker"], ms=4.5,
                            mfc="white", mec=st["color"], mew=1.1,
                            capsize=2.0, capthick=0.8, elinewidth=0.9,
                            zorder=4, alpha=0.95)

    for ci, ob in enumerate(OBS):
        vals_lo, vals_hi = [], []
        for ri, ds in enumerate(DATASETS):
            for cond in CONDITIONS:
                m = mean[didx[ds], cidx[cond], oidx[ob], :]
                s = sd[didx[ds], cidx[cond], oidx[ob], :]
                vals_lo.append(m - s)
                vals_hi.append(m + s)
        lo_arr = np.array(vals_lo, dtype=float)
        hi_arr = np.array(vals_hi, dtype=float)
        lo_arr = lo_arr[np.isfinite(lo_arr)]
        hi_arr = hi_arr[np.isfinite(hi_arr)]
        if ob == "Acc":
            lo, hi = 0.0, 1.02
        else:
            lo = 0.0
            hi = float(np.nanmax(hi_arr)) * 1.08 + 1e-6
        for ri in range(2):
            axes[ri][ci].set_ylim(lo, hi)

    b_K = 2.0 * 10.0 / 9.0
    for ri, ds in enumerate(DATASETS):
        axes[ri][0].set_ylabel(ds, fontsize=12)
        for ci in range(3):
            ax = axes[ri][ci]
            ax.grid(True, alpha=0.18, lw=0.5)
            ax.axvline(b_K, color="0.45", ls=":", lw=1.1, zorder=1)
            if ci == 0:
                ax.axhline(0.1, color="0.7", ls="--", lw=0.9, zorder=1)
            ax.text(0.03, 0.96, PANEL_LABEL[ri * 3 + ci],
                    transform=ax.transAxes, va="top", ha="left",
                    fontsize=11, fontweight="bold")
            if ri == 1:
                ax.set_xlabel(r"$d_{\rm F}$")

    for ci, ob in enumerate(OBS):
        axes[0][ci].set_title(OBS_LABEL[ob], fontsize=12)

    handles = []
    for cond in CONDITIONS:
        st = STYLE[cond]
        handles.append(Line2D([], [], color=st["color"], lw=1.3,
                              ls=st["ls"], marker=st["marker"], ms=4.5,
                              mfc="white", mec=st["color"], label=st["label"]))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=10)

    pdf = OUT_DIR / "fig_geometry_bK_E6.pdf"
    png = OUT_DIR / "fig_geometry_bK_E6.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight", dpi=300)
    print(pdf)


if __name__ == "__main__":
    main()
