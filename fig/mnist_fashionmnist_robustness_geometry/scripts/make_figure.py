#!/usr/bin/env python3
"""Draw the 2x3 MNIST/FashionMNIST robustness-geometry figure.

Reads only saved results (data/summary/summary.npz); this script never runs a
training or theory solve.  Layout (PLAN.md Sec. 2): top row MNIST, bottom row
FashionMNIST; columns Accuracy / D_-^2 / D_+^2; x-axis d_F everywhere.  Each
panel has three experiment curves with error bars (mean +/- sample sd, n=10,
ddof=1): Clean (black solid, circles), Gaussian sigma=0.2 (blue dashed,
squares), FGSM eps=0.2 (orange dash-dot, triangles).
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# keep controllable caches inside this task directory (AGENTS.md Sec. 6)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "tmp", "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(ROOT, "tmp", "cache"))
os.environ.setdefault("TMPDIR", os.path.join(ROOT, "tmp"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
SUMMARY = os.path.join(ROOT, "data", "summary", "summary.npz")
OUT_DIR = os.path.join(ROOT, "output")

# dataset order: MNIST top, FashionMNIST bottom
DATASETS = ["MNIST", "FashionMNIST"]
CONDITIONS = ["clean", "gaussian", "fgsm"]
OBS = ["Acc", "Dminus2", "Dplus2"]

STYLE = {
    "clean":    {"label": "Clean",             "color": "#333333", "ls": "-",   "marker": "o"},
    "gaussian": {"label": r"Gaussian, $\sigma=0.2$", "color": "#0072B2", "ls": "--",  "marker": "s"},
    "fgsm":     {"label": r"FGSM, $\varepsilon=0.2$", "color": "#D55E00", "ls": "-.",  "marker": "^"},
}

OBS_LABEL = {"Acc": "Accuracy", "Dminus2": r"$D_-^2$", "Dplus2": r"$D_+^2$"}
PANEL_LABEL = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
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

    # ---- draw the three experiment curves per panel ----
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

    # ---- shared y-limits per column (same for both rows) ----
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
            lo = 0.0
            hi = 1.02
        else:
            lo = 0.0
            hi = float(np.nanmax(hi_arr)) * 1.08 + 1e-6
        for ri in range(2):
            axes[ri][ci].set_ylim(lo, hi)

    # ---- labels, titles, panel labels, reference lines ----
    for ri, ds in enumerate(DATASETS):
        axes[ri][0].set_ylabel(ds, fontsize=12)
        for ci in range(3):
            ax = axes[ri][ci]
            ax.grid(True, alpha=0.18, lw=0.5)
            ax.axvline(4.0, color="0.45", ls=":", lw=1.1, zorder=1)
            if ci == 0:
                ax.axhline(0.1, color="0.7", ls="--", lw=0.9, zorder=1)
            ax.text(0.03, 0.96, PANEL_LABEL[ri * 3 + ci], transform=ax.transAxes,
                    va="top", ha="left", fontsize=11, fontweight="bold")
            if ri == 1:
                ax.set_xlabel(r"$d_{\rm F}$")

    for ci, ob in enumerate(OBS):
        axes[0][ci].set_title(OBS_LABEL[ob], fontsize=12)

    # ---- shared legend ----
    handles = []
    for cond in CONDITIONS:
        st = STYLE[cond]
        handles.append(Line2D([], [], color=st["color"], lw=1.3, ls=st["ls"],
                              marker=st["marker"], ms=4.5, mfc="white",
                              mec=st["color"], label=st["label"]))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=10)

    pdf = os.path.join(OUT_DIR, "mnist_fashionmnist_robustness_geometry.pdf")
    png = os.path.join(OUT_DIR, "mnist_fashionmnist_robustness_geometry.png")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight", dpi=300)
    print(f"[make_figure] wrote {pdf}", flush=True)
    print(f"[make_figure] wrote {png}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
