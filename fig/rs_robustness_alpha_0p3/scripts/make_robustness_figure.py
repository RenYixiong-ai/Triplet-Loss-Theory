"""Build the Gaussian and FGSM robustness triple-panels at alpha=0.3, Delta=0.6.

Two independent 1 x 3 figures:
  Gaussian  (a) Acc_G  (b) D_-,G^2  (c) D_+,G^2   over (d_F, sigma)
  FGSM      (a) Acc_F  (b) D_-,F^2  (c) D_+,F^2   over (d_F, epsilon)

Acc color scale: Gaussian [0.5, 1] (viridis); FGSM [0, 1] (coolwarm, divergent,
centered at 0.5).  Distances use sequential viridis; the same distance type
shares one color scale across both figures (documented in the caption).

Acc = 0.85 (solid) and 0.75 (dashed) threshold lines are overlaid on all three
panels of each figure from the analytic threshold formulas; the FGSM figure also
shows the Acc = 0.5 mean-reversal line (eps_c) as dot-dash.  A dotted vertical
line at d_F = 4 marks the tanh squared-distance upper bound.

Usage:
    python3 make_robustness_figure.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "output")


def _resolve_within(path, base):
    p = path if os.path.isabs(path) else os.path.join(ROOT, path)
    rp = os.path.realpath(p)
    rb = os.path.realpath(ROOT)
    if rp != rb and not rp.startswith(rb + os.sep):
        raise SystemExit("refusing to write outside workspace: " + rp)
    return rp


def load(path):
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    d.close()
    return out


def ceil1(x):
    return float(np.ceil(x * 10) / 10)


def main():
    os.makedirs(OUT, exist_ok=True)
    g = load(_resolve_within(os.path.join(DATA, "robustness_gaussian_delta0p6.npz"), DATA))
    f = load(_resolve_within(os.path.join(DATA, "robustness_fgsm_delta0p6.npz"), DATA))

    dF = g["dF"]
    sigma = g["sigma"]
    eps = f["eps"]

    # shared distance color scales across both figures
    dm_vmax = ceil1(max(float(np.nanmax(g["Dm2"])), float(np.nanmax(f["Dm2"])), 1e-9))
    dp_vmax = ceil1(max(float(np.nanmax(g["Dp2"])), float(np.nanmax(f["Dp2"])), 1e-9))

    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 13.4,
        "axes.labelsize": 14.3,
        "axes.titlesize": 14.3,
        "legend.fontsize": 12.5,
        "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5,
        "savefig.bbox": "tight",
    })

    def panel_label(ax, label):
        ax.set_title(label, loc="left", fontsize=14.3, fontweight="bold", pad=4)

    def bound_vline(ax):
        ax.axvline(4.0, color="0.45", lw=0.7, ls=":", alpha=0.85)

    def contour_lines(ax, xs, y085, y075, yc=None):
        # solid 0.85, dashed 0.75, dot-dash 0.5 (yc)
        ax.plot(xs, y085, color="#d62728", lw=1.0, ls="-")
        ax.plot(xs, y075, color="#1f77b4", lw=1.0, ls="--")
        if yc is not None:
            ax.plot(xs, yc, color="0.15", lw=1.1, ls="-.")

    def style(ax, x, y):
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(y[0], y[-1])
        ax.set_xlabel(r"$d_{\rm F}$")
        ax.tick_params(length=2.5)

    def heatmap(ax, X, Y, Z, vmin, vmax, cmap, ylabel, cbar_label, ticks=None):
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("0.82")
        Zm = np.ma.masked_invalid(Z.T)     # (n_axis, n_dF)
        im = ax.pcolormesh(X, Y, Zm, cmap=cm,
                           norm=mcolors.Normalize(vmin=vmin, vmax=vmax),
                           shading="auto", rasterized=True)
        style(ax, X, Y)
        ax.set_ylabel(ylabel)
        bound_vline(ax)
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label(cbar_label, fontsize=14.3)
        cb.ax.tick_params(labelsize=12.5)
        if ticks is not None:
            cb.set_ticks(ticks)
        return im

    # ---------------- Gaussian figure ----------------
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.4), constrained_layout=True)

    ax = axes[0]
    heatmap(ax, dF, sigma, g["Acc"], 0.5, 1.0, "viridis",
            r"$\sigma$", "Accuracy", ticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    contour_lines(ax, dF, g["sigma_085"], g["sigma_075"])
    panel_label(ax, "(a) Accuracy")

    ax = axes[1]
    heatmap(ax, dF, sigma, g["Dm2"], 0.0, dm_vmax, "viridis",
            r"$\sigma$", r"$D_-^2$")
    contour_lines(ax, dF, g["sigma_085"], g["sigma_075"])
    panel_label(ax, r"(b) $D_-^2$")

    ax = axes[2]
    heatmap(ax, dF, sigma, g["Dp2"], 0.0, dp_vmax, "viridis",
            r"$\sigma$", r"$D_+^2$")
    contour_lines(ax, dF, g["sigma_085"], g["sigma_075"])
    panel_label(ax, r"(c) $D_+^2$")

    fig.savefig(os.path.join(OUT, "rs_alpha_0p3_gaussian_robustness.pdf"), dpi=300)
    fig.savefig(os.path.join(OUT, "rs_alpha_0p3_gaussian_robustness.png"), dpi=300)
    plt.close(fig)

    # ---------------- FGSM figure ----------------
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.4), constrained_layout=True)

    ax = axes[0]
    heatmap(ax, dF, eps, f["Acc"], 0.0, 1.0, "coolwarm",
            r"$\varepsilon$", "Accuracy", ticks=[0.0, 0.25, 0.5, 0.75, 1.0])
    contour_lines(ax, dF, f["eps_085"], f["eps_075"], f["eps_c"])
    panel_label(ax, "(a) Accuracy")

    ax = axes[1]
    heatmap(ax, dF, eps, f["Dm2"], 0.0, dm_vmax, "viridis",
            r"$\varepsilon$", r"$D_-^2$")
    contour_lines(ax, dF, f["eps_085"], f["eps_075"], f["eps_c"])
    panel_label(ax, r"(b) $D_-^2$")

    ax = axes[2]
    heatmap(ax, dF, eps, f["Dp2"], 0.0, dp_vmax, "viridis",
            r"$\varepsilon$", r"$D_+^2$")
    contour_lines(ax, dF, f["eps_085"], f["eps_075"], f["eps_c"])
    panel_label(ax, r"(c) $D_+^2$")

    fig.savefig(os.path.join(OUT, "rs_alpha_0p3_fgsm_robustness.pdf"), dpi=300)
    fig.savefig(os.path.join(OUT, "rs_alpha_0p3_fgsm_robustness.png"), dpi=300)
    plt.close(fig)

    print(f"shared D_-^2 colorbar [0, {dm_vmax}]  D_+^2 colorbar [0, {dp_vmax}]")
    print("wrote gaussian and fgsm robustness figures to output/")


if __name__ == "__main__":
    sys.exit(main())
