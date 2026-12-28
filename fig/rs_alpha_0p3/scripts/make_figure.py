"""Build the 2x3 RS figure for alpha = 0.3 (finite temperature, matched quadrature).

Panels:
  (a) Accuracy heatmap over (dF, Delta) with the Acc = 0.9 iso-accuracy contour
  (b) inter-class squared distance D_-^2 heatmap
  (c) intra-class squared distance D_+^2 heatmap
  (d) Accuracy vs dF at three fixed Delta (horizontal Acc = 0.9 reference)
  (e) D_-^2 vs dF at three fixed Delta
  (f) D_+^2 vs dF at three fixed Delta

The two distance panels share one color scale (0 .. vmax) so their absolute
magnitudes can be compared directly; this deliberate choice replaces the legacy
per-panel auto-scaling and is documented in output/caption.md.

Usage:
    python3 make_figure.py [data/<tag>.npz] [output_basename]

Input/output paths are resolved against this directory (data/ and output/) and
are boundary-checked: absolute paths, '..' and symlinks that would write outside
this workspace are rejected.
"""
from __future__ import annotations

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

CROSS_SECTIONS = [0.3, 0.4, 0.5, 0.6, 0.7]
CS_COLORS = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd"]
CONTOUR_LEVEL = 0.9
CONTOUR_COLOR = "#d62728"
REF_COLOR = "0.20"
BOUND_COLOR = "0.45"
DF_BOUND = 4.0
ACC_CMAP = "viridis"
DIST_CMAP = "viridis"


def _resolve_within(path, base):
    # Relative paths resolve against this directory (ROOT), not the CWD.
    p = path if os.path.isabs(path) else os.path.join(ROOT, path)
    rp = os.path.realpath(p)
    rb = os.path.realpath(ROOT)
    if rp != rb and not rp.startswith(rb + os.sep):
        raise SystemExit("refusing to write outside workspace: " + rp)
    return rp


def load(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    out = {k: d[k] for k in d.files}
    d.close()
    return out


def main():
    npz_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        DATA, "rs_alpha_0p3_scan_final.npz")
    npz_path = _resolve_within(npz_path, DATA)

    out_base = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        OUT, "rs_alpha_0p3_geometry")
    out_base = _resolve_within(out_base, OUT)

    data = load(npz_path)
    dF = np.asarray(data["dF"], dtype=float)
    Delta = np.asarray(data["Delta"], dtype=float)
    Acc = np.asarray(data["Acc"], dtype=float)
    Dm2 = np.asarray(data["Dm2"], dtype=float)
    Dp2 = np.asarray(data["Dp2"], dtype=float)

    cs_idx = [int(np.argmin(np.abs(Delta - c))) for c in CROSS_SECTIONS]
    cs_vals = [float(Delta[i]) for i in cs_idx]

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": 8.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "savefig.bbox": "tight",
    })

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2), constrained_layout=True)

    def panel_label(ax, label):
        ax.set_title(label, loc="left", fontsize=10, fontweight="bold", pad=4)

    def add_cross_hlines(ax):
        for c, col in zip(cs_vals, CS_COLORS):
            ax.axhline(c, color=col, lw=0.7, ls="--", alpha=0.85)

    def add_bound_vline(ax):
        ax.axvline(DF_BOUND, color=BOUND_COLOR, lw=0.7, ls=":", alpha=0.85)

    def style_heat_axes(ax):
        ax.set_xlim(dF[0], dF[-1])
        ax.set_ylim(Delta[0], Delta[-1])
        ax.set_xlabel(r"$d_{\rm F}$")
        ax.set_ylabel(r"$\Delta$")
        ax.tick_params(length=2.5)

    dmax = max(float(np.nanmax(Dm2)), float(np.nanmax(Dp2)), 1e-12)
    dvmax = float(np.ceil(dmax * 10) / 10) if np.isfinite(dmax) else 2.0

    def heatmap(ax, Z, vmin, vmax, cmap, cbar_label, ticks=None):
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("0.82")
        Zm = np.ma.masked_invalid(Z)
        im = ax.pcolormesh(dF, Delta, Zm, cmap=cm,
                           norm=mcolors.Normalize(vmin=vmin, vmax=vmax),
                           shading="auto", rasterized=True)
        style_heat_axes(ax)
        add_cross_hlines(ax)
        add_bound_vline(ax)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label(cbar_label)
        cb.ax.tick_params(labelsize=7.5)
        if ticks is not None:
            cb.set_ticks(ticks)
        return im

    ax = axes[0, 0]
    im = heatmap(ax, Acc, 0.5, 1.0, ACC_CMAP, "Accuracy",
                 ticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    Acc_m = np.ma.masked_invalid(Acc)
    CS = ax.contour(dF, Delta, Acc_m, levels=[CONTOUR_LEVEL],
                    colors=CONTOUR_COLOR, linewidths=1.1, linestyles="-")
    label_xy = None
    for segs in CS.allsegs:
        for v in segs:
            if len(v) > 3:
                i = len(v) // 2
                label_xy = (float(v[i, 0]), float(v[i, 1]))
                break
        if label_xy:
            break
    if label_xy is not None:
        ax.annotate(r"$\mathrm{Acc}=0.9$", xy=label_xy, xytext=(0, 8),
                    textcoords="offset points", color=CONTOUR_COLOR,
                    fontsize=8, ha="center", va="bottom")
    panel_label(ax, "(a) Accuracy")

    ax = axes[0, 1]
    heatmap(ax, Dm2, 0.0, dvmax, DIST_CMAP, r"$D_-^2$")
    panel_label(ax, r"(b) $D_-^2$")

    ax = axes[0, 2]
    heatmap(ax, Dp2, 0.0, dvmax, DIST_CMAP, r"$D_+^2$")
    panel_label(ax, r"(c) $D_+^2$")

    def cross_cut(ax, field):
        for i, val, col in zip(cs_idx, cs_vals, CS_COLORS):
            ax.plot(dF, field[i, :], color=col, lw=1.4,
                    label=r"$\Delta=" + ("%.1f" % val) + "$")
        add_bound_vline(ax)
        ax.set_xlim(dF[0], dF[-1])
        ax.set_xlabel(r"$d_{\rm F}$")
        ax.tick_params(length=2.5)

    ax = axes[1, 0]
    cross_cut(ax, Acc)
    ax.axhline(CONTOUR_LEVEL, color=REF_COLOR, lw=1.0, ls="-", alpha=0.9)
    ax.text(dF[0] + 0.06, CONTOUR_LEVEL + 0.006, "Acc = 0.9",
            color=REF_COLOR, fontsize=7.5, va="bottom", ha="left")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.45, 1.03)
    ax.legend(loc="best", frameon=False, handlelength=1.6, borderaxespad=0.2)
    panel_label(ax, "(d)")

    ax = axes[1, 1]
    cross_cut(ax, Dm2)
    ax.set_ylabel(r"$D_-^2$")
    ax.legend(loc="best", frameon=False, handlelength=1.6, borderaxespad=0.2)
    panel_label(ax, "(e)")

    ax = axes[1, 2]
    cross_cut(ax, Dp2)
    ax.set_ylabel(r"$D_+^2$")
    ax.legend(loc="best", frameon=False, handlelength=1.6, borderaxespad=0.2)
    panel_label(ax, "(f)")

    fig.savefig(out_base + ".pdf", dpi=300)
    fig.savefig(out_base + ".png", dpi=300)
    print("saved " + out_base + ".pdf and " + out_base + ".png")
    print("cross-section Delta: " + str(cs_vals))
    print("shared distance colorbar vmax: " + str(dvmax))


if __name__ == "__main__":
    main()
