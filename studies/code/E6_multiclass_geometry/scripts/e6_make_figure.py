#!/usr/bin/env python3
"""E6 figures for the K-subset scaling experiment.

Reads   data/processed/E6_multiclass_geometry/<tag>/summary.csv
Writes  figure/E6_multiclass_geometry/fig10_subset_k_scaling_E6/fig10_subset_k_scaling_E6.pdf|.png
        figure/E6_multiclass_geometry/fig11_threshold_shift_E6/fig11_threshold_shift_E6.pdf|.png
        figure/E6_multiclass_geometry/diagnostics/fig_class_geometry_diagnostics_E6/...

Main figure (fig10): rows K = 2, 3, 5, 10; columns:
  (a) clean accuracy, (b) FGSM accuracy (eps=0.2), (c) D_-^2 / b_K, (d) merge-event frequency.
Easy subsets dashed/lighter, hard subsets solid; K=10 row from the reused original runs.
Vertical solid line: multiclass capacity scale b_K; dash-dot grey line: per-pair bound 4.

Threshold-shift figure (fig11): observed breakdown margin dF* and FGSM argmax versus K,
against the pre-registered prediction b_K = 2K/(K-1).

Diagnostics figure: mu^2, min inter-class centre distance, hinge-active fraction.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
PR_ROOT = os.path.abspath(os.path.join(PKG, "..", ".."))

sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "common")))
import response_style  # noqa: E402

with open(os.path.join(PKG, "config", "config.json")) as _fh:
    CFG = json.load(_fh)

DATA_ROOT = os.environ.get("E6_DATA_ROOT") or os.path.join(PR_ROOT, "data", "processed", "E6_multiclass_geometry")
FIG_ROOT = os.path.join(PR_ROOT, "figure", "E6_multiclass_geometry")

COL_CLEAN = "#1f4e9c"
COL_FGSM = "#d1670a"
COL_DM2 = "#2e7d32"
COL_MERGE = "#8e24aa"
COL_E = "#7fa7d9"
COL_H = "#1f4e9c"
COL_BK = "#000000"
COL_PAIR = "#777777"


def bK(K):
    return 2.0 * K / (K - 1)


def load_summary(run_dir):
    df = pd.read_csv(os.path.join(run_dir, "summary.csv"))
    df["K"] = df["K"].astype(int)
    return df


def subset_curves(df, K):
    out = {}
    for sid, g in df[df["K"] == K].groupby("subset_id"):
        out[sid] = g.sort_values("dF")
    return out


def _style(ax):
    ax.tick_params(direction="in", top=True, right=True, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)


def _bk_lines(ax, K, ymax_frac=0.97):
    b = bK(K)
    ax.axvline(b, color=COL_BK, lw=1.1, ls="-", zorder=1)
    if abs(b - 4.0) > 1e-9:
        ax.axvline(4.0, color=COL_PAIR, lw=1.0, ls="-.", zorder=1)


def _plot_main(df, out_dir):
    Ks = [2, 3, 5, 10]
    fig, axes = plt.subplots(len(Ks), 4, figsize=(response_style.FIG_WIDTH, 8.0),
                             sharex="row",
                             gridspec_kw={"hspace": 0.34, "wspace": 0.28})
    for i, K in enumerate(Ks):
        curves = subset_curves(df, K)
        for sid, g in curves.items():
            is_easy = sid.endswith("_E")
            col = COL_E if is_easy else COL_H
            ls = "--" if is_easy else "-"
            mk = "s" if is_easy else "o"
            x = g["dF"].values
            # (a) clean accuracy
            axes[i, 0].errorbar(x, g["Acc_clean_mean"], yerr=g["Acc_clean_sd"],
                                color=col, ls=ls, marker=mk, ms=4.5, lw=1.2,
                                capsize=2.0)
            # (b) FGSM accuracy
            axes[i, 1].errorbar(x, g["Acc_fgsm_mean"], yerr=g["Acc_fgsm_sd"],
                                color=COL_FGSM, ls=ls, marker=mk, ms=4.5, lw=1.2,
                                capsize=2.0)
            # (c) Dm2/bK
            axes[i, 2].errorbar(x, g["Dm2_over_bK_mean"], yerr=g["Dm2_over_bK_sd"],
                                color=COL_DM2, ls=ls, marker=mk, ms=4.5, lw=1.2,
                                capsize=2.0)
            # (d) merge fraction
            axes[i, 3].plot(x, g["merge_frac"], color=COL_MERGE, ls=ls, marker=mk,
                            ms=4.5, lw=1.2)
        for j in range(4):
            ax = axes[i, j]
            _bk_lines(ax, K)
            if i == 0:
                titles = [r"(a) clean accuracy", r"(b) FGSM accuracy",
                          r"(c) $D_-^2/b_K$", r"(d) merge fraction"]
                ax.set_title(titles[j])
            if i == len(Ks) - 1:
                ax.set_xlabel(r"$d_{\mathrm{F}}$")
        axes[i, 0].set_ylabel(f"$K={K}$")
        axes[i, 0].set_ylim(-0.02, 1.02)
        axes[i, 1].set_ylim(-0.02, 1.02)
        axes[i, 2].set_ylim(0.9, 1.03)
        axes[i, 3].set_ylim(-0.02, 1.02)

    # global legend for the two vertical scales and the two subset types
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=COL_BK, lw=1.2, label=r"$b_K=2K/(K-1)$"),
               Line2D([0], [0], color=COL_PAIR, lw=1.0, ls="-.", label=r"per-pair bound $4$"),
               Line2D([0], [0], color="#555555", lw=1.2, ls="--", marker="s", ms=4.5,
                      label="easy subset"),
               Line2D([0], [0], color="#555555", lw=1.2, ls="-", marker="o", ms=4.5,
                      label="hard subset")]
    fig.legend(handles=handles, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 0.985))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.90, bottom=0.075)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig10_subset_k_scaling_E6.{ext}"),
                    dpi=160)
    plt.close(fig)


def plot_main(df, out_dir):
    """Draw the main subset figure with the shared response style."""
    with plt.rc_context(response_style.STYLE):
        _plot_main(df, out_dir)


def plot_threshold(df, out_dir):
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    Ks = np.array([2, 3, 5, 10])
    pred = np.array([bK(K) for K in Ks])
    ax.plot(Ks, pred, "k-", lw=1.4, zorder=2, label=r"prediction $b_K=2K/(K-1)$")
    seen = set()
    for sid, g in df.groupby("subset_id"):
        if sid == "K10":
            continue
        K = int(g["K"].iloc[0])
        easy = sid.endswith("_E")
        dx = -0.07 if easy else 0.07
        star = float(g["dF_star"].iloc[0])
        if np.isfinite(star):
            ax.errorbar(K + dx, star, yerr=float(g["dF_star_sd"].iloc[0]),
                        fmt="s" if easy else "o", ms=5.5, color=COL_CLEAN,
                        mfc="white" if easy else COL_CLEAN, capsize=2.5,
                        label=("easy subset" if easy else "hard subset") if (easy, K) not in seen and False else None)
            lab = ("observed $d_F^*$ (easy)" if easy else "observed $d_F^*$ (hard)")
            if lab not in seen:
                ax.errorbar(K + dx, star, yerr=float(g["dF_star_sd"].iloc[0]),
                            fmt="s" if easy else "o", ms=5.5, color=COL_CLEAN,
                            mfc="white" if easy else COL_CLEAN, capsize=2.5, label=lab)
                seen.add(lab)
        ax.scatter(K + 0.16, float(g["fgsm_argmax"].iloc[0]), marker="^", s=26,
                   facecolors="none", edgecolors=COL_FGSM, zorder=3,
                   label=None)
    g10 = df[df["subset_id"] == "K10"]
    if len(g10):
        ax.scatter([10], [g10["dF_star"].iloc[0]], marker="D", s=38, color="k", zorder=4,
                   label=r"observed $d_F^*$ ($K=10$, reused)")
    # FGSM legend entry (drawn once)
    ax.scatter([], [], marker="^", s=26, facecolors="none", edgecolors=COL_FGSM,
               label="observed FGSM argmax")
    ax.text(2.05, 4.5, "no collapse for\n$K=2,3$ subsets", fontsize=7, color="0.35",
            ha="left", va="top")
    ax.set_xscale("log")
    ax.set_xticks(Ks)
    ax.set_xticklabels([str(k) for k in Ks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(1.6, 11.5)
    ax.set_ylim(1.75, 4.75)
    ax.set_xlabel("$K$", fontsize=10)
    ax.set_ylabel(r"margin scale $d_{\mathrm{F}}$", fontsize=10)
    ax.set_title("threshold shift with the number of classes", fontsize=10)
    ax.legend(fontsize=6.8, loc="lower left", framealpha=0.9)
    _style(ax)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig11_threshold_shift_E6.{ext}"),
                    dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_diagnostics(df, out_dir):
    Ks = [2, 3, 5, 10]
    fig, axes = plt.subplots(len(Ks), 3, figsize=(10.2, 9.6),
                             sharex="row", gridspec_kw={"hspace": 0.42, "wspace": 0.35})
    for i, K in enumerate(Ks):
        for sid, g in subset_curves(df, K).items():
            is_easy = sid.endswith("_E")
            col = COL_E if is_easy else COL_H
            ls = "--" if is_easy else "-"
            axes[i, 0].plot(g["dF"], g["mu2_clean_mean"], color=col, ls=ls, marker="o", ms=2.6, lw=1.1)
            axes[i, 1].plot(g["dF"], g["mmin_clean_mean"], color=col, ls=ls, marker="o", ms=2.6, lw=1.1)
            axes[i, 2].plot(g["dF"], g["hinge_active_clean_mean"], color=col, ls=ls, marker="o", ms=2.6, lw=1.1)
            if K == 10:
                continue
        b = bK(K)
        for j in range(3):
            ax = axes[i, j]
            _style(ax)
            ax.axvline(b, color=COL_BK, lw=1.0)
            ax.set_xlim(-0.1, 4.6)
            if i == 0:
                axes[i, j].set_title([r"$\|\mu\|^2$", r"min inter-class centre dist$^2$",
                                      "hinge-active fraction"][j], fontsize=9)
        axes[i, 0].set_ylabel(f"$K={K}$", fontsize=9)
        axes[i, 0].set_ylim(0.0, 0.02)
        axes[i, 1].set_ylim(0.0, 4.1)
        axes[i, 2].set_ylim(-0.02, 1.02)
        if i == len(Ks) - 1:
            for j in range(3):
                axes[i, j].set_xlabel(r"$d_{\mathrm{F}}$", fontsize=9)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=COL_H, lw=1.1, ls="-", marker="o", ms=2.6, label="hard subset"),
               Line2D([0], [0], color=COL_E, lw=1.1, ls="--", marker="o", ms=2.6, label="easy subset"),
               Line2D([0], [0], color=COL_BK, lw=1.0, label="$b_K$")]
    axes[0, 0].legend(handles=handles, fontsize=6.5, loc="upper left", frameon=False)
    fig.suptitle("class-geometry diagnostics (MNIST subsets; vertical line: $b_K$)", fontsize=10.5)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig_class_geometry_diagnostics_E6.{ext}"),
                    dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    run_dir = os.environ.get("E6_RUN_DIR") or os.path.join(DATA_ROOT, "2026-11-18_main")
    df = load_summary(run_dir)
    plot_main(df, os.path.join(FIG_ROOT, "fig10_subset_k_scaling_E6"))
    plot_threshold(df, os.path.join(FIG_ROOT, "fig11_threshold_shift_E6"))
    plot_diagnostics(df, os.path.join(FIG_ROOT, "diagnostics", "fig_class_geometry_diagnostics_E6"))
    print("[figures] written to", FIG_ROOT)


if __name__ == "__main__":
    main()
