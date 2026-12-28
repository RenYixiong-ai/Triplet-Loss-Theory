#!/usr/bin/env python3
"""Redraw the image Gaussian-noise response figure using only d_F <= 3.0.

The original figure (Fig. 10 of the revised manuscript) shows seven training
margins.  This script reuses the original summary and plotting routine but
restricts the curves to d_F=0, 0.5, 1.5, 2, 3.  It writes directly into
figure/E6_multiclass_geometry/fig_image_gaussian_margins_E6/.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PHYSA_ROOT = HERE.parents[3]
REPO_ROOT = HERE.parents[4]
OLD_SCRIPTS = (REPO_ROOT / "fig" / "continuous_attack_robustness_geometry"
               / "scripts")
OUT_DIR = (PHYSA_ROOT / "figure" / "E6_multiclass_geometry"
           / "fig_image_gaussian_margins_E6")

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_e6_image_gauss")
sys.path.insert(0, str(OLD_SCRIPTS))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import make_figure as mf


def save_manuscript(fig, name):
    """Same layout as the manuscript version, but limited to the selected
    margins and written to this work package's figure directory."""
    axes = fig.axes
    margins = mf.CFG["figures"]["represent_margins"]
    for ax in axes:
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
        ax.yaxis.set_visible(True)
        ax.tick_params(axis="y", labelleft=True)
    if fig._suptitle is not None:
        fig._suptitle.remove()
        fig._suptitle = None
    handles = [Line2D([], [], color=mf.MARGIN_COLORS[m], lw=1.6,
                      label=rf"$d_{{\rm F}}={m:g}$") for m in margins]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1),
               ncol=5, fontsize=13.7, frameon=False)
    axes[0].set_title(axes[0].get_title(), fontsize=15.7)
    axes[3].set_title(axes[3].get_title(), fontsize=15.7)
    for ax in (axes[0], axes[3]):
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1)
        ax.set_yticks([0, .2, .4, .6, .8, 1])
        ax.axhline(.1, color="gray", ls=":", lw=.8)
    fig.tight_layout(rect=[0, 0, 1, .94])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(OUT_DIR / f"{name}.pdf")


def main() -> None:
    mf._load()
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 14.7, "axes.labelsize": 15.7, "axes.titlesize": 15.7,
        "xtick.labelsize": 13.7, "ytick.labelsize": 13.7,
        "legend.fontsize": 13.7,
    })
    mf.CFG["figures"]["represent_margins"] = [0.0, 0.5, 1.5, 2.0, 3.0]
    mf._save = save_manuscript
    mf.figure_image_response("gaussian")


if __name__ == "__main__":
    main()
