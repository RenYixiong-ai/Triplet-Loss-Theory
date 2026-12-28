#!/usr/bin/env python3
"""Format four saved continuous-response figures for the Physica A manuscript.

Reads the existing summary/theory arrays through make_figure; no experiments
are run and the original output figures are preserved. Output: output/manuscript/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

import make_figure as mf


def save_manuscript(fig, name):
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
               ncol=7, fontsize=8, frameon=False)
    if name == "gaussian_strength_response":
        styles = [Line2D([], [], color="black", lw=1.6, ls=ls, label=label)
                  for ls, label in [("-", "Empirical"), (":", "Conditional analytic"),
                                    ("--", r"Independent RS ($\beta=20$)")]]
        fig.legend(handles=styles, loc="upper center", bbox_to_anchor=(0.5, .955),
                   ncol=3, fontsize=8, frameon=False)
        axes[0].set_title("Gaussian noise", fontsize=10)
        axes[3].set_title("FGSM", fontsize=10)
        top = .90
    elif name == "gaussian_direction_reversal":
        styles = [Line2D([], [], color="black", ls=ls, label=label)
                  for ls, label in [("-", "Empirical"), ("--", "Conditional analytic")]]
        fig.legend(handles=styles, loc="upper center", bbox_to_anchor=(0.5, .955),
                   ncol=2, fontsize=8, frameon=False)
        for ax in axes:
            ax.set_xlabel(r"$t=\epsilon/\epsilon_c$")
        for ax in (axes[1], axes[4]):
            ax.set_ylabel(r"$\langle y\tanh h_{\rm adv}\rangle$")
        top = .90
    else:
        for ax in (axes[0], axes[3]):
            ax.set_ylabel("Accuracy")
            ax.set_ylim(0, 1)
            ax.set_yticks([0, .2, .4, .6, .8, 1])
            ax.axhline(.1, color="gray", ls=":", lw=.8)
        top = .94
    fig.tight_layout(rect=[0, 0, 1, top])
    destination = Path(mf.OUT) / "manuscript"
    destination.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(destination / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(name, flush=True)


def main():
    mf._load()
    mf._save = save_manuscript
    p = mf.CFG["figures"]["main_gaussian_params"]
    mf.figure_gaussian_response(p["alpha"], p["Delta"], p["N"],
                               "gaussian_strength_response")
    mf.figure_gaussian_direction_reversal()
    mf.figure_image_response("fgsm")
    mf.figure_image_response("gaussian")


if __name__ == "__main__":
    main()
