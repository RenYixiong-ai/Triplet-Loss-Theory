"""plot_style.py -- shared matplotlib configuration and caption helpers.

All figure scripts read only data/*.csv and write figures/*.pdf (AGENTS.md §3).
Figure captions carry the full parameter set (m, beta, lambda, tau, alpha,
Delta, d_F) -- the parameters used by the scan.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "figures")

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 120,
    "savefig.bbox": "tight",
})


def params_label(m=None, beta=None, lam=None, tau=None, alpha=None, delta=None, dF=None):
    parts = []
    if m is not None:
        parts.append(rf"$m={m:g}$")
    if beta is not None:
        parts.append(rf"$\beta={beta:g}$")
    if lam is not None:
        parts.append(rf"$\lambda={lam:g}$")
    if tau is not None:
        parts.append(rf"$\tau={tau:g}$")
    if alpha is not None:
        parts.append(rf"$\alpha={alpha:g}$")
    if delta is not None:
        parts.append(rf"$\Delta={delta:g}$")
    if dF is not None:
        parts.append(rf"$d_{{\rm F}}={dF:g}$")
    return ", ".join(parts)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, name)
    fig.savefig(path)
    print("wrote", path)
    plt.close(fig)
    return path
