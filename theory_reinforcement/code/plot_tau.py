"""plot_tau.py -- tau-sensitivity figures (task 3).

Inputs : data/tau_scan_dF_line.csv, data/tau_scan_Delta_line.csv,
         data/tau_beta_grid.csv, data/tau_fine_dF.csv, data/tau_extrapolation.csv
Outputs: figures/tau_sensitivity.pdf, figures/tau_extrapolation.pdf
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_style as ps  # noqa: E402

TAUS = [0.05, 0.1, 0.25, 0.5]


def load(name):
    return pd.read_csv(os.path.join(ps.DATA, name))


def sensitivity():
    df = load("tau_scan_dF_line.csv")
    dl = load("tau_scan_Delta_line.csv")
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.2))
    colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(TAUS)))
    for j, (col, lab) in enumerate([("accuracy", r"Acc"), ("Dminus", r"$D_-$"),
                                    ("lamAT", r"$\lambda_{\rm AT}$")]):
        for c, tau in zip(colors, TAUS):
            s = df[np.isclose(df["tau"], tau)].sort_values("dF")
            axes[0, j].plot(s["dF"], s[col], "-o", ms=3, color=c, label=rf"$\tau={tau:g}$")
            s2 = dl[np.isclose(dl["tau"], tau)].sort_values("delta")
            axes[1, j].plot(s2["delta"], s2[col], "-o", ms=3, color=c, label=rf"$\tau={tau:g}$")
        axes[0, j].set_xlabel(r"$d_{\rm F}$")
        axes[1, j].set_xlabel(r"$\Delta$")
        axes[0, j].set_ylabel(lab)
        axes[1, j].set_ylabel(lab)
        axes[0, j].legend()
        axes[0, j].grid(alpha=0.25)
        axes[1, j].grid(alpha=0.25)
    axes[0, 2].axhline(0.0, color="k", lw=0.8, ls=":")
    axes[1, 2].axhline(0.0, color="k", lw=0.8, ls=":")
    axes[0, 0].set_title(r"$\Delta=0.5$ fixed, $d_{\rm F}$ scan", fontsize=9)
    axes[1, 0].set_title(r"$d_{\rm F}=1.5$ fixed, $\Delta$ scan", fontsize=9)
    fig.suptitle("Smooth-hinge (tau) sensitivity of the RS observables; "
                 + ps.params_label(m=1, beta=20, lam=0.8, alpha=1)
                 + r"; curves: $\tau\in\{0.05,0.1,0.25,0.5\}$", fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    ps.save(fig, "tau_sensitivity.pdf")


def extrapolation():
    ext_path = os.path.join(ps.DATA, "tau_extrapolation.csv")
    if not os.path.exists(ext_path):
        print("tau_extrapolation.csv missing - skipping")
        return
    ex = pd.read_csv(ext_path)
    raw = load("tau_fine_dF.csv")
    raw = raw[raw["status"] == "converged"]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))
    obs = [("accuracy", r"Acc"), ("Dplus", r"$D_+$"), ("Dminus", r"$D_-$")]
    keys = sorted(ex["key"].unique())
    for ax, (col, lab) in zip(axes, obs):
        for k, dF in enumerate(keys):
            sel = ex[np.isclose(ex["key"], dF)]
            if len(sel) != 1:
                continue
            row = sel.iloc[0]
            r_ = raw[np.isclose(raw["dF"], dF)].sort_values("tau")
            if len(r_) < 3:
                continue
            colr = plt.cm.viridis(k / max(1, len(keys) - 1))
            ax.plot(r_["tau"], r_[col], "o", ms=4, color=colr)
            order = 2 if row["method"] == "quadratic" else 1
            sub = r_[r_["tau"] <= 0.25]
            coef = np.polyfit(sub["tau"], sub[col], order)
            taus = np.linspace(0.0, 0.55, 60)
            ax.plot(taus, np.polyval(coef, taus), "-", lw=0.9, color=colr,
                    label=r"$d_{\rm F}=%g$ (%s)" % (dF, row["method"]))
            ax.plot([0.0], [row["O_extrap"]], "*", ms=7, color="k")
        ax.set_xlabel(r"$\tau$")
        ax.set_ylabel(lab)
        ax.set_title(lab, fontsize=9)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6)
    fig.suptitle("Extrapolation of the RS observables to the unsmoothed (ReLU) limit "
                 + r"$\tau\to0$" + r"; markers: solved values at $\tau\leqq0.5$, lines: "
                 r"per-$d_{\rm F}$ fits on $\tau\leq0.25$, stars: extrapolated value; "
                 + ps.params_label(m=1, beta=20, lam=0.8, alpha=1, delta=0.5),
                 fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    ps.save(fig, "tau_extrapolation.pdf")


if __name__ == "__main__":
    sensitivity()
    extrapolation()
