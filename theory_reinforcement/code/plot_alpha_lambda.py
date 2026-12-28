"""plot_alpha_lambda.py -- alpha / lambda dependence figures (task 2).

Inputs : data/alpha_scan.csv, data/lambda_scan.csv
Outputs: figures/alpha_dependence.pdf, figures/lambda_dependence.pdf,
         figures/dF_alpha_phase.pdf, figures/dF_lambda_phase.pdf
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_style as ps  # noqa: E402


def dep_figure(df, xcol, xlabel, fname, delta_show=0.5, title_extra=""):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4))
    obs = [("accuracy", r"Acc"), ("Dminus", r"$D_-$"), ("Dplus", r"$D_+$"),
           ("lamAT", r"$\lambda_{\rm AT}$")]
    deltas = sorted(df["delta"].unique())
    for ax, (col, lab) in zip(axes.ravel(), obs):
        for i, D in enumerate(deltas):
            s = df[np.isclose(df["delta"], D)]
            g = s.groupby(xcol)[col].agg(["mean", "min", "max", "count"])
            g = g[g["count"] >= 3]
            ax.plot(g.index, g["mean"], "-o", ms=3,
                    color=plt.cm.viridis(0.15 + 0.6 * i / max(1, len(deltas) - 1)),
                    label=rf"$\Delta={D:g}$")
            ax.fill_between(g.index, g["min"], g["max"], alpha=0.15,
                            color=plt.cm.viridis(0.15 + 0.6 * i / max(1, len(deltas) - 1)))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(lab)
        ax.legend(fontsize=7)
        if col == "lamAT":
            ax.axhline(0.0, color="k", lw=0.8, ls=":")
        ax.grid(alpha=0.25)
    fig.suptitle(f"{title_extra} " + ps.params_label(m=1, beta=20, tau=0.25)
                 + "; solid = mean over $d_{\\rm F}\\in[0,4]$ (step 0.25/0.5), "
                 "band = min-max over $d_{\\rm F}$; dotted line: "
                 + r"$\lambda_{\rm AT}=0$", fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    ps.save(fig, fname)


def phase_figure(df, xcol, xlabel, fname, delta=0.5, title=""):
    sub = df[np.isclose(df["delta"], delta)]
    xs = np.sort(sub[xcol].unique())
    dfs = np.sort(sub["dF"].unique())
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 3.4))
    specs = [("accuracy", "Accuracy", None, None),
             ("Dminus", r"$D_-$", None, None),
             ("Dplus", r"$D_+$", None, None),
             ("lamAT", r"$\lambda_{\rm AT}$", -5, 5)]
    for ax, (col, lab, vmin, vmax) in zip(axes, specs):
        piv = sub.pivot_table(index=xcol, columns="dF", values=col).reindex(
            index=xs, columns=dfs)
        z = piv.values
        kw = dict(cmap="coolwarm", norm=TwoSlopeNorm(vmin=-5, vcenter=0, vmax=5)) \
            if col == "lamAT" else dict(cmap="viridis")
        im = ax.imshow(z, origin="lower", aspect="auto",
                       extent=[dfs.min(), dfs.max(), xs.min(), xs.max()], **kw)
        if col == "lamAT":
            if np.nanmin(z) <= 0 <= np.nanmax(z):
                ax.contour(dfs, xs, z, levels=[0.0], colors="k", linewidths=1.2)
        ax.set_xlabel(r"$d_{\rm F}$")
        ax.set_ylabel(xlabel)
        ax.set_title(lab, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.92)
    fig.suptitle(f"{title} at " + ps.params_label(m=1, beta=20, tau=0.25, delta=delta)
                 + "; black line: " + r"$\lambda_{\rm AT}=0$", fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    ps.save(fig, fname)


def main():
    a = os.path.join(ps.DATA, "alpha_scan.csv")
    if os.path.exists(a):
        d = pd.read_csv(a)
        d = d[d["status"] == "converged"]
        dep_figure(d, "alpha", r"$\alpha$", "alpha_dependence.pdf", 0.5,
                   r"$\alpha$ dependence of the RS observables (over-parameterised regime at small $\alpha$)")
        phase_figure(d, "alpha", r"$\alpha$", "dF_alpha_phase.pdf", 0.5,
                     r"$(d_{\rm F},\alpha)$ phase diagrams")
    l = os.path.join(ps.DATA, "lambda_scan.csv")
    if os.path.exists(l):
        d = pd.read_csv(l)
        d = d[d["status"] == "converged"]
        dep_figure(d, "lam", r"$\lambda$", "lambda_dependence.pdf", 0.5,
                   r"$\lambda$ dependence of the RS observables (regularisation vanishing limit at small $\lambda$)")
        phase_figure(d, "lam", r"$\lambda$", "dF_lambda_phase.pdf", 0.5,
                     r"$(d_{\rm F},\lambda)$ phase diagrams")
    return 0


if __name__ == "__main__":
    sys.exit(main())
