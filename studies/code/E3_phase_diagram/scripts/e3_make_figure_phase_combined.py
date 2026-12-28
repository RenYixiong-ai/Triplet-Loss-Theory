"""e3_make_figure_phase_combined.py -- compact six-panel R1-M2(b) phase diagrams.

Pool both 2026-12-21 scans at each (alpha, Delta, dF) and plot the clean
accuracy of the resolved branch with the lowest zero-temperature energy.
Top row:
(alpha, Delta) at d_F = 0.5, 2, 4.  Bottom row: (alpha, d_F) at
Delta = 0.6, 0.9, 1.0.

Usage:
  python scripts/e3_make_figure_phase_combined.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import e3_io as IO


AD = "2026-12-21_phase_ad.csv"
ADF = "2026-12-21_phase_adf.csv"


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(IO.data_path(name), comment="#", float_precision="round_trip")


def _lowest_energy_branches(ad: pd.DataFrame, adf: pd.DataFrame) -> pd.DataFrame:
    """Choose one complete solution per point before taking either slice."""
    candidates = pd.concat([ad, adf], ignore_index=True)
    if len(candidates[["lambda_", "tau"]].drop_duplicates()) != 1:
        raise ValueError("Figure 5 requires a common lambda and tau for both scans")
    valid = candidates["converged"].eq(1) & np.isfinite(candidates["e0"])
    # Keep accepted soft solutions. Residual only breaks exact energy ties.
    return (candidates.loc[valid]
            .sort_values(["e0", "residual"])
            .drop_duplicates(["alpha", "Delta", "dF"]))


def _matrix(df, *, xcol, fixedcol, fixed, alphas, xs):
    grid = df.loc[df[fixedcol] == fixed].pivot(index="alpha", columns=xcol, values="Acc")
    return grid.reindex(index=alphas, columns=xs).to_numpy()


def main():
    ad = _read(AD)
    adf = _read(ADF)
    selected = _lowest_energy_branches(ad, adf)

    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 8.5, "axes.labelsize": 9.1,
        "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
        "pdf.fonttype": 42, "savefig.pad_inches": 0.03,
    })

    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.15),
                             constrained_layout=True, squeeze=False)
    cmap = matplotlib.colormaps["viridis"]

    alphas = np.array(sorted(ad["alpha"].unique()))
    dF_levels = [0.5, 2.0, 4.0]
    delta_levels = [0.6, 0.9, 1.0]
    delta_vals = np.array(sorted(ad["Delta"].unique()))
    dF_vals = np.array(sorted(adf["dF"].unique()))

    im = None
    for j, f in enumerate(dF_levels):
        ax = axes[0, j]
        z = _matrix(selected, xcol="Delta", fixedcol="dF", fixed=f,
                    alphas=alphas, xs=delta_vals)
        im = ax.imshow(z, origin="lower", aspect="auto", cmap=cmap,
                       vmin=0.5, vmax=1.0, interpolation="nearest")
        ax.set_xticks(range(0, len(delta_vals), 2),
                      [f"{v:g}" for v in delta_vals[::2]])
        ax.set_yticks(range(len(alphas)), [f"{v:g}" for v in alphas])
        ax.set_title(rf"({chr(97 + j)})  $d_{{\rm F}}={f:g}$", fontsize=9.1,
                     fontweight="bold")
        ax.set_xlabel(r"$\Delta$")
        if j == 0:
            ax.set_ylabel(r"$\alpha$")
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(length=1.5)

    for j, d in enumerate(delta_levels):
        ax = axes[1, j]
        z = _matrix(selected, xcol="dF", fixedcol="Delta", fixed=d,
                    alphas=alphas, xs=dF_vals)
        im = ax.imshow(z, origin="lower", aspect="auto", cmap=cmap,
                       vmin=0.5, vmax=1.0, interpolation="nearest")
        ax.set_xticks(range(len(dF_vals)), [f"{v:g}" for v in dF_vals])
        ax.set_yticks(range(len(alphas)), [f"{v:g}" for v in alphas])
        ax.set_title(rf"({chr(100 + j)})  $\Delta={d:g}$", fontsize=9.1,
                     fontweight="bold")
        ax.set_xlabel(r"$d_{\rm F}$")
        if j == 0:
            ax.set_ylabel(r"$\alpha$")
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(length=1.5)

    fig.colorbar(im, ax=axes, shrink=0.90, aspect=32, pad=0.02,
                 label=r"Dominant-branch clean accuracy")

    out = IO.figure_dir("fig_phase_combined_E3")
    pdf = os.path.join(out, "fig_phase_combined_E3.pdf")
    png = os.path.join(out, "fig_phase_combined_E3.png")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("[fig] wrote", IO.rel(pdf))


if __name__ == "__main__":
    sys.exit(main())
