"""AT boundary figure (revision P1-S8): lambdaAT0 colormap on the tau-model
grid + the RS-stable region mask.  Only converged/nontrivial points shown;
unstable/failed regions are marked, not interpreted.

Output: figures/zero_T_at_boundary.pdf
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
FIG = ROOT.parent / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default=str(DATA / "zero_T_phase_grid.csv"))
    ap.add_argument("--out", default=str(FIG / "zero_T_at_boundary.pdf"))
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.grid)))
    conv = [r for r in rows if r.get("status") == "converged"
            and r.get("branch") == "nontrivial"
            and r.get("lambdaAT0") not in (None, "")]
    alphas = sorted({float(r["alpha"]) for r in conv})
    dFs = sorted({float(r["dF"]) for r in conv})
    dels = sorted({float(r["Delta"]) for r in conv})

    fig, axes = plt.subplots(1, len(alphas), figsize=(4.2 * len(alphas), 4))
    if len(alphas) == 1:
        axes = [axes]
    for j, alpha in enumerate(alphas):
        Z = np.full((len(dFs), len(dels)), np.nan)
        mask = np.zeros((len(dFs), len(dels)), dtype=bool)
        for r in conv:
            if float(r["alpha"]) != alpha:
                continue
            i = dFs.index(float(r["dF"]))
            k = dels.index(float(r["Delta"]))
            lat = r["lambdaAT0"]
            if lat in (None, "") or "nan" in str(lat).lower():
                Z[i, k] = np.nan          # unknown: blank
                mask[i, k] = False
            else:
                Z[i, k] = float(lat)
                mask[i, k] = float(lat) <= 0
        ax = axes[j]
        im = ax.pcolormesh(dels, dFs, Z, shading="auto", cmap="coolwarm",
                           norm=matplotlib.colors.SymLogNorm(linthresh=1.0,
                                                             vmin=-1e3, vmax=1.0))
        ax.contourf(dels, dFs, mask.astype(float), levels=[0.5, 1.5],
                    colors="none", hatches=["//"])
        ax.set_xlabel(r"$\Delta$")
        ax.set_ylabel(r"$d_F$")
        ax.set_title(fr"$\alpha={alpha}$ (hatch: $\lambda_{{\rm AT}}^0\leq 0$)")
        fig.colorbar(im, ax=ax, label=r"$\lambda_{\rm AT}^0$")
    fig.suptitle("zero-T AT replicon (tau-model, same-tau saddle; "
                 "blank = unconverged/unknown)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
