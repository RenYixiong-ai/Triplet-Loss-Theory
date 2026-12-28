"""Plot the zero-T tau-model phase grid (Task 2, revision P1-S9).

Reads data/zero_T_phase_grid.csv (new protocol: status/branch/residual
columns).  Only status=="converged" AND branch=="nontrivial" points are
plotted; everything else is left blank (masked).  The AT replicon
(lambdaAT0 <= 0) region is overlaid as a hatched mask; conclusions are
only stated inside the confirmed-stable region.

Output: figures/zero_T_Acc_Dpm_phase.pdf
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


def load(grid):
    rows = list(csv.DictReader(open(grid)))
    out = {}
    for r in rows:
        if r.get("status") != "converged" or r.get("branch") != "nontrivial":
            continue
        key = (float(r["alpha"]), float(r["dF"]), float(r["Delta"]))
        if key in out:
            raise RuntimeError(f"duplicate grid key {key} (revision 14.8)")
        out[key] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default=str(DATA / "zero_T_phase_grid.csv"))
    ap.add_argument("--out", default=str(FIG / "zero_T_Acc_Dpm_phase.pdf"))
    args = ap.parse_args()

    data = load(args.grid)
    alphas = sorted({k[0] for k in data})
    dFs = sorted({k[1] for k in data})
    deltas = sorted({k[2] for k in data})

    keys3 = [("accuracy", "Acc"), ("Dplus", "$D_+$"), ("Dminus", "$D_-$")]
    fig, axes = plt.subplots(len(keys3), len(alphas), figsize=(3.4 * len(alphas), 8))
    for j, alpha in enumerate(alphas):
        Z = {i: np.full((len(dFs), len(deltas)), np.nan) for i in range(3)}
        atZ = np.zeros((len(dFs), len(deltas)), dtype=bool)
        for (a, dF, de), r in data.items():
            if a != alpha:
                continue
            ii = dFs.index(dF)
            jj = deltas.index(de)
            for i, (key, lab) in enumerate(keys3):
                v = r.get(key)
                Z[i][ii, jj] = float(v) if v not in (None, "") else np.nan
            lat = r.get("lambdaAT0")
            if lat not in (None, "") and "nan" not in str(lat).lower():
                atZ[ii, jj] = float(lat) <= 0.0
            else:
                # AT unknown: never counted as stable (revision 14.5/14.8)
                atZ[ii, jj] = True
        for i, (key, lab) in enumerate(keys3):
            ax = axes[i, j]
            im = ax.pcolormesh(deltas, dFs, Z[i], shading="auto",
                               cmap="viridis")
            ax.contourf(deltas, dFs, atZ.astype(float), levels=[0.5, 1.5],
                        colors="none", hatches=["//"])
            ax.set_xlabel(r"$\Delta$")
            ax.set_ylabel(r"$d_F$")
            ax.set_title(fr"$\alpha={alpha}$, {lab}")
            fig.colorbar(im, ax=ax)
    fig.suptitle("zero-T RS phase grid (tau-model; blank = "
                 "unconverged/invalid; hatched = RS unstable)")
    fig.tight_layout()
    fig.savefig(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
