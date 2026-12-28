"""Temperature-difference figure (Task 2, revision P1-S9).

Joins the zero-T and beta=20 grids BY PARAMETER KEYS (alpha, dF, Delta) with
both sides required converged + nontrivial.  Labels explicitly state the
tau values on both sides so temperature and smoothing effects are not
conflated:

    |O_{beta=20, tau} - O_{beta=inf, tau'}|  (same tau => pure temperature;
    different tau => combined effect, stated in the title)

Output: figures/zero_T_vs_beta20_diff.pdf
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


def load(grid, key="accuracy"):
    rows = list(csv.DictReader(open(grid)))
    out = {}
    for r in rows:
        if r.get("status") != "converged" or r.get("branch") != "nontrivial":
            continue
        v = r.get(key)
        if v in (None, ""):
            continue
        k = (float(r["alpha"]), float(r["dF"]), float(r["Delta"]))
        if k in out:
            raise RuntimeError(f"duplicate grid key {k} (revision 14.8)")
        out[k] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid0", default=str(DATA / "zero_T_phase_grid.csv"))
    ap.add_argument("--gridB", default=str(DATA / "beta20_phase_grid.csv"))
    ap.add_argument("--tau0", type=float, default=0.02)
    ap.add_argument("--tauB", type=float, default=0.25)
    ap.add_argument("--out", default=str(FIG / "zero_T_vs_beta20_diff.pdf"))
    args = ap.parse_args()

    keys3 = [("accuracy", "Acc"), ("Dplus2", "$D_+^2$"), ("Dminus2", "$D_-^2$")]
    alphas = sorted({k[0] for k in load(args.grid0)} & {k[0] for k in load(args.gridB)})
    fig, axes = plt.subplots(len(keys3), len(alphas),
                             figsize=(3.4 * len(alphas), 8))
    for j, alpha in enumerate(alphas):
        for i, (key, lab) in enumerate(keys3):
            z0 = load(args.grid0, key)
            zB = load(args.gridB, key)
            common = sorted(set(z0) & set(zB))
            dFs = sorted({k[1] for k in common})
            dels = sorted({k[2] for k in common})
            Z = np.full((len(dFs), len(dels)), np.nan)
            for (a, dF, de) in common:
                if a != alpha:
                    continue
                Z[dFs.index(dF), dels.index(de)] = abs(z0[(a, dF, de)]
                                                      - zB[(a, dF, de)])
            ax = axes[i, j]
            im = ax.pcolormesh(dels, dFs, Z, shading="auto", cmap="magma")
            fig.colorbar(im, ax=ax)
            ax.set_xlabel(r"$\Delta$")
            ax.set_ylabel(r"$d_F$")
            ax.set_title(fr"$\alpha={alpha}$, $|${{$\Delta$}}{lab}|$")
    fig.suptitle(f"|zero-T(τ={args.tau0}) − β=20(τ={args.tauB})| "
                 "(converged points, key-joined; same τ ⇒ pure temperature, "
                 "different τ ⇒ combined temperature+smoothing)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
