"""Plot zero-T theory vs the Gaussian gradient-training experiment
(Task 2, revision P1-S9).

Distance definitions are CONSISTENT on both sides: Dplus2 / Dminus2
(squared mean distances).  Only converged, nontrivial theory points are
plotted.  Experiment error bars come from the summary statistics.

Reads the existing experiment data
    data/theory_results/nn_triplet_gaussian_summary.csv
and the zero-T theory line data/zero_T_experiment_line.csv.

Output: figures/zero_T_vs_experiment_Dpm.pdf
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
EXP = Path(__file__).resolve().parents[2] / "data/theory_results" / (
           "nn_triplet_gaussian_summary.csv")


def load_exp(alpha, key):
    rows = list(csv.DictReader(open(EXP)))
    sel = [(float(r["dF"]), float(r[key + "_mean"]),
            float(r[key + "_std"])) for r in rows
           if abs(float(r["alpha"]) - alpha) < 1e-9]
    sel.sort()
    return (np.array([s[0] for s in sel]), np.array([s[1] for s in sel]),
            np.array([s[2] for s in sel]))


def load_theory(grid, alpha):
    rows = list(csv.DictReader(open(grid)))
    sel = [(float(r["dF"]), float(r["accuracy"]), float(r["Dplus2"]),
            float(r["Dminus2"])) for r in rows
           if abs(float(r["alpha"]) - alpha) < 1e-9
           and r.get("status") == "converged"
           and r.get("branch") == "nontrivial"
           and r.get("Dplus2") not in (None, "")
           and r.get("Dminus2") not in (None, "")]
    sel.sort()
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.2, 0.6, 0.9])
    ap.add_argument("--grid", default=str(DATA / "zero_T_experiment_line.csv"))
    ap.add_argument("--out", default=str(FIG / "zero_T_vs_experiment_Dpm.pdf"))
    args = ap.parse_args()

    nrows = 3
    fig, axes = plt.subplots(nrows, len(args.alpha), figsize=(10, 8.5))
    for i, key in enumerate(["accuracy", "Dminus2", "Dplus2"]):
        for j, alpha in enumerate(args.alpha):
            ax = axes[i, j]
            dF, mean, std = load_exp(alpha, key)
            ax.errorbar(dF, mean, yerr=std, fmt="o", ms=4, capsize=2,
                        color="C0", label="GD experiment (β→∞)")
            th = load_theory(args.grid, alpha)
            if th:
                if key == "accuracy":
                    ax.plot([t[0] for t in th], [t[1] for t in th], "-",
                            color="C1", label="zero-T RS theory")
                elif key == "Dminus2":
                    ax.plot([t[0] for t in th], [t[3] for t in th], "-",
                            color="C1", label="zero-T RS theory")
                elif key == "Dplus2":
                    ax.plot([t[0] for t in th], [t[2] for t in th], "-",
                            color="C1", label="zero-T RS theory")
            ax.set_title(f"{key}, α={alpha}")
            if i == nrows - 1:
                ax.set_xlabel("margin $d_{\\rm F}$")
            if j == 0:
                ax.set_ylabel({"accuracy": "accuracy",
                               "Dminus2": "$D_-^2$",
                               "Dplus2": "$D_+^2$"}[key])
            ax.legend(fontsize=7)
    fig.suptitle("Zero-T RS theory vs gradient training on the Gaussian "
                 "mixture (Δ=0.55, m=1, λ=0.8; D² definitions aligned)")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(args.out)
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
