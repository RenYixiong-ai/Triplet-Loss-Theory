"""Plot Task 4.3 (alpha/lambda dependence) and Task 4.5 (capacity diagnosis)
from the revised scans (revision P1-S11).

Only converged, nontrivial points are plotted; the capacity verdict uses the
E_h and lambda*chi criteria of scan_capacity.py, and undetermined points are
marked explicitly.

Figures:
  zero_T_alpha_dependence.pdf : Acc / chi / Eh over (alpha, lambda)
  zero_T_capacity.pdf         : verdict markers in the (alpha, Delta) plane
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


def plot_alpha_lambda(csv_path, out):
    rows = list(csv.DictReader(open(csv_path)))
    good = [r for r in rows if r.get("status") == "converged"
            and r.get("branch") == "nontrivial"]
    alphas = sorted({float(r["alpha"]) for r in good})
    lams = sorted({float(r["lambda"]) for r in good})
    keys = [("accuracy", "Acc"), ("chi", r"$\chi$"), ("Eh", r"$E_h$")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for i, (key, lab) in enumerate(keys):
        Z = np.full((len(alphas), len(lams)), np.nan)
        for r in good:
            v = r.get(key)
            if v in (None, ""):
                continue
            Z[alphas.index(float(r["alpha"])),
              lams.index(float(r["lambda"]))] = float(v)
        ax = axes[i]
        im = ax.pcolormesh(lams, alphas, Z, shading="auto", cmap="viridis")
        ax.set_xscale("log")
        ax.set_xlabel(r"$\lambda$")
        ax.set_ylabel(r"$\alpha$")
        ax.set_title(lab)
        fig.colorbar(im, ax=ax)
    fig.suptitle("zero-T tau-model alpha/lambda scan (converged points only; "
                 "blank = failed/undetermined)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out)
    print("wrote", out)


def plot_capacity(csv_path, out):
    rows = list(csv.DictReader(open(csv_path)))
    colors = {"SAT": "tab:green", "UNSAT": "tab:red",
              "undetermined": "tab:grey"}
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in rows:
        v = r.get("verdict", "undetermined")
        ax.scatter([float(r["Delta"])], [float(r["alpha"])],
                   c=colors.get(v, "black"), marker="o", s=60,
                   label=v if v not in [t.get_label() for t in ax.collections] else None)
    # legend fix
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=k)
               for k, c in colors.items()]
    ax.legend(handles=handles)
    ax.set_xlabel(r"$\Delta$")
    ax.set_ylabel(r"$\alpha$")
    ax.set_title("SAT/UNSAT verdict (converged probes only; "
                 "undetermined reported honestly)")
    fig.tight_layout()
    fig.savefig(out)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--al", default=str(DATA / "zero_T_alpha_lambda_scan.csv"))
    ap.add_argument("--cap", default=str(DATA / "zero_T_capacity.csv"))
    ap.add_argument("--out-al",
                    default=str(FIG / "zero_T_alpha_dependence.pdf"))
    ap.add_argument("--out-cap", default=str(FIG / "zero_T_capacity.pdf"))
    args = ap.parse_args()
    if Path(args.al).exists():
        plot_alpha_lambda(args.al, args.out_al)
    if Path(args.cap).exists():
        plot_capacity(args.cap, args.out_cap)


if __name__ == "__main__":
    main()
