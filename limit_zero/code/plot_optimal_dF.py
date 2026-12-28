"""Plot Task 4.4 (revision P1-S10): optimal margin analysis.

Uses ONLY converged, nontrivial, RS-stable (lambdaAT0 > 0) grid points.
The FGSM accuracy is a monotone function of r = M/sqrt(q) on the positive
branch (check_dF4_platform.py A3), and for dF > 4 all observables are
dF-independent (A2), so the argmax over dF is taken on dF <= 4 and the
dF > 4 region is reported as a plateau.

Classification of the optimum:
  interior : peak strictly inside [dF_min, 4] with a resolvable curvature
  boundary : best value at the dF = 4 edge of the physical window
  plateau  : top-1% spread of acc_fgsm(dF) below resolution -> no unique peak
Output: figures/optimal_dF_phase.pdf, data/zero_T_optimal_dF.csv
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
FIG = ROOT.parent / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def gamma1_r(r):
    r = np.clip(np.asarray(r, float), 0.0, 1.0 - 1e-14)
    s = np.sqrt(1.0 - r * r)
    return s * np.sqrt(2.0 / np.pi) * np.exp(-r * r / (2.0 * s * s)) \
        + r * erf(r / (np.sqrt(2.0) * s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default=str(DATA / "zero_T_phase_grid.csv"))
    ap.add_argument("--out", default=str(FIG / "optimal_dF_phase.pdf"))
    ap.add_argument("--csv", default=str(DATA / "zero_T_optimal_dF.csv"))
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--epsilon", type=float, default=0.5)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.grid)))
    pts = []
    for r in rows:
        if r.get("status") != "converged" or r.get("branch") != "nontrivial":
            continue
        lat = r.get("lambdaAT0")
        if lat in (None, "") or float(lat) <= 0.0:
            continue
        if float(r["dF"]) > 4.0 + 1e-9:
            continue
        pts.append(r)
    pts.sort(key=lambda r: (float(r["alpha"]), float(r["Delta"]), float(r["dF"])))

    out_rows = []
    alphas = sorted({float(r["alpha"]) for r in pts})
    deltas = sorted({float(r["Delta"]) for r in pts})
    result = {}
    for alpha in alphas:
        for Delta in deltas:
            sel = [r for r in pts if abs(float(r["alpha"]) - alpha) < 1e-9
                   and abs(float(r["Delta"]) - Delta) < 1e-9]
            if len(sel) < 5:
                continue
            sel.sort(key=lambda r: float(r["dF"]))
            dFv = np.array([float(r["dF"]) for r in sel])
            M = np.array([float(r["M"]) for r in sel])
            q = np.array([float(r["q"]) for r in sel])
            r = np.abs(M) / np.sqrt(q)
            accf = 0.5 * (1.0 + erf((args.m * r - args.epsilon * gamma1_r(r))
                                    / (np.sqrt(2.0) * Delta)))
            i = int(np.argmax(accf))
            top = accf >= accf.max() - 1e-4
            spread = dFv[top].max() - dFv[top].min()
            if spread > 1.0:
                kind = "plateau"
            elif i == 0:
                kind = "boundary_low"
            elif i == len(sel) - 1:
                # only a genuine dF = 4 endpoint is a dF4 boundary;
                # a truncated scan is data-insufficient (revision 14.8)
                kind = "boundary_dF4" if dFv[i] >= 4.0 - 1e-9 \
                    else "data_insufficient"
            else:
                kind = "interior"
            result[(alpha, Delta)] = (dFv[i], accf.max(), kind, spread)
            for k in range(len(sel)):
                out_rows.append(dict(alpha=alpha, Delta=Delta, dF=dFv[k],
                                     r=r[k], accFGSM=accf[k],
                                     isArgmax=int(k == i), kind=kind))

    with open(args.csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["alpha", "Delta", "dF", "r",
                                           "accFGSM", "isArgmax", "kind"])
        wr.writeheader()
        wr.writerows(out_rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    # panel 1: dF* phase diagram (plateau reported as dF = 4 with hatched marker)
    ax = axes[0]
    for (alpha, Delta), (dFs, acc, kind, spread) in result.items():
        color = {"interior": "tab:blue", "boundary_dF4": "tab:orange",
                 "boundary_low": "tab:red", "plateau": "tab:grey",
                 "data_insufficient": "tab:purple"}[kind]
        marker = {"interior": "o", "boundary_dF4": "s",
                  "boundary_low": "v", "plateau": "x",
                  "data_insufficient": "d"}[kind]
        ax.scatter([Delta], [dFs], c=color, marker=marker, s=60)
    ax.set_xlabel(r"$\Delta$")
    ax.set_ylabel(r"$d_F^*$ (argmax of Acc_FGSM on $d_F \leq 4$)")
    ax.set_title("optimal margin (dF>4 is a flat plateau by symmetry)")
    # panel 2: r vs dF curves for the largest alpha/Delta set + monotonicity
    ax2 = axes[1]
    shown = 0
    for (alpha, Delta) in sorted(result)[:6]:
        sel = [row for row in out_rows
               if abs(row["alpha"] - alpha) < 1e-9 and abs(row["Delta"] - Delta) < 1e-9]
        dFv = [row["dF"] for row in sel]
        accf = [row["accFGSM"] for row in sel]
        ax2.plot(dFv, accf, marker=".", label=fr"$\alpha$={alpha}, $\Delta$={Delta}")
        shown += 1
    ax2.set_xlabel(r"$d_F$")
    ax2.set_ylabel(r"${\rm Acc}_{\rm FGSM}$")
    ax2.set_title("FGSM accuracy vs margin (valid, RS-stable points only)")
    ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out)
    print("wrote", args.out, "and", args.csv)


if __name__ == "__main__":
    main()
