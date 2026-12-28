#!/usr/bin/env python3
"""E4 figures: supervised baselines vs the triplet model (R2-Q1, R1-m16).

Full figure (default): 4 rows (alpha x Delta) x 3 columns (Acc, D_-^2, D_+^2);
all four supervised baselines (aggregated / raw3p x logistic / hinge).

Simplified figure (--simple): only Delta = 0.6 (2 rows, alpha = 0.3, 1.2) and
only the original construction (aggregated points with logistic and
smoothed hinge) as horizontal baselines.

Triplet side: beta=20 RS theory line + N=500 training means (error bars) --
read-only reuse of fig/gaussian_theory_experiment_comparison.  Supervised
side: horizontal reference lines (independent of d_F) at N=500 (mean +- sd
over 10 repeats), plus the [S4] RS prediction (diamond at the right edge)
and, for Acc only, the oracle Phi(m/Delta).

Also writes (full mode only):
  - comparison_table.csv
  - geometry_comparison_table.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PKG))  # studies
sys.path.insert(0, os.path.abspath(os.path.join(ROOT, "code", "common")))
import response_style  # noqa: E402
REPO = os.path.dirname(ROOT)  # repo root
TAG = "2026-11-18_main"
DATA = os.path.join(ROOT, "data", "processed", "E4_supervised_baseline", TAG)
FIG = os.path.join(ROOT, "figure", "E4_supervised_baseline")
TRIPLET_SUMMARY = os.path.join(REPO, "fig", "gaussian_theory_experiment_comparison",
                               "data", "summary", "summary.csv")
TRIPLET_THEORY = os.path.join(REPO, "fig", "gaussian_theory_experiment_comparison",
                              "data", "theory", "theory_lines.csv")


def load_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def cell_rows(sup, alpha, Delta, enc, loss, quantity):
    return [r for r in sup
            if float(r["alpha"]) == alpha and float(r["Delta"]) == Delta
            and r["encoding"] == enc and r["loss"] == loss
            and float(r["kappa"]) == 1.0 and r["quantity"] == quantity]


def rs_row(rs, alpha, Delta, enc, loss):
    return [r for r in rs if float(r["alpha"]) == alpha
            and float(r["Delta"]) == Delta and r["encoding"] == enc
            and r["loss"] == loss][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simple", action="store_true",
                    help="Delta=0.6 only; aggregated logistic/hinge baselines only")
    args = ap.parse_args()

    os.makedirs(FIG, exist_ok=True)
    sup = load_csv(os.path.join(DATA, "summary.csv"))
    rs = load_csv(os.path.join(DATA, "supervised_rs.csv"))
    ref = load_csv(os.path.join(DATA, "analytic_references.csv"))
    tr_sum = load_csv(TRIPLET_SUMMARY)
    tr_thy = load_csv(TRIPLET_THEORY)

    # local patch: exclude the bad-branch repeat (r7) at alpha=0.3, Delta=0.6,
    # N=500, dF=1.5 from the triplet training statistics (see the .meta.md next
    # to the patch file for the original 10-repeat stats).
    patch_path = os.path.join(DATA, "triplet_cleaned_dF1.5_patch.csv")
    if os.path.exists(patch_path):
        for pr in load_csv(patch_path):
            for r in tr_sum:
                if (float(r["alpha"]) == float(pr["alpha"])
                        and float(r["Delta"]) == float(pr["Delta"])
                        and int(r["N"]) == int(pr["N"])
                        and float(r["dF"]) == float(pr["dF"])):
                    for k in ("Acc_mean", "Acc_sd", "Dminus2_mean",
                              "Dminus2_sd", "Dplus2_mean", "Dplus2_sd",
                              "n_conv"):
                        if pr.get(k):
                            r[k] = pr[k]

    colors = {"aggregated_logistic": "#2ca02c", "aggregated_hinge": "#98df8a",
              "raw3p_logistic": "#d62728", "raw3p_hinge": "#ff9896"}
    obs = [("Acc", "accuracy"), ("Dminus2", r"$D_-^2$"), ("Dplus2", r"$D_+^2$")]
    deltas = (0.6,) if args.simple else (0.3, 0.6)
    enc_losses = ([("aggregated", "logistic"), ("aggregated", "hinge")]
                  if args.simple else
                  [(e, l) for e in ("aggregated", "raw3p")
                   for l in ("logistic", "hinge")])
    n_rows = 2 if args.simple else 4
    figsize = (11.5, 7.2) if args.simple else (12.5, 13.5)
    if args.simple:
        response_style.apply()
    stem = "fig_supervised_baseline_E4_simple" if args.simple else "fig_supervised_baseline_E4"

    if args.simple:
        fig, axes = plt.subplots(n_rows, 3,
                                 figsize=(response_style.FIG_WIDTH, 6.3),
                                 layout="constrained", sharex=True)
    else:
        fig, axes = plt.subplots(n_rows, 3, figsize=figsize)
    table_rows = []
    geo_rows = []
    for i, alpha in enumerate((0.3, 1.2)):
        for j, Delta in enumerate(deltas):
            row = i if args.simple else 2 * i + j
            thy = [r for r in tr_thy if float(r["alpha"]) == alpha
                   and float(r["Delta"]) == Delta]
            dF = [float(r["dF"]) for r in thy]
            tr5 = [r for r in tr_sum if float(r["alpha"]) == alpha
                   and float(r["Delta"]) == Delta and int(r["N"]) == 500]
            dF5 = [float(r["dF"]) for r in tr5]
            acc5 = [float(r["Acc_mean"]) for r in tr5]
            orow = [r for r in ref if float(r["alpha"]) == alpha
                    and float(r["Delta"]) == Delta][0]

            base = {}
            for enc, loss in enc_losses:
                key = f"{enc}_{loss}"
                for q in ("Acc", "Dminus2", "Dplus2"):
                    r5 = [r for r in cell_rows(sup, alpha, Delta, enc, loss, q)
                          if int(r["N"]) == 500][0]
                    base[f"{key}_{q}"] = (float(r5["mean"]), float(r5["sd"]))
            if not args.simple:
                trow = dict(alpha=alpha, Delta=Delta)
                trow["triplet_dF0_Acc"] = acc5[dF5.index(0.0)]
                trow["triplet_dF0_Dm2"] = tr5[dF5.index(0.0)]["Dminus2_mean"]
                trow["triplet_dF0_Dp2"] = tr5[dF5.index(0.0)]["Dplus2_mean"]
                trow["triplet_dF45_Dm2"] = tr5[dF5.index(4.5)]["Dminus2_mean"]
                trow["triplet_dF45_Dp2"] = tr5[dF5.index(4.5)]["Dplus2_mean"]
                for enc, loss in enc_losses:
                    key = f"{enc}_{loss}"
                    rr = rs_row(rs, alpha, Delta, enc, loss)
                    trow[f"{key}_Acc"] = base[f"{key}_Acc"][0]
                    trow[f"{key}_Acc_rs"] = float(rr["Acc_orig"])
                    trow[f"{key}_Dm2"] = base[f"{key}_Dminus2"][0]
                    trow[f"{key}_Dm2_rs"] = float(rr["Dm2"])
                    trow[f"{key}_Dp2"] = base[f"{key}_Dplus2"][0]
                    trow[f"{key}_Dp2_rs"] = float(rr["Dp2"])
                trow["oracle"] = float(orow["oracle_orig"])
                table_rows.append(trow)

            for c, (q, qlabel) in enumerate(obs):
                ax = axes[row][c]
                if q == "Acc":
                    th_y = [float(r["Acc"]) for r in thy]
                    tr_y = acc5
                    tr_sd = [float(r["Acc_sd"]) for r in tr5]
                    ory = float(orow["oracle_orig"])
                elif q == "Dminus2":
                    th_y = [float(r["Dm2"]) for r in thy]
                    tr_y = [float(r["Dminus2_mean"]) for r in tr5]
                    tr_sd = [float(r["Dminus2_sd"]) for r in tr5]
                    ory = None
                else:
                    th_y = [float(r["Dp2"]) for r in thy]
                    tr_y = [float(r["Dplus2_mean"]) for r in tr5]
                    tr_sd = [float(r["Dplus2_sd"]) for r in tr5]
                    ory = None
                first = (row == 0 and c == 0)
                ax.plot(dF, th_y, color="#1f77b4", lw=1.3,
                        label=(r"triplet RS $\beta{=}20$" if first else None))
                ax.errorbar(dF5, tr_y, yerr=tr_sd, fmt="o", ms=4.5,
                            color="#1f77b4", elinewidth=1.0,
                            label=(r"triplet trained $N{{=}}500$" if first else None))
                for enc, loss in enc_losses:
                    key = f"{enc}_{loss}"
                    m, s = base[f"{key}_{q}"]
                    ax.axhline(m, color=colors[key], lw=1.3,
                               ls="--" if loss == "logistic" else ":",
                               label=(f"{enc} {loss} $N{{=}}500$" if first else None))
                    ax.fill_between([0, 4.5], m - s, m + s,
                                    color=colors[key], alpha=0.10)
                    rr = rs_row(rs, alpha, Delta, enc, loss)
                    rv = {"Acc": rr["Acc_orig"], "Dminus2": rr["Dm2"],
                          "Dplus2": rr["Dp2"]}[q]
                    ax.plot([4.45], [float(rv)], marker="d", ms=5,
                            color=colors[key])
                if ory is not None:
                    ax.axhline(ory, color="k", lw=1.2, ls="-.",
                               label=(r"oracle $\Phi(m/\Delta)$" if first else None))
                if first and not args.simple:
                    ax.legend(fontsize=7.5, loc="lower right", framealpha=0.9)
                if not args.simple:
                    ax.set_title(rf"$\alpha={alpha},\ \Delta={Delta}$", fontsize=10)
                    ax.set_ylabel(qlabel)
                elif c == 0:
                    ax.set_ylabel(rf"$\alpha={alpha},\ \Delta={Delta}$" + f"\n{qlabel}")
                if row == n_rows - 1:
                    ax.set_xlabel(r"margin $d_{\rm F}$")

            if not args.simple:
                for enc, loss in enc_losses:
                    key = f"{enc}_{loss}"
                    bacc = base[f"{key}_Acc"][0]
                    k = int(np.argmin([abs(a - bacc) for a in acc5]))
                    geo_rows.append(dict(
                        alpha=alpha, Delta=Delta, baseline=key,
                        base_Acc=round(bacc, 5),
                        base_Dm2=round(base[f"{key}_Dminus2"][0], 5),
                        base_Dp2=round(base[f"{key}_Dplus2"][0], 5),
                        triplet_dF=float(dF5[k]),
                        triplet_Acc=round(acc5[k], 5),
                        triplet_Dm2=round(float(tr5[k]["Dminus2_mean"]), 5),
                        triplet_Dp2=round(float(tr5[k]["Dplus2_mean"]), 5),
                        dAcc=round(abs(acc5[k] - bacc), 5),
                        dDm2=round(float(tr5[k]["Dminus2_mean"])
                                   - base[f"{key}_Dminus2"][0], 5),
                        dDp2=round(float(tr5[k]["Dplus2_mean"])
                                   - base[f"{key}_Dplus2"][0], 5)))
    if args.simple:
        for c, title in enumerate(["(a) accuracy", r"(b) $D_-^2$", r"(c) $D_+^2$"]):
            axes[0, c].set_title(title)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=3)
    else:
        fig.suptitle("Supervised baselines (aggregated / raw-3P, logistic / hinge) "
                     "vs margin-dependent triplet learning\n"
                     r"columns: accuracy, $D_-^2$, $D_+^2$;  evaluated on the original "
                     r"mixture (noise $\Delta$); diamonds = [S4] RS predictions",
                     fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{stem}.{ext}"), dpi=160)
    plt.close(fig)

    if not args.simple:
        with open(os.path.join(DATA, "comparison_table.csv"), "w", newline="") as fh:
            dw = csv.DictWriter(fh, fieldnames=list(table_rows[0].keys()))
            dw.writeheader()
            dw.writerows(table_rows)
        with open(os.path.join(DATA, "geometry_comparison_table.csv"), "w",
                  newline="") as fh:
            dw = csv.DictWriter(fh, fieldnames=list(geo_rows[0].keys()))
            dw.writeheader()
            dw.writerows(geo_rows)
        print(f"[e4_make_figure] wrote {FIG}/{stem}.{{pdf,png}}, "
              f"{DATA}/comparison_table.csv, {DATA}/geometry_comparison_table.csv")
    else:
        print(f"[e4_make_figure] wrote {FIG}/{stem}.{{pdf,png}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
