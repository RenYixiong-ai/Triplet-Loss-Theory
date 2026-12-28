#!/usr/bin/env python3
"""Generate the 9 main figures and 11 Gaussian supplementary figures (PDF+PNG).

Reads only saved summary/theory results (data/summary, data/theory); never runs
training or attacks.  Each figure is emitted as PDF and PNG (>=300 dpi).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, out_path, load_config

SUM = out_path("data", "summary")
TH = out_path("data", "theory")
OUT = out_path("output")

GS = None
RS = None
IS = None
CFG = None

MARGIN_COLORS = {0.0: "#1f77b4", 0.5: "#ff7f0e", 1.5: "#2ca02c",
                 2.0: "#d62728", 3.0: "#9467bd", 3.5: "#8c564b", 4.5: "#e377c2"}
MARGIN_MARKERS = {0.0: "o", 0.5: "s", 1.5: "^", 2.0: "D",
                  3.0: "v", 3.5: "P", 4.5: "X"}


def _style_ax(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3, lw=0.5)


def _save(fig, name):
    for ext in ("pdf", "png"):
        p = os.path.join(OUT, f"{name}.{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] {name}.pdf/.png", flush=True)


def _load():
    global GS, RS, IS, CFG
    CFG = load_config()
    GS = np.load(os.path.join(SUM, "gaussian_summary.npz"), allow_pickle=False)
    RS = np.load(os.path.join(TH, "gaussian_rs_lines.npz"), allow_pickle=False)
    IS = np.load(os.path.join(SUM, "image_summary.npz"), allow_pickle=False)


def _pgd_protocol_label():
    """Adopted PGD protocol label from summary (per dataset, escalation-aware)."""
    if "pgd_steps" in IS.files:
        steps = [int(s) for s in IS["pgd_steps"]]
        restarts = [int(r) for r in IS["pgd_restarts"]]
    else:
        steps = [int(CFG["image"]["pgd"]["steps"])]
        restarts = [int(CFG["image"]["pgd"]["restarts"])]
    seen = []
    for s, r in zip(steps, restarts):
        tag = f"{s}/{r}"
        if tag not in seen:
            seen.append(tag)
    return "PGD-" + (" & ".join(seen) if len(seen) > 1 else seen[0])


def _image_series(condition, di, fi, metric):
    """(x, mean, sd) for one (dataset, margin, metric) under a condition.

    For FGSM uses the combined (base + 7.2 midpoints) grid when resolution data
    is present; otherwise the base grid.  Handles the margin_mean naming quirk.
    """
    if condition == "fgsm" and "fgsm_strengths" in IS.files:
        n = int(IS["fgsm_nstrengths"][di])
        x = IS["fgsm_strengths"][di, :n]
        mean = IS[f"fgsm_{metric}_mean"][di, fi, :n]
        sd = IS[f"fgsm_{metric}_sd"][di, fi, :n]
        return x, mean, sd
    ci = list(IS["conditions"]).index(condition)
    x = IS["strengths"]
    if metric == "margin_mean":
        return x, IS["margin_mean"][di, fi, ci], IS["margin_mean_sd"][di, fi, ci]
    return x, IS[f"{metric}_mean"][di, fi, ci], IS[f"{metric}_sd"][di, fi, ci]


EPS = "ε"
SIG = "σ"
ALP = "α"
DEL = "Δ"
DP2 = "$D_-^2$"
DM2 = "$D_+^2$"
GAP = "$D_-^2-D_+^2$"


def _gaussian_response_panel(ax, alpha, Delta, N, layer, metric, xgrid):
    ai = list(GS["alphas"]).index(alpha)
    di = list(GS["deltas"]).index(Delta)
    ni = list(GS["Ns"]).index(N)
    dF = GS["dF"]
    rep_margins = CFG["figures"]["represent_margins"]
    for m in rep_margins:
        fi = int(np.where(np.isclose(dF, m))[0][0])
        c = MARGIN_COLORS[m]
        key = f"{layer}_{metric}_mean"
        mean = GS[key][ai, di, ni, fi]
        sd = GS[f"{layer}_{metric}_sd"][ai, di, ni, fi]
        ax.plot(xgrid, mean, color=c, lw=1.6, label=f"$d_F={m:g}$")
        if layer.endswith("emp"):
            ax.fill_between(xgrid, mean - sd, mean + sd, color=c, alpha=0.18, lw=0)
        ana_key = f"{layer.split('_')[0]}_ana_{metric}_mean"
        ana = GS[ana_key][ai, di, ni, fi]
        ax.plot(xgrid, ana, color=c, ls=":", lw=1.1)  # dotted = conditional analytic
        rs_key = f"fgsm_{metric}" if layer.startswith("fgsm") else f"gauss_{metric}"
        th = RS[rs_key][ai, di, fi]
        ax.plot(xgrid, th, color=c, ls="--", lw=1.1)  # dashed = independent RS
    return ax


def figure_gaussian_response(alpha, Delta, N, name):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
    eps = GS["eps"]; sigma = GS["sigma"]
    for row, (layer, xgrid, xlab) in enumerate(
            [("gauss_emp", sigma, SIG), ("fgsm_emp", eps, EPS)]):
        for col, metric in enumerate(["Acc", "Dminus2", "Dplus2"]):
            ax = axes[row, col]
            _gaussian_response_panel(ax, alpha, Delta, N, layer, metric, xgrid)
            ylab = {"Acc": "Accuracy", "Dminus2": DP2, "Dplus2": DM2}[metric]
            _style_ax(ax, xlab, ylab)
            if metric == "Acc":
                ax.set_ylim(0, 1)
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle(f"Gaussian continuous response  ({ALP}={alpha}, {DEL}={Delta}, N={N})",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, name)


def figure_all_gaussian_response():
    g = CFG["gaussian"]
    main = CFG["figures"]["main_gaussian_params"]
    figure_gaussian_response(main["alpha"], main["Delta"], main["N"],
                             "gaussian_strength_response")
    for a in g["alphas"]:
        for d in g["deltas"]:
            for N in g["Ns"]:
                if (a, d, N) == (main["alpha"], main["Delta"], main["N"]):
                    continue
                name = f"gaussian_strength_response_a{a}_D{d}_N{N}"
                figure_gaussian_response(a, d, N, name)


def figure_gaussian_direction_reversal():
    t = GS["figB_t"]
    rep_margins = CFG["figures"]["represent_margins"]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
    alphas = CFG["gaussian"]["alphas"]
    for ri, a in enumerate(alphas):
        ai = list(GS["alphas"]).index(a)
        for ci, (col, ylab) in enumerate(
                [("Acc", "Accuracy"), ("mu", "mean(y·tanh(h_adv))"),
                 ("gap", GAP)]):
            ax = axes[ri, ci]
            for mi, m in enumerate(rep_margins):
                c = MARGIN_COLORS[m]
                emp = GS[f"figB_emp_{col}_mean"][ai, mi]
                emp_sd = GS[f"figB_emp_{col}_sd"][ai, mi]
                ana = GS[f"figB_ana_{col}_mean"][ai, mi]
                ax.plot(t, emp, color=c, lw=1.6, label=f"$d_F={m:g}$")
                ax.fill_between(t, emp - emp_sd, emp + emp_sd, color=c, alpha=0.18, lw=0)
                ax.plot(t, ana, color=c, ls="--", lw=1.1)
            ax.axvline(1.0, color="k", ls=":", lw=1.0)
            ax.axhline(0.0, color="k", ls="-", lw=0.7)
            if col == "Acc":
                ax.axhline(0.5, color="gray", ls=":", lw=0.8)
                ax.set_ylim(0, 1)
            _style_ax(ax, f"{EPS}/{EPS}_c", ylab)
    axes[0, 0].legend(fontsize=7, loc="best")
    axes[0, 0].set_title(f"{ALP}=0.3", fontsize=10)
    axes[1, 0].set_title(f"{ALP}=1.2", fontsize=10)
    fig.suptitle(f"Gaussian direction reversal  ({DEL}=0.6, N=500; solid=empirical, dashed=conditional)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "gaussian_direction_reversal")


def figure_image_response(condition):
    ds_idx = {d: i for i, d in enumerate(IS["datasets"])}
    rep_margins = CFG["figures"]["represent_margins"]
    xlab = {"fgsm": EPS, "pgd": EPS, "gaussian": SIG}[condition]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
    for ri, ds in enumerate(IS["datasets"]):
        di = ds_idx[ds]
        for cj, metric in enumerate(["acc", "Dminus2", "Dplus2"]):
            ax = axes[ri, cj]
            for m in rep_margins:
                fi = int(np.where(np.isclose(IS["dF"], m))[0][0])
                c = MARGIN_COLORS[m]
                x, mean, sd = _image_series(condition, di, fi, metric)
                ax.plot(x, mean, color=c, lw=1.6, label=f"$d_F={m:g}$")
                ax.fill_between(x, mean - sd, mean + sd, color=c, alpha=0.18, lw=0)
            ylab = {"acc": "Accuracy", "Dminus2": DP2, "Dplus2": DM2}[metric]
            if metric == "acc":
                ax.set_ylim(0, 1)
            _style_ax(ax, xlab, ylab)
    axes[0, 0].set_title(f"{IS['datasets'][0]}", fontsize=10)
    axes[1, 0].set_title(f"{IS['datasets'][1]}", fontsize=10)
    axes[0, 0].legend(fontsize=7, loc="best")
    cond_name = {"fgsm": "FGSM", "pgd": _pgd_protocol_label(), "gaussian": "Gaussian"}[condition]
    fig.suptitle(f"Image continuous response — {cond_name}", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, f"image_{condition}_response")


def figure_image_heatmap(metric):
    ds_idx = {d: i for i, d in enumerate(IS["datasets"])}
    conds = ["gaussian", "fgsm"]  # PGD paused (PLAN 12.2)
    cond_names = ["Gaussian", "FGSM"]
    dF = IS["dF"]
    xbase = IS["strengths"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.2))
    vmin, vmax = 0.0, 1.0
    for ri, ds in enumerate(IS["datasets"]):
        di = ds_idx[ds]
        for cj, c in enumerate(conds):
            ax = axes[ri, cj]
            if c == "fgsm" and "fgsm_strengths" in IS.files:
                n = int(IS["fgsm_nstrengths"][di])
                x = IS["fgsm_strengths"][di, :n]
                Z = IS[f"fgsm_{metric}_mean"][di, :, :n]
            else:
                ci = list(IS["conditions"]).index(c)
                x = xbase
                Z = IS[f"{metric}_mean"][di, :, ci, :]
            if metric == "gap":
                vmax = float(np.nanmax(np.abs(Z))) * 1.05
                vmin = -vmax
            im = ax.imshow(Z, aspect="auto", origin="lower",
                           extent=[x[0], x[-1], dF[0], dF[-1]],
                           cmap="viridis" if metric != "gap" else "RdBu_r",
                           vmin=vmin, vmax=vmax, interpolation="nearest")
            _style_ax(ax, {"gaussian": SIG, "fgsm": EPS, "pgd": EPS}[c], "$d_F$")
            if ri == 0:
                ax.set_title(cond_names[cj], fontsize=10)
    axes[0, 0].set_ylabel("MNIST  $d_F$", fontsize=9)
    axes[1, 0].set_ylabel("FashionMNIST  $d_F$", fontsize=9)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02,
                 label="Accuracy" if metric == "acc" else GAP)
    fig.suptitle("Image margin–strength heatmap" if metric == "acc"
                 else "Image gap heatmap", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, f"image_{metric}_heatmap")


def figure_gaussian_accuracy_heatmap():
    main = CFG["figures"]["main_gaussian_params"]
    ai = list(GS["alphas"]).index(main["alpha"])
    di = list(GS["deltas"]).index(main["Delta"])
    ni = list(GS["Ns"]).index(main["N"])
    dF = GS["dF"]
    eps = GS["eps"]; sigma = GS["sigma"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    Zf = GS["fgsm_emp_Acc_mean"][ai, di, ni]
    axes[0].imshow(Zf, aspect="auto", origin="lower",
                   extent=[eps[0], eps[-1], dF[0], dF[-1]],
                   cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    eps_c_mean = GS["order_eps_c_mean"][ai, di, ni]
    eps_c_sd = GS["order_eps_c_sd"][ai, di, ni]
    axes[0].plot(eps_c_mean, dF, color="white", lw=1.6)
    axes[0].fill_betweenx(dF, eps_c_mean - eps_c_sd, eps_c_mean + eps_c_sd,
                          color="white", alpha=0.3, lw=0)
    rs_eps_c = RS["eps_c"][ai, di]
    axes[0].plot(rs_eps_c, dF, color="red", ls="--", lw=1.2)
    _style_ax(axes[0], EPS, "$d_F$")
    axes[0].set_title("FGSM", fontsize=10)
    Zg = GS["gauss_emp_Acc_mean"][ai, di, ni]
    im1 = axes[1].imshow(Zg, aspect="auto", origin="lower",
                         extent=[sigma[0], sigma[-1], dF[0], dF[-1]],
                         cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    _style_ax(axes[1], SIG, "$d_F$")
    axes[1].set_title("Gaussian", fontsize=10)
    fig.colorbar(im1, ax=axes, fraction=0.02, pad=0.02, label="Accuracy")
    fig.suptitle("Gaussian main-parameter accuracy heatmap (white=mean eps_c, red=RS eps_c)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, "gaussian_accuracy_heatmap")


def figure_image_geometry_discriminant():
    ds_idx = {d: i for i, d in enumerate(IS["datasets"])}
    rep_margins = CFG["figures"]["represent_margins"]
    conds = ["fgsm"]  # PGD paused (PLAN 12.2)
    xbase = IS["strengths"]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.0))
    cmap = plt.cm.viridis
    for ri, ds in enumerate(IS["datasets"]):
        di = ds_idx[ds]
        axL = axes[ri, 0]
        for c in conds:
            for m in rep_margins:
                fi = int(np.where(np.isclose(IS["dF"], m))[0][0])
                x, mean, _sd = _image_series(c, di, fi, "margin_mean")
                ls = "-" if c == "fgsm" else "--"
                cname = "FGSM" if c == "fgsm" else _pgd_protocol_label()
                axL.plot(x, mean, color=MARGIN_COLORS[m], ls=ls, lw=1.6,
                         marker=MARGIN_MARKERS[m], ms=3,
                         label=f"{cname} $d_F={m:g}$")
        axL.axhline(0, color="k", lw=0.7)
        _style_ax(axL, "strength", "signed margin s = logit_y − max_{j≠y} logit_j")
        axL.set_title(f"{ds}", fontsize=10)
        axR = axes[ri, 1]
        for c in conds:
            for m in rep_margins:
                fi = int(np.where(np.isclose(IS["dF"], m))[0][0])
                x, acc, _ = _image_series(c, di, fi, "acc")
                _x, gap, _ = _image_series(c, di, fi, "gap")
                sc = axR.scatter(acc, gap, c=x, cmap=cmap, s=18,
                                 marker=MARGIN_MARKERS[m], vmin=xbase[0], vmax=xbase[-1])
        _style_ax(axR, "Accuracy", GAP)
        axR.set_title(f"{ds}", fontsize=10)
    axes[0, 0].legend(fontsize=6, loc="best", ncol=2)
    fig.colorbar(sc, ax=axes, fraction=0.03, pad=0.02, label="strength")
    fig.suptitle("Image geometry & discriminant", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, "image_geometry_discriminant")


def main():
    _load()
    figure_all_gaussian_response()
    figure_gaussian_direction_reversal()
    figure_image_response("fgsm")
    figure_image_response("gaussian")
    # PGD paused (PLAN 12.2): image_pgd_response archived, not in current set
    figure_image_heatmap("acc")
    figure_image_heatmap("gap")
    figure_gaussian_accuracy_heatmap()
    figure_image_geometry_discriminant()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
