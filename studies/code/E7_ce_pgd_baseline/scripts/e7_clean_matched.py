#!/usr/bin/env python3
"""E7 -- R1-m15 clean-matched robustness + conditional-retention analysis.

Reads the continuous-attack-strength image results (fgsm_/gaussian_/pgd_ npz with
per-sample `per_correct` at 21 strengths over the 10k test set) and produces the
R1-m15 deliverables:

  * clean accuracy, robust accuracy (FGSM eps=0.2, Gaussian sigma=0.2, PGD eps=0.2),
    robust/clean ratio, and conditional retention P(attack correct | clean correct),
    per margin, aggregated over the 10 training repeats (mean +/- sample sd, ddof=1);
  * a 2 x 4 figure (rows MNIST/FashionMNIST; columns clean Acc, robust Acc,
    robust/clean ratio, conditional retention) with the clean-matched plateau band
    shaded.

PGD columns are included only when pgd_*.npz files exist (the PGD sweep may still be
running); otherwise the PGD panels stay empty and the script records `pgd_available`.
This script does NOT train, attack, or modify any read-only source.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)

sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "common")))
import response_style  # noqa: E402


def load_cfg(path):
    with open(path) as fh:
        return json.load(fh)


def aggregate_per_margin(values_by_repeat):
    """values_by_repeat: list of 10 per-repeat floats -> (mean, sd, n)."""
    v = np.asarray([x for x in values_by_repeat if x is not None], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), 0
    if v.size == 1:
        return float(v[0]), 0.0, int(v.size)
    return float(v.mean()), float(v.std(ddof=1)), int(v.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(PKG, "config", "config.json"))
    args = ap.parse_args()
    cfg = load_cfg(args.config)

    raw = os.path.abspath(os.path.join(PKG, cfg["source_readonly"]["continuous_image_raw"]))
    data_dir = os.path.abspath(os.path.join(PKG, cfg["output"]["data_dir"]))
    fig_dir = os.path.abspath(os.path.join(PKG, cfg["output"]["figure_dir"]))
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    ti = cfg["attack_strengths"]["target_idx"]
    eps_target = cfg["attack_strengths"]["eps_target"]
    sigma_target = cfg["attack_strengths"]["sigma_target"]
    datasets = cfg["datasets"]
    margins = cfg["margins"]
    repeats = cfg["repeats"]
    bands = cfg["clean_matched"]

    rows = []
    pgd_available = False
    for ds in datasets:
        for m_idx, dF in enumerate(margins):
            # per-condition per-repeat values
            c_fgsm = []; c_gauss = []; c_pgd = []
            r_fgsm = []; r_gauss = []; r_pgd = []
            cl = []
            for r in repeats:
                fp = os.path.join(raw, f"fgsm_{ds}_r{r}_m{m_idx}.npz")
                gp = os.path.join(raw, f"gaussian_{ds}_r{r}_m{m_idx}.npz")
                pp = os.path.join(raw, f"pgd_{ds}_r{r}_m{m_idx}.npz")
                if not (os.path.exists(fp) and os.path.exists(gp)):
                    continue
                fz = np.load(fp); gz = np.load(gp)
                f = fz["per_correct"].astype(np.float64)   # (n_strengths, 10000)
                g = gz["per_correct"].astype(np.float64)
                f_str = fz["strengths"]; g_str = gz["strengths"]
                f_ti = int(np.argmin(np.abs(f_str - eps_target)))
                g_ti = int(np.argmin(np.abs(g_str - sigma_target)))
                clean = f[0]
                n_clean = clean.sum()
                cl.append(float(clean.mean()))
                c_fgsm.append(float(f[f_ti].mean()))
                c_gauss.append(float(g[g_ti].mean()))
                if n_clean > 0:
                    r_fgsm.append(float((f[f_ti] * clean).sum() / n_clean))
                    r_gauss.append(float((g[g_ti] * clean).sum() / n_clean))
                if os.path.exists(pp):
                    pz = np.load(pp)
                    p = pz["per_correct"].astype(np.float64)
                    p_str = pz["strengths"]
                    p_ti = int(np.argmin(np.abs(p_str - eps_target)))
                    c_pgd.append(float(p[p_ti].mean()))
                    r_pgd.append(float((p[p_ti] * clean).sum() / n_clean) if n_clean > 0 else None)
                    pgd_available = True
                else:
                    c_pgd.append(None); r_pgd.append(None)

            def agg(x):
                m_, s_, n_ = aggregate_per_margin(x)
                return m_, s_, n_

            acc_clean = agg(cl)
            acc_fgsm = agg(c_fgsm); acc_gauss = agg(c_gauss); acc_pgd = agg(c_pgd)
            ret_fgsm = agg(r_fgsm); ret_gauss = agg(r_gauss); ret_pgd = agg(r_pgd)

            def ratio(acc_m, acc_s, acc_n, clean_m):
                if acc_n == 0 or not np.isfinite(acc_m) or clean_m <= 0:
                    return float("nan")
                return acc_m / clean_m

            band = "plateau" if dF in bands[ds]["plateau"] else ("collapse" if dF in bands[ds]["collapse"] else "other")
            rows.append(dict(
                dataset=ds, dF=dF, band=band,
                acc_clean_mean=acc_clean[0], acc_clean_sd=acc_clean[1], n=acc_clean[2],
                acc_fgsm_mean=acc_fgsm[0], acc_fgsm_sd=acc_fgsm[1],
                acc_gauss_mean=acc_gauss[0], acc_gauss_sd=acc_gauss[1],
                acc_pgd_mean=acc_pgd[0], acc_pgd_sd=acc_pgd[1], acc_pgd_n=acc_pgd[2],
                ret_fgsm_mean=ret_fgsm[0], ret_fgsm_sd=ret_fgsm[1],
                ret_gauss_mean=ret_gauss[0], ret_gauss_sd=ret_gauss[1],
                ret_pgd_mean=ret_pgd[0], ret_pgd_sd=ret_pgd[1], ret_pgd_n=ret_pgd[2],
                ratio_fgsm=ratio(acc_fgsm[0], acc_fgsm[1], acc_fgsm[2], acc_clean[0]),
                ratio_gauss=ratio(acc_gauss[0], acc_gauss[1], acc_gauss[2], acc_clean[0]),
                ratio_pgd=ratio(acc_pgd[0], acc_pgd[1], acc_pgd[2], acc_clean[0]),
            ))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(data_dir, "clean_matched_summary.csv"), index=False)

    meta = dict(
        config=args.config, raw_source=raw, pgd_available=pgd_available,
        target_idx=ti, eps=cfg["attack_strengths"]["eps_target"],
        sigma=cfg["attack_strengths"]["sigma_target"],
        n_repeats=len(repeats),
    )
    with open(os.path.join(data_dir, "run.json"), "w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)

    make_figure(df, bands, pgd_available, fig_dir, cfg["figure"])

    print(f"[E7] wrote {os.path.join(data_dir, 'clean_matched_summary.csv')}")
    print(f"[E7] pgd_available={pgd_available}")
    print(df[["dataset", "dF", "band", "acc_clean_mean", "acc_fgsm_mean",
              "acc_gauss_mean", "acc_pgd_mean", "ret_fgsm_mean", "ret_gauss_mean"]].to_string(index=False))


def make_figure(df, bands, pgd_available, fig_dir, fig_cfg):
    response_style.apply()
    blue, orange, green, gray = "#146098", "#C64A18", "#00816E", "#526273"
    fig, axes = plt.subplots(2, 4, figsize=(response_style.FIG_WIDTH, 6.0),
                             sharex=True, layout="constrained")
    for row, ds in enumerate(["MNIST", "FashionMNIST"]):
        b = df[df.dataset == ds].sort_values("dF")
        x = b.dF.values
        plateau = bands[ds]["plateau"]
        for col in range(4):
            ax = axes[row, col]
            if plateau:
                xlo, xhi = min(plateau) - 0.25, max(plateau) + 0.25
                ax.axvspan(xlo, xhi, color=green, alpha=0.10, lw=0)
        # (a) clean
        ax = axes[row, 0]
        ax.errorbar(x, 100 * b.acc_clean_mean, yerr=100 * b.acc_clean_sd, fmt="o-",
                    color=gray, capsize=2, lw=1.2, label="Clean")
        ax.set_ylabel(f"{ds}\nClean accuracy (%)")
        ax.set_ylim(0, 100)
        # (b) robust accuracy
        ax = axes[row, 1]
        ax.errorbar(x, 100 * b.acc_fgsm_mean, yerr=100 * b.acc_fgsm_sd, fmt="o-",
                    color=orange, capsize=2, label="FGSM ε=0.2")
        ax.errorbar(x, 100 * b.acc_gauss_mean, yerr=100 * b.acc_gauss_sd, fmt="s-",
                    color=blue, capsize=2, label="Gaussian σ=0.2")
        if pgd_available:
            ax.errorbar(x, 100 * b.acc_pgd_mean, yerr=100 * b.acc_pgd_sd, fmt="^-",
                        color=green, capsize=2, label="PGD ε=0.2")
        ax.set_ylabel("Robust accuracy (%)")
        ax.set_ylim(0, 100)
        # (c) robust / clean ratio
        ax = axes[row, 2]
        ax.plot(x, b.ratio_fgsm, "o-", color=orange, label="FGSM")
        ax.plot(x, b.ratio_gauss, "s-", color=blue, label="Gaussian")
        if pgd_available:
            ax.plot(x, b.ratio_pgd, "^-", color=green, label="PGD")
        ax.set_ylabel("Robust / clean")
        # (d) conditional retention
        ax = axes[row, 3]
        ax.errorbar(x, 100 * b.ret_fgsm_mean, yerr=100 * b.ret_fgsm_sd, fmt="o-",
                    color=orange, capsize=2, label="FGSM")
        ax.errorbar(x, 100 * b.ret_gauss_mean, yerr=100 * b.ret_gauss_sd, fmt="s-",
                    color=blue, capsize=2, label="Gaussian")
        if pgd_available:
            ax.errorbar(x, 100 * b.ret_pgd_mean, yerr=100 * b.ret_pgd_sd, fmt="^-",
                        color=green, capsize=2, label="PGD")
        ax.set_ylabel("Conditional retention (%)")
        ax.set_ylim(0, 100)
    for col, title in enumerate(["(a) Clean accuracy", "(b) Robust accuracy",
                                 "(c) Robust / clean", "(d) Conditional retention"]):
        axes[0, col].set_title(title)
    for col in range(4):
        axes[1, col].set_xlabel("Margin $d_F$")
    handles, labels = [], []
    for ax in (axes[0, 0], axes[0, 1]):
        h, l = ax.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(l)
    fig.legend(handles, labels, loc="outside upper center", ncol=4)
    for ext in fig_cfg["formats"]:
        path = os.path.join(fig_dir, f"{fig_cfg['filename']}.{ext}")
        fig.savefig(path, dpi=fig_cfg["png_dpi"] if ext == "png" else None)
        print(f"[E7] wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
