# =============================================================================
# e8_make_figure.py -- E8 anisotropic figures from data/processed/E8_anisotropic.
#
# Usage:
#   cd code/E8_anisotropic
#   python3 scripts/e8_make_figure.py --config config/config.json
# =============================================================================
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.dirname(HERE)
CODE = os.path.dirname(PACKAGE)


def load_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def fval(r, key, default=np.nan):
    try:
        return float(r[key])
    except (ValueError, TypeError):
        return default


def figure_dir(cfg):
    return os.path.join(PACKAGE, cfg["output"]["figure_dir"])


def data_dir(cfg):
    return os.path.join(PACKAGE, cfg["output"]["data_dir"], cfg["output"]["tag"])


def style():
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


def fig_special_cases(cfg):
    rows = load_csv(os.path.join(data_dir(cfg), "special_cases.csv"))
    cases = ["isotropic", "spike_signal", "two_scale"]
    labels = {"isotropic": r"$\Sigma_0=\Delta^2 I$ (isotropic)",
              "spike_signal": r"spike along signal",
              "two_scale": "two-scale"}
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for case in cases:
        r = [x for x in rows if x["case"] == case and x["param"] in ("nan", "1.0")]
        if case == "spike_signal":
            r = [x for x in rows if x["case"] == case and abs(fval(x, "param") - 1.0) < 1e-9]
        if not r:
            continue
        dF = [fval(x, "dF") for x in r]
        acc = [fval(x, "accuracy") for x in r]
        ax.plot(dF, acc, "o-", label=labels[case])
    ax.set_xlabel(r"margin $d_{\rm F}$")
    ax.set_ylabel("clean accuracy")
    ax.set_title(r"$\Sigma_0$ effect on clean accuracy ($\alpha=0.3,\ \beta=20$)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(figure_dir(cfg), "fig_anisotropic_special_cases.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"[E8] wrote {out}")


def fig_trace_vs_spectrum(cfg):
    rows = load_csv(os.path.join(data_dir(cfg), "spectral_scan.csv"))
    pw = [x for x in rows if x["family"] == "powerlaw"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for gamma in sorted({x["key"] for x in pw}, key=float):
        r = [x for x in pw if abs(fval(x, "key") - float(gamma)) < 1e-9]
        dF = [fval(x, "dF") for x in r]
        acc = [fval(x, "accuracy") for x in r]
        ax.plot(dF, acc, "o-", label=rf"power-law $\gamma={gamma}$")
    # isotropic reference
    iso = [x for x in load_csv(os.path.join(data_dir(cfg), "special_cases.csv"))
           if x["case"] == "isotropic"]
    if iso:
        ax.plot([fval(x, "dF") for x in iso], [fval(x, "accuracy") for x in iso],
                "k--", label="isotropic (same trace)")
    ax.set_xlabel(r"margin $d_{\rm F}$")
    ax.set_ylabel("clean accuracy")
    ax.set_title("trace vs spectrum (fixed mean eigenvalue)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(figure_dir(cfg), "fig_anisotropic_trace_vs_spectrum.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"[E8] wrote {out}")


def fig_signal_angle(cfg):
    rows = load_csv(os.path.join(data_dir(cfg), "spectral_scan.csv"))
    sa = [x for x in rows if x["family"] == "signal_angle"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for sfrac in sorted({x["key"] for x in sa}, key=float):
        r = [x for x in sa if abs(fval(x, "key") - float(sfrac)) < 1e-9]
        dF = [fval(x, "dF") for x in r]
        acc = [fval(x, "accuracy") for x in r]
        ax.plot(dF, acc, "o-", label=rf"signal frac hi-noise={sfrac}")
    ax.set_xlabel(r"margin $d_{\rm F}$")
    ax.set_ylabel("clean accuracy")
    ax.set_title("signal-eigenbasis angle (two-scale spectrum)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(figure_dir(cfg), "fig_anisotropic_signal_angle.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"[E8] wrote {out}")


def fig_gauss_fgsm(cfg):
    rows = load_csv(os.path.join(data_dir(cfg), "gauss_fgsm.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
    for name in sorted({x["case"] for x in rows}):
        g = [x for x in rows if x["case"] == name and x["attack"] == "gaussian"]
        f = [x for x in rows if x["case"] == name and x["attack"] == "fgsm"]
        axes[0].plot([fval(x, "budget") for x in g], [fval(x, "accuracy") for x in g],
                     "o-", label=name)
        axes[1].plot([fval(x, "budget") for x in f], [fval(x, "accuracy") for x in f],
                     "o-", label=name)
    axes[0].set_xlabel(r"$\sigma$"); axes[0].set_ylabel("accuracy")
    axes[0].set_title("Gaussian noise")
    axes[1].set_xlabel(r"$\epsilon$"); axes[1].set_ylabel("accuracy")
    axes[1].set_title("FGSM")
    axes[0].legend(fontsize=6); axes[1].legend(fontsize=6)
    fig.tight_layout()
    out = os.path.join(figure_dir(cfg), "fig_anisotropic_gauss_fgsm.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"[E8] wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config) as fh:
        cfg = json.load(fh)
    style()
    fig_special_cases(cfg)
    fig_trace_vs_spectrum(cfg)
    fig_signal_angle(cfg)
    fig_gauss_fgsm(cfg)


if __name__ == "__main__":
    main()
