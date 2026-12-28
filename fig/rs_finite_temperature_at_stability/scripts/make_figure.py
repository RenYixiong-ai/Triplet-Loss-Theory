"""Build the six-panel finite-temperature AT stability figure (2 x 3).

Panels (a)-(f) show the Almeida-Thouless replicon eigenvalue
lambda_AT = A^2 - alpha Delta^4 K_AT over (d_F, Delta) for
alpha = 0.3, 0.6, 0.9, 1.2, 1.5, 1.8.  A black solid line marks the
lambda_AT = 0 contour (production resolution); failed points are shown in
gray.  A single shared colorbar runs along the bottom, with the status legend
and the fixed parameters underneath it.

The color scale is a shared, zero-centered diverging symlog normalization so
that all panels are directly comparable and large magnitudes are not silently
truncated.

Usage:
    python3 make_figure.py [data/<tag>.npz] [output_basename]

Input/output paths are resolved against this directory and boundary-checked.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "output")

DF_BOUND = 4.0          # tanh-embedding geometric reference (NOT an AT line)
BOUND_COLOR = "0.45"
FAIL_COLOR = "0.82"


def _resolve_within(path, base):
    p = path if os.path.isabs(path) else os.path.join(ROOT, path)
    rp = os.path.realpath(p)
    rb = os.path.realpath(ROOT)
    if rp != rb and not rp.startswith(rb + os.sep):
        raise SystemExit("refusing to write outside workspace: " + rp)
    return rp


def main():
    npz_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        DATA, "rs_finite_temperature_at_stability_scan.npz")
    npz_path = _resolve_within(npz_path, DATA)
    out_base = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        OUT, "finite_temperature_at_stability")
    out_base = _resolve_within(out_base, OUT)

    prod = np.load(npz_path, allow_pickle=True)
    alphas = np.asarray(prod["alphas"], float)
    dF = np.asarray(prod["dF"], float)
    Delta = np.asarray(prod["Delta"], float)
    lam = np.asarray(prod["lamAT"], float)
    conv = np.asarray(prod["converged"], float).astype(bool)

    # --- shared diverging color normalization (zero-centered symlog) ---
    lamc = lam[conv]
    finite = lamc[np.isfinite(lamc)]
    vmax = float(np.nanmax(np.abs(finite))) if finite.size else 1.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    linthresh = max(1.0, vmax * 1e-3)
    norm = mcolors.SymLogNorm(linthresh=linthresh, linscale=1.0,
                              vmin=-vmax, vmax=vmax)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(FAIL_COLOR)

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": 8.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "savefig.bbox": "tight",
    })

    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.2), constrained_layout=True)

    def style_heat(ax):
        ax.set_xlim(dF[0], dF[-1])
        ax.set_ylim(Delta[0], Delta[-1])
        ax.set_xlabel(r"$d_{\rm F}$")
        ax.set_ylabel(r"$\Delta$")
        ax.tick_params(length=2.5)

    def add_bound_vline(ax):
        ax.axvline(DF_BOUND, color=BOUND_COLOR, lw=0.7, ls=":", alpha=0.85)

    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    for k, (ia, a) in enumerate(zip(range(len(alphas)), alphas)):
        ax = axes[k // 3, k % 3]
        Zm = np.ma.masked_invalid(lam[ia])
        Zm = np.ma.masked_where(~conv[ia], Zm)
        ax.pcolormesh(dF, Delta, Zm, cmap=cmap, norm=norm,
                      shading="auto", rasterized=True)
        style_heat(ax)
        add_bound_vline(ax)
        try:
            ax.contour(dF, Delta, Zm, levels=[0.0], colors="black",
                       linewidths=1.2, linestyles="-")
        except Exception:  # noqa: BLE001
            pass
        ax.set_title(f"({chr(97 + k)})  $\\alpha={a:g}$", loc="left",
                     fontsize=10, fontweight="bold", pad=4)

    # ---- shared bottom colorbar ----
    cb = fig.colorbar(sm, ax=axes, location="bottom", shrink=0.72, aspect=42,
                      pad=0.03)
    cb.set_label(r"$\lambda_{\rm AT}=A^2-\alpha\Delta^4K_{\rm AT}$")
    cb.ax.tick_params(labelsize=7.5)

    legend = (r"blue: $\lambda_{\rm AT}>0$ (stable)    red: $\lambda_{\rm AT}<0$ (unstable)    "
              r"gray: not converged (max_iter)    black: $\lambda_{\rm AT}=0$ (production $n_v=9,n_u=4$)    "
              r"dotted gray: $d_{\rm F}=4$ geometric ref.")
    params = (r"$\beta=20,\ \tau=0.25,\ m=1,\ \lambda=0.8;\quad "
              r"d_{\rm F}\in[0,4.5],\ \Delta\in[0.1,1.5];\quad "
              r"zero-centred symlog scale; sign near AT line is quadrature-sensitive")

    fig.text(0.5, 0.005, legend + "\n" + params, ha="center", va="bottom",
             fontsize=7.0)

    fig.savefig(out_base + ".pdf", dpi=300)
    fig.savefig(out_base + ".png", dpi=300)
    print("saved " + out_base + ".pdf and " + out_base + ".png")
    print("symlog vmax:", vmax, "linthresh:", linthresh)
    for ia, a in enumerate(alphas):
        c = conv[ia]
        lamc = lam[ia][c]
        print(f"  alpha={a:g}: nneg={int(np.nansum(lamc < 0))} "
              f"npos={int(np.nansum(lamc > 0))} failed={int((~c).sum())}")


if __name__ == "__main__":
    main()
