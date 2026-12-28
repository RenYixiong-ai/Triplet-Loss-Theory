"""e3_make_figure_branch_stability.py -- R1-M2(a2) spinodal / stability figure.

Plots, from 2026-12-16_branch_stability.csv, the largest real eigenvalue
lambda_max_re of dF/dx at each fixed point vs Delta (panel a) and the branch
alignment M vs Delta (panel b), for alpha=0.3, dF=2.  lambda_max_re < 1 = local
minimum (stable), > 1 = saddle; the aligned branch folds (spinodal) where its
lambda_max_re crosses 1 near Delta ~ 0.9.
"""
from __future__ import annotations
import csv, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import e3_io as IO
import response_style


def _f(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def load():
    rows = []
    for fn in glob.glob(IO.data_path("2026-12-16_branch_stability*.csv")):
        if "smoke" in fn or "shard" in fn:
            continue
        lines = [ln for ln in open(fn) if not ln.startswith("#")]
        rows.extend(csv.DictReader(lines))
    return rows


def main():
    response_style.apply()
    rows = [r for r in load() if _f(r["alpha"]) == 0.3 and _f(r["dF"]) == 2.0]
    fig, ax = plt.subplots(1, 2, figsize=(response_style.FIG_WIDTH, 4.2),
                           constrained_layout=True)

    for r in rows:
        D = _f(r["Delta"]); lam = _f(r["lambda_max_re"]); M = _f(r["M"])
        b = r["branch"]
        stable = r["classifier"] == "stable"
        col = "tab:blue" if b == "aligned" else "tab:grey"
        mk = "o" if stable else "x"
        ax[0].plot(D, lam, mk, color=col, ms=5.0 if stable else 7.0, mew=1.2,
                   zorder=3 if b == "aligned" else 2)
        ax[1].plot(D, abs(M), mk, color=col, ms=5.0 if stable else 7.0, mew=1.2)

    ax[0].axhline(1.0, color="k", ls="--", lw=1, label=r"$\lambda_{\rm max}=1$ (spinodal)")
    ax[0].axvline(0.9, color="tab:red", ls=":", lw=1)
    ax[0].set_xlabel(r"$\Delta$")
    ax[0].set_ylabel(r"$\lambda_{\rm max}=\max\Re\,\mathrm{eig}(dF/dx)$")
    ax[0].set_title(r"(a) branch stability, $\alpha=0.3$, $d_F=2$")
    ax[0].set_ylim(-1, 8)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color="tab:blue", ms=5.0,
                       label="aligned stable"),
               Line2D([], [], marker="x", ls="", color="tab:blue", ms=7.0,
                       label="aligned saddle"),
               Line2D([], [], marker="o", ls="", color="tab:grey", ms=5.0,
                       label="trivial ($M=0$)")]
    ax[0].legend(handles=handles)

    ax[1].set_xlabel(r"$\Delta$")
    ax[1].set_ylabel(r"$|M|$")
    ax[1].set_title(r"(b) branch alignment $M$ vs $\Delta$")
    ax[1].set_ylim(-0.02, 0.8)
    ax[1].axvline(0.9, color="tab:red", ls=":", lw=1)

    out = IO.figure_dir("fig_branch_stability_E3")
    fig.savefig(os.path.join(out, "fig_branch_stability_E3.pdf"))
    fig.savefig(os.path.join(out, "fig_branch_stability_E3.png"), dpi=160)
    plt.close(fig)
    print("[fig] wrote", IO.rel(os.path.join(out, "fig_branch_stability_E3.pdf")))


if __name__ == "__main__":
    main()
