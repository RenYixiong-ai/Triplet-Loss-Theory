"""Plot the fine zero-T phase diagram + traced zero-T AT line (2026-12-22).

Reads data/processed/E1_quadrature_convergence/
    2026-12-22_zt_fine_grid/zerot_at_grid.csv
    2026-12-22_zt_at_line/zt_at_line.csv (original fine-grid overlay only)
    2026-12-27_zt_at_line_delta15/{zt_at_line.csv,zt_at_line_profile.csv,run.json}
Writes figure/E1_quadrature_convergence/
    fig16_zt_fine_phase_E1.{pdf,png}
    fig17_zt_at_line_traced_E1.{pdf,png}

Usage:
    python scripts/e1_plot_zt_fine.py
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3]                      # studies/
DATA = ROOT / "data" / "processed" / "E1_quadrature_convergence"
FIG = ROOT / "figure" / "E1_quadrature_convergence"
GRID_CSV = DATA / "2026-12-22_zt_fine_grid" / "zerot_at_grid.csv"
LINE_CSV = DATA / "2026-12-22_zt_at_line" / "zt_at_line.csv"
EXTENDED_LINE = DATA / "2026-12-27_zt_at_line_delta15"

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "font.size": 12.3, "axes.titlesize": 13.2,
                     "axes.labelsize": 13.2,
                     "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
                     "legend.fontsize": 11.5, "savefig.dpi": 170})


def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def fnum(x, default=math.nan):
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG / (name + '.pdf')}")


def fig16():
    rows = read_csv(GRID_CSV)
    if not rows:
        print("fig16: grid data missing, skip")
        return
    lines = read_csv(LINE_CSV)
    alphas = sorted({fnum(r["alpha"]) for r in rows})
    dFs = sorted({fnum(r["dF"]) for r in rows})
    Ds = sorted({fnum(r["Delta"]) for r in rows})
    fillcmap = ListedColormap(["#b2182b", "#2166ac"])
    fillnorm = BoundaryNorm([-1.5, 0.0, 1.5], 2)
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.0), sharex=True, sharey=True)
    for k, a in enumerate(alphas):
        ax = axes.ravel()[k]
        Z = np.full((len(Ds), len(dFs)), np.nan)
        nc = np.zeros((len(Ds), len(dFs)), bool)
        for r in rows:
            if abs(fnum(r["alpha"]) - a) > 1e-9:
                continue
            iD = int(np.argmin(np.abs(np.array(Ds) - fnum(r["Delta"]))))
            iF = int(np.argmin(np.abs(np.array(dFs) - fnum(r["dF"]))))
            v = fnum(r["lamAT0"])
            if r.get("AT_status") == "ok" and math.isfinite(v):
                Z[iD, iF] = v
            else:
                nc[iD, iF] = True
        ax.pcolormesh(dFs, Ds, np.ma.masked_invalid(np.sign(Z)), cmap=fillcmap,
                      norm=fillnorm, shading="nearest", alpha=0.85)
        ax.set_facecolor("0.82")
        for iD, iF in np.argwhere(nc):
            ax.plot(dFs[iF], Ds[iD], "s", ms=3.2, mfc="0.85", mec="0.25", mew=0.4,
                    zorder=3)
        # lambda0 = 0 contour (where the fine grid resolves one)
        try:
            ax.contour(dFs, Ds, Z, levels=[0.0], colors="k", linewidths=1.0,
                       zorder=4)
        except Exception:
            pass
        # traced AT line overlay
        for r in lines:
            if abs(fnum(r["alpha"]) - a) > 1e-9:
                continue
            if r["status"] == "crossed" and math.isfinite(fnum(r["delta_AT0"])):
                ax.plot(fnum(r["dF"]), fnum(r["delta_AT0"]), "o", ms=4.5,
                        mfc="none", mec="#00b050", mew=1.6, zorder=6)
        ax.set_xlim(0, 4.5); ax.set_ylim(0.40, 1.50)
        ax.set_title(rf"$\alpha={a:g}$")
        if k >= 3:
            ax.set_xlabel(r"$d_{\rm F}$")
        if k % 3 == 0:
            ax.set_ylabel(r"$\Delta$")
    handles = [
        Patch(facecolor="#2166ac", label=r"$\lambda_{\rm AT}^0>0$ (stable)"),
        Patch(facecolor="#b2182b", label=r"$\lambda_{\rm AT}^0<0$ (replicon-unstable)"),
        Patch(facecolor="0.82", edgecolor="0.25", label="saddle not converged"),
        Line2D([], [], color="k", lw=1.0, label=r"$\lambda_{\rm AT}^0=0$ contour"),
        Line2D([], [], marker="o", ls="none", mfc="none", mec="#00b050", ms=4.5,
               label=r"traced $\Delta_{\rm AT}^0(d_{\rm F})$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.01), fontsize=6.8)
    fig.suptitle(r"Fine zero-temperature AT phase diagram at $\tau=0.25$ "
                 r"($\Delta$ step $0.05$, $d_{\rm F}$ step $0.25$, frozen Sobol $1024$)",
                 y=0.985)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.17, wspace=0.07,
                        hspace=0.12)
    save(fig, "fig16_zt_fine_phase_E1")


def fig17():
    meta = json.loads((EXTENDED_LINE / "run.json").read_text())
    lower, upper = meta["delta_window"]
    rows = read_csv(EXTENDED_LINE / "zt_at_line.csv")
    if len(rows) != meta["n_lines"]:
        raise ValueError("Incomplete Figure 6 data")
    last_ok = {}
    for r in read_csv(EXTENDED_LINE / "zt_at_line_profile.csv"):
        if r["status"] == "ok" and math.isfinite(fnum(r["lamAT0"])):
            key = float(r["alpha"]), float(r["dF"])
            last_ok[key] = max(last_ok.get(key, -math.inf), float(r["Delta"]))

    alphas, margins = meta["alphas"], meta["dF"]
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.6), sharex=True, sharey=True)
    for k, a in enumerate(alphas):
        ax = axes.ravel()[k]
        sub = sorted([r for r in rows if abs(fnum(r["alpha"]) - a) < 1e-9],
                     key=lambda r: fnum(r["dF"]))
        fs = np.array([fnum(r["dF"]) for r in sub])
        if fs.tolist() != margins:
            raise ValueError(f"Missing or repeated margin for alpha={a}")
        # Only crossings enter the polyline. NaNs break it at unresolved margins.
        dAT = np.full(len(fs), np.nan)
        cap = np.zeros(len(fs), bool)
        incomplete = np.full(len(fs), np.nan)
        ambiguous = np.full(len(fs), np.nan)
        for i, r in enumerate(sub):
            if r["status"] == "crossed":
                dAT[i] = float(r["delta_AT0"])
                if not lower <= dAT[i] <= upper:
                    raise ValueError(f"AT crossing outside scan window at {(a, fs[i])}")
            elif r["status"] == "no_crossing_in_window":
                if last_ok[a, fs[i]] != upper:
                    raise ValueError(f"Scan did not reach the upper bound at {(a, fs[i])}")
                cap[i] = True
            elif r["status"] == "no_crossing_before_nonconvergence":
                incomplete[i] = last_ok[a, fs[i]]
            elif r["status"] == "unresolved_bracket":
                # Show the location of the sign ambiguity, never a fitted zero.
                ambiguous[i] = (float(r["delta_lo"]) + float(r["delta_hi"])) / 2
            else:
                raise ValueError(f"Unknown scan status: {r['status']}")

        ax.plot(fs, dAT, "-", color="k", lw=1.3, zorder=2)
        for i in np.flatnonzero(np.abs(np.diff(dAT)) > 0.1):
            ax.plot(fs[i:i + 2], dAT[i:i + 2], color="#d62728", lw=2, zorder=3)
        ax.plot(fs, dAT, "ko", ms=4.5, zorder=4, clip_on=False)
        ax.plot(fs[cap], np.full(cap.sum(), upper), "^", color="#08519c",
                ms=7, mec="white", mew=0.5, zorder=5, clip_on=False)
        ax.plot(fs, incomplete, "x", color="#626262", ms=7, mew=1.6, zorder=4,
                clip_on=False)
        ax.plot(fs, ambiguous, "D", color="#b55b04", mfc="white", ms=6,
                mew=1.5, zorder=4, clip_on=False)
        ax.set_xlim(0, 4.5)
        ax.set_ylim(0.55, upper)
        ax.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4, upper])
        # Keep the frame from looking like a line through the scan-limit markers.
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(fs, minor=True)
        ax.grid(axis="y", color="0.89", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(rf"$\alpha={a:g}$")
        if k >= 3:
            ax.set_xlabel(r"$d_{\rm F}$")
        if k % 3 == 0:
            ax.set_ylabel(r"$\Delta$")
    handles = [
        Line2D([], [], color="k", marker="o", ms=4.5, lw=1.3,
               label=r"AT crossing $\Delta_{\rm AT}^0(d_{\rm F})$"),
        Line2D([], [], color="#d62728", lw=2,
               label=r"Adjacent crossings differ by $>0.1$"),
        Line2D([], [], marker="^", ls="none", color="#08519c", ms=7,
               label=rf"No crossing detected up to $\Delta={upper:.1f}$"),
        Line2D([], [], marker="x", ls="none", color="#626262", ms=7, mew=1.6,
               label=r"Last converged $\Delta$ (incomplete scan)"),
        Line2D([], [], marker="D", ls="none", color="#b55b04", mfc="white",
               ms=6, mew=1.5, label="Branch-dependent sign change"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               columnspacing=1.4, bbox_to_anchor=(0.5, 0.0), fontsize=11.5)
    fig.suptitle(r"Traced zero-temperature AT line $\Delta_{\rm AT}^0(d_{\rm F})$ "
                 r"($\Delta$-continuation + bisection)", y=0.985, fontsize=13.2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.89, bottom=0.21, wspace=0.09,
                        hspace=0.24)
    save(fig, "fig17_zt_at_line_traced_E1")


def fig18():
    """Grid-derived zero-T AT line (lambda0 = 0 crossing per (alpha,dF), cold grid)."""
    rows = read_csv(DATA / "2026-12-22_zt_fine_grid" / "grid_at_line.csv")
    if not rows:
        print("fig18: grid_at_line.csv missing, skip")
        return
    alphas = sorted({fnum(r["alpha"]) for r in rows})
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 5.8), sharex=True, sharey=True)
    for k, a in enumerate(alphas):
        ax = axes.ravel()[k]
        sub = sorted([r for r in rows if abs(fnum(r["alpha"]) - a) < 1e-9],
                     key=lambda r: fnum(r["dF"]))
        fs = np.array([fnum(r["dF"]) for r in sub])
        dAT = np.array([fnum(r["dAT"]) for r in sub])
        crossed = dAT > 0
        # fragmented crossings (isolated negatives) vs no-crossing
        for i, r in enumerate(sub):
            if r["status"] == "crossed":
                ax.plot(fs[i], dAT[i], "o", ms=5, mfc="none", mec="#b2182b", mew=1.4,
                        zorder=4)
        if crossed.any():
            ax.plot(fs[crossed], dAT[crossed], "--", color="#b2182b", lw=0.8, zorder=3)
        nc = [i for i, r in enumerate(sub) if r["status"] == "no_crossing"]
        if nc:
            ax.plot(fs[nc], np.full(len(nc), 1.0), "^", ms=4, color="#08519c", zorder=4,
                    label="no crossing ($\\lambda_{\\rm AT}^0>0$ up to $\\Delta=1.0$)")
        ax.set_xlim(0, 4.5); ax.set_ylim(0.55, 1.52)
        ax.set_title(rf"$\alpha={a:g}$")
        if k >= 3:
            ax.set_xlabel(r"$d_{\rm F}$")
        if k % 3 == 0:
            ax.set_ylabel(r"$\Delta$")
    handles = [
        Line2D([], [], marker="o", ls="none", mfc="none", mec="#b2182b", ms=5,
               label=r"$\lambda_{\rm AT}^0=0$ crossing (cold multistart grid)"),
        Line2D([], [], marker="^", ls="none", color="#08519c", ms=4,
               label=r"no crossing up to $\Delta=1.0$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.01), fontsize=7)
    fig.suptitle(r"Zero-T AT line from the fine grid (cold multistart): the scattered "
                 r"crossings for $\alpha=0.6,0.9,1.2,1.5$ are branch-hopping artifacts",
                 y=0.985)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.16, wspace=0.07,
                        hspace=0.12)
    save(fig, "fig18_zt_at_line_grid_E1")


if __name__ == "__main__":
    fig16()
    fig17()
    fig18()
