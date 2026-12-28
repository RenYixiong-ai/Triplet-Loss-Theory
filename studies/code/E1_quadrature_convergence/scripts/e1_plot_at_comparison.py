"""Compare reported first AT crossings in the Fig. 11 and Fig. 17 scans.

Run with python scripts/e1_plot_at_comparison.py from E1_quadrature_convergence.
No saddle is re-solved. A scan limit is never used as a crossing.
"""
import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MultipleLocator

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]
DATA = ROOT / "data" / "processed" / PACKAGE.name
sys.path.insert(0, str(PACKAGE.parent / "common"))
import response_style

FT, ZT = "#146298", "#C94E14"
INK = "#202E3D"
MISS = "no_crossing_in_window"
STOP = "no_crossing_before_nonconvergence"
AMB = "unresolved_bracket"
FINITE = dict(color=FT, ls="-", lw=1.6, marker="s", ms=6.5,
              markerfacecolor="white", markeredgewidth=1.45)
ZERO = dict(color=ZT, ls=(0, (4, 2)), lw=1.65, marker="o", ms=5.2,
            markerfacecolor=ZT, markeredgecolor="white", markeredgewidth=0.65)
TRI = dict(marker="^", ms=5.7, ls="none", markeredgewidth=0)
LAST = dict(marker="x", color="#444E5C", ms=7.2, mew=1.65, ls="none")
DIAMOND = dict(marker="D", color="#743F81", mfc="white", ms=6.6,
               mew=1.55, ls="none")
SHADES = ("#C7E3F0", "#FEF6E4", "#F3BFA8", "#CFD2D9")


def rows(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)


def key(row):
    return float(row["alpha"]), float(row["dF"])


def load(cfg):
    f, z = (DATA / cfg[name] for name in ("finite", "zero"))
    fm, zm = (json.loads((folder / "run.json").read_text()) for folder in (f, z))
    for field in ("alphas", "dF"):
        if fm[field] != zm[field]:
            raise ValueError(f"Mismatched {field} grid")
    if fm["model"] != dict(zm["model"], beta=20.) or fm["delta_window"][1] != zm["delta_window"][1]:
        raise ValueError("Model parameters or scan limits differ")
    alphas, margins = fm["alphas"], np.array(fm["dF"])
    cap = fm["delta_window"][1]
    last = {}
    for r in rows(z / "zt_at_line_profile.csv"):
        if r["status"] == "ok" and math.isfinite(float(r["lamAT0"])):
            last[key(r)] = max(last.get(key(r), -math.inf), float(r["Delta"]))

    def trace(meta, path, value, low, high):
        table = list(rows(path))
        index = {key(r): r for r in table}
        if len(index) != len(table) or set(index) != {(a, x) for a in alphas for x in margins}:
            raise ValueError(f"Missing or duplicate sample in {path}")
        if Counter(r["status"] for r in table) != meta["status_counts"]:
            raise ValueError(f"Inconsistent scan summary for {path}")
        cross = np.full((len(alphas), len(margins)), np.nan)
        missed = np.zeros_like(cross, dtype=bool)
        stopped, ambiguous = np.full_like(cross, np.nan), np.full_like(cross, np.nan)
        for i, a in enumerate(alphas):
            for j, x in enumerate(margins):
                r = index[a, x]
                status = r["status"]
                v = float(r[value])
                if status == "crossed":
                    if not (meta["delta_window"][0] <= v <= cap and float(r[low]) > 0 >= float(r[high])):
                        raise ValueError(f"Invalid crossing in {path} at {(a, x)}")
                    cross[i, j] = v
                elif math.isfinite(v):
                    raise ValueError(f"Unexpected value for {status} at {(a, x)}")
                elif status == MISS:
                    if meta is zm and last[a, x] != cap:
                        raise ValueError(f"Missing upper endpoint at {(a, x)}")
                    missed[i, j] = True
                elif meta is zm and status == STOP and last[a, x] < cap:
                    stopped[i, j] = last[a, x]
                elif meta is zm and status == AMB:
                    ambiguous[i, j] = (float(r["delta_lo"]) + float(r["delta_hi"])) / 2
                else:
                    raise ValueError(f"Unexpected scan status {status} at {(a, x)}")
        return cross, missed, stopped, ambiguous

    ft, fmiss, _, _ = trace(fm, f / "at_line.csv", "delta_AT", "lam_below", "lam_above")
    zt, zmiss, stop, amb = trace(zm, z / "zt_at_line.csv", "delta_AT0", "lam_lo", "lam_hi")
    print("Crossings by alpha, finite / zero:", np.isfinite(ft).sum(1), np.isfinite(zt).sum(1))
    print("Matched crossings:", np.isfinite(ft + zt).sum())
    return alphas, margins, cap, ft, zt, fmiss, zmiss, stop, amb, zm["delta_window"][0]


def shade_columns(ax, x, lower, cap, ft, zt, stop, amb):
    """Count reported first crossings up to Delta, independently at each margin.

    A first crossing alone says nothing about the sign at larger Delta.
    Above an unresolved bracket or a truncated scan, the count is unknown.
    """
    edges = np.r_[x[0] - .25, (x[1:] + x[:-1]) / 2, x[-1] + .25]
    for j, (left, right) in enumerate(zip(edges, edges[1:])):
        end = min(v for v in (cap, stop[j], amb[j]) if np.isfinite(v))
        cuts = [lower] + sorted(v for v in (ft[j], zt[j]) if lower <= v < end) + [end]
        for count, (a, b) in enumerate(zip(cuts, cuts[1:])):
            ax.add_patch(Rectangle((left, a), right-left, b-a, fc=SHADES[count], ec="none"))
        if end < cap:
            ax.add_patch(Rectangle((left, end), right-left, cap-end, fc=SHADES[3], ec="none"))
    ax.vlines(edges[1:-1], lower, cap, colors="white", lw=.55, zorder=1.4)


def make_figure(data, shaded=False):
    alphas, x, cap, ft, zt, fmiss, zmiss, stop, amb, lower = data
    response_style.apply()
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    fig, axes = plt.subplots(2, 3, figsize=(response_style.FIG_WIDTH, 7.05 if shaded else 6.45),
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=.064, right=.987, bottom=.206 if shaded else .16, top=.845,
                        wspace=.108, hspace=.43)
    for i, (a, ax) in enumerate(zip(alphas, axes.flat)):
        ax.set_xlim(x[0] - .25, x[-1] + .25)
        if shaded:
            ax.set_ylim(lower, cap + .035)
            ax.set_yticks([.3, .6, .9, 1.2, cap])
            ax.grid(color="white", lw=.65)
            ax.set_axisbelow("line")
            shade_columns(ax, x, lower, cap, ft[i], zt[i], stop[i], amb[i])
        else:
            ax.set_ylim(.55, cap + .035)
            ax.set_yticks([.6, .8, 1., 1.2, 1.4, cap])
        ax.set_xticks([0, 1, 2, 3, 4, 4.5], ["0", "1", "2", "3", "4", "4.5"])
        ax.xaxis.set_minor_locator(MultipleLocator(.5))
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(axis="both", length=3, pad=3)
        ax.tick_params(axis="x", which="minor", length=2)
        ax.text(.005, 1.17, f"({chr(97+i)})", transform=ax.transAxes,
                fontsize=12.5, fontweight="bold", va="center")
        ax.text(.5, 1.17, rf"$\alpha={a:g}$", transform=ax.transAxes,
                ha="center", va="center", fontsize=14)
        if i % 3 == 0:
            ax.set_ylabel(r"$\Delta$")
        if i >= 3:
            ax.set_xlabel(r"$d_{\rm F}$", labelpad=1)

        # The strip has no numerical ordinate. Paired triangles straddle one
        # margin so that both temperature results remain visible at the cap.
        both = fmiss[i] & zmiss[i]
        for mask, color, shift in ((fmiss[i], FT, -.09), (zmiss[i], ZT, .09)):
            xx = (x + shift * both)[mask]
            ax.plot(xx, np.full(len(xx), 1.045), transform=ax.get_xaxis_transform(),
                    color=color, clip_on=False, **TRI)
        # NaNs break the curves at every margin without a reported crossing.
        # A small filled disc remains visible within the larger open square.
        ax.plot(x, ft[i], **FINITE, zorder=3)
        ax.plot(x, zt[i], **ZERO, zorder=4)
        ax.plot(x, stop[i], **LAST, zorder=5,
                path_effects=[patheffects.withStroke(linewidth=3.2, foreground="white")])
        ax.plot(x, amb[i], **DIAMOND, zorder=5)
        if not np.isfinite([ft[i], zt[i]]).any():
            ax.text(.5, .49, "No crossing detected\nat either temperature",
                    ha="center", va="center", color="#536579", fontsize=12.2,
                    transform=ax.transAxes,
                    bbox=dict(fc=SHADES[0] if shaded else "white", ec="none", pad=3))

    fig.legend([Line2D([], [], **s) for s in (FINITE, ZERO)],
               [r"Finite-temperature AT line  ($\beta=20$)",
                r"Zero-temperature AT line  ($\beta\to\infty$)"],
               loc="upper center", bbox_to_anchor=(.521, 1.002), ncol=2, fontsize=13,
               columnspacing=3.2, handlelength=2.6, handletextpad=.65)
    triangles = tuple(Line2D([], [], color=c, **TRI) for c in (FT, ZT))
    fig.legend([triangles, Line2D([], [], **LAST), Line2D([], [], **DIAMOND)],
               [rf"No crossing detected up to $\Delta={cap:.1f}$",
                r"Last converged $\Delta$ ($T=0$)", r"Branch-dependent sign ($T=0$)"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=.04)},
               bbox_to_anchor=(.52, .062 if shaded else .003), loc="lower center", ncol=3,
               columnspacing=1.65, handlelength=1.35, handletextpad=.35)
    if shaded:
        swatches = [Patch(facecolor=c, edgecolor="#A5A9AD", lw=.45) for c in SHADES]
        fig.legend([Line2D([], [], ls="none"), *swatches],
                   [r"Scans with an AT crossing by $\Delta$", "Neither", "One", "Both", "Unresolved"],
                   bbox_to_anchor=(.505, .004), loc="lower center", ncol=5,
                   columnspacing=1.7, handlelength=1.45, handletextpad=.45)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=PACKAGE / "config" / "at_comparison_20261228.json")
    cfg = json.loads(parser.parse_args().config.read_text())
    out = ROOT / "figure" / PACKAGE.name / cfg["output"]
    out.mkdir(exist_ok=True, parents=True)
    data = load(cfg)
    for shaded in (False, True):
        fig = make_figure(data, shaded)
        name = cfg["name"] + ("_map" if shaded else "")
        for suffix in ("pdf", "png"):
            dest = out / f"{name}.{suffix}"
            fig.savefig(dest, dpi=cfg["dpi"])
            print(dest)
        plt.close(fig)


if __name__ == "__main__":
    main()
