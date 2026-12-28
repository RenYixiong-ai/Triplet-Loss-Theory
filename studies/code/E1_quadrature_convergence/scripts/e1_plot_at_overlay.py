"""Overlay a zero-temperature AT trace on the Fig. 11 finite-T map.

Use --config config/at_overlay_delta15_20261228.json for the Fig. 19 data.
Use --config config/at_overlay_clean_20261228.json for the four-item version.
The default configuration reproduces the archived Fig. 17 overlay.
"""
import argparse
import json
import sys
from pathlib import Path

import e1_make_figures as e1
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE.parent / "common"))
import response_style

BLUE, PEACH = "#9ecae1", "#f4a582"
RED, ARROW, GREY = "#A30945", "#08519c", "#404B58"
FOUND = "crossed"
MISS = "no_crossing_in_window"
STOP = "no_crossing_before_nonconvergence"
GUIDE = (0, (3.7, 2.0))
AMB_COLOR = "#633478"


def finite_grid(alphas):
    with np.load(e1.FT6) as grid:
        np.testing.assert_allclose(grid["alphas"], alphas)
        return grid["dF"], grid["Delta"], grid["lamAT"]


def comparison_inputs(path, *, clean=False):
    """Use the exact source files, scan statuses and bracket positions of Fig. 19."""
    from e1_plot_at_comparison import load
    cfg = json.loads(path.read_text())
    a, x, cap, ft, zt, miss_f, miss_z, last, amb, lower = load(cfg)
    if (lower, cap) != (.3, 1.5) or cfg["finite"] != "2026-12-02_at_line_GH9x4_df05":
        raise ValueError("The overlay requires the Fig. 11 background and Fig. 19 scan range")
    grid = None if clean else finite_grid(a)
    return a, x, ft, np.where(miss_f, MISS, FOUND), zt, miss_z, grid, last, amb


def inputs(cfg):
    ft = e1.DATA / cfg["finite"]
    fm = json.loads((ft / "run.json").read_text())
    finite = e1.read_csv(ft / "at_line.csv")
    archived = []
    for tag in cfg["zero"]:
        folder = e1.DATA / tag
        zm = json.loads((folder / "run.json").read_text())
        if (zm["delta_window"] != [.3, 1.] or fm["model"] != dict(zm["model"], beta=20.)
                or zm["node"] != dict(kind="sobol", n=1024, seed=0)):
            raise ValueError(f"Incompatible archived run: {tag}")
        archived.extend(e1.read_csv(folder / "zt_at_line.csv"))
    if fm["order"] != "GH9x4" or fm["delta_window"] != [.1, 1.5]:
        raise ValueError("Expected the Fig. 11 finite-temperature scan")
    alphas, x = fm["alphas"], np.array(fm["dF"])
    keys = {(a, d) for a in alphas for d in x}

    def align(rows, value, permitted, lo, hi):
        table = {(float(r["alpha"]), float(r["dF"])): r for r in rows}
        if set(table) != keys or len(rows) != len(keys):
            raise ValueError(f"Duplicate or missing coordinates for {value}")
        ordered = [table[a, d] for a in alphas for d in x]
        shapes = (len(alphas), len(x))
        status = np.array([r["status"] for r in ordered]).reshape(shapes)
        y = np.array([float(r[value]) for r in ordered]).reshape(shapes)
        if (not set(status.flat) <= permitted
                or not np.array_equal(np.isfinite(y), status == FOUND)
                or np.nanmin(y) < lo or np.nanmax(y) > hi):
            raise ValueError(f"Unexpected classification or crossing for {value}")
        return y, status

    fy, fs = align(finite, "delta_AT", {FOUND, MISS}, *fm["delta_window"])
    zy, zs = align(archived, "delta_AT0", {FOUND, MISS, STOP}, *zm["delta_window"])
    return alphas, x, fy, fs, zy, zs, finite_grid(alphas)


def regions(ax, x, trace):
    """Preserve the finite-temperature colour mask of Fig. 11."""
    delta = np.linspace(.1, 1.5, 200)
    mask = (delta[:, None] < trace[None, :]).astype(float)
    ax.contourf(x, delta, mask, levels=[-.5, .5, 1.5],
                colors=[PEACH, BLUE], zorder=1)


def background(ax, x, values, status, field, last=None):
    # The original trace meets the upper frame at non-detections.
    trace = np.where(status == FOUND, values, 1.5)
    regions(ax, x, trace)
    ax.contour(*field, levels=[0.], colors="0.15", linewidths=.82,
               linestyles=":", zorder=2)
    ax.plot(x, trace, color="black", lw=1.5, zorder=3)
    if last is not None:
        # Three measured crossings approach 1.5. Retain the background line
        # but distinguish its actual samples, including coincident markers.
        ax.plot(x, values, ls="none", marker="s", ms=6.5, mfc="white",
                mec="black", mew=1.15, zorder=3.5, clip_on=False)
    for j in np.flatnonzero(status == MISS):
        d = x[j]
        # Leave space for an incomplete zero-T scan close to the top edge.
        tip = 1.469 if last is None or np.isnan(last[j]) else last[j] - .05
        ax.annotate("", xy=(d, tip), xytext=(d, tip - .114),
                    arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=1.1,
                                    shrinkA=0, shrinkB=0, mutation_scale=10),
                    zorder=4)


def overlay(ax, x, y, status):
    # The archived plot connected all ten vertices, including 1.5 placeholders
    # for missing values. Keep all nine edges but draw those guides distinctly.
    real = status == FOUND
    displayed = np.where(real, y, 1.5)
    for j in range(len(x) - 1):
        measured = real[j] and real[j+1]
        span = slice(j, j+2)
        ax.plot(x[span], displayed[span], color=RED, lw=1.9 if measured else 1.45,
                ls="-" if measured else GUIDE, clip_on=False, zorder=5)
    for code, mark, face, edge, width in (
        (FOUND, "o", RED, "white", .8),
        (MISS, "o", "white", RED, 1.35),
        (STOP, "x", "none", GREY, 1.7),
    ):
        select = status == code
        ax.plot(x[select], displayed[select], ls="none", marker=mark, ms=5.5,
                mfc=face, mec=edge, mew=width, zorder=6, clip_on=False)


def extended_overlay(ax, x, y, missed, last, amb):
    # Only adjacent actual crossings are connected. A cap marker has no
    # numerical AT ordinate, even when the scan reaches the upper endpoint.
    ax.plot(x, y, color=RED, lw=1.9, marker="o", ms=5.7, mec="white",
            mew=.8, zorder=5, clip_on=False)
    ax.plot(x[missed], np.full(missed.sum(), 1.5), ls="none", marker="o",
            mfc="white", mec=RED, mew=1.4, ms=5.7, clip_on=False, zorder=6)
    halo = [patheffects.withStroke(linewidth=3.1, foreground="white")]
    ax.plot(x, last, ls="none", marker="x", color=GREY, mew=1.65, ms=6.6,
            path_effects=halo, zorder=6, clip_on=False)
    ax.plot(x, amb, ls="none", marker="D", mfc="white", mec=AMB_COLOR,
            mew=1.5, ms=6.2, zorder=6, clip_on=False)


def legend(fig, extended=False):
    def line(color, ls="-", **kw):
        return Line2D([], [], color=color, ls=ls, **kw)
    finite = [Patch(fc=BLUE), Patch(fc=PEACH), line("k", lw=1.5),
              line("0.15", ":", lw=1.05), line(ARROW, "none", marker=r"$\uparrow$", ms=11)]
    zero = [line(RED, marker="o", ms=5.5, lw=1.9), line(RED, GUIDE, lw=1.45),
            line(RED, "none", marker="o", mfc="white", ms=5.5, mew=1.35),
            line(GREY, "none", marker="x", ms=5.5, mew=1.7)]
    zlabels = ["AT trace", "Guide only", r"No crossing by $\Delta=1.0$", "Incomplete scan"]
    if extended:
        finite[2] = line("k", lw=1.5, marker="s", ms=6.5, mfc="white", mew=1.15)
        zero = [zero[0], zero[2], zero[3], line(AMB_COLOR, "none", marker="D",
                                              ms=6.2, mfc="white", mew=1.5)]
        zlabels = ["AT trace", "No crossing", r"Last converged $\Delta$", "Branch-dependent sign"]
    for y, heading, handles, labels in [
        (.136, r"Finite temperature  ($\beta=20$)", finite,
         ["Stable", "Unstable", "AT trace", "Grid contour", "No crossing"]),
        (.081, r"Zero temperature  ($\beta\to\infty$)", zero, zlabels),
    ]:
        fig.text(.062, y, heading, fontsize=11.8, va="center")
        fig.legend(handles, labels, loc="center left", mode="expand",
                   bbox_to_anchor=(.285, y, .703, 0), borderaxespad=0,
                   ncol=len(handles), handlelength=1.62, handletextpad=.45,
                   fontsize=11.3, borderpad=0)
    note = (r"Squares and filled circles mark crossings. Arrows and open circles indicate "
            r"no crossing detected up to $\Delta=1.5$."
            if extended else
            r"The zero-temperature scan ended at $\Delta=1.0$. "
            r"Open circles and crosses are placed at $\Delta=1.5$ for display only.")
    fig.text(.522, .02, note,
             ha="center", va="center",
             fontsize=10.9, color=GREY)


def clean_panel(ax, x, ft, zt):
    # Retain Fig. 21's finite-T boundary, including its extensions to the
    # upper frame. Mark only measured crossings, never those extensions.
    valid = np.isfinite(ft)
    trace = np.where(valid, ft, 1.5)
    regions(ax, x, trace)
    finite, = ax.plot(x, trace, color="black", lw=1.5, marker="s", ms=6.5,
                      markevery=np.flatnonzero(valid).tolist(), mfc="white",
                      mew=1.15, zorder=3, clip_on=False)
    zero, = ax.plot(x, zt, color=RED, lw=1.9, marker="o", ms=5.7,
                    mec="white", mew=.8, zorder=5, clip_on=False)
    return finite, zero


def draw(data, *, clean=False):
    alphas, x, fy, fs, zy, zs, grid, *checks = data
    if checks:
        last, amb = checks
    if not clean:
        grid_x, grid_y, field = grid
    response_style.apply()
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.08 if clean else 6.64),
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=.062, right=.985, bottom=.164 if clean else .255, top=.933,
                        hspace=.265, wspace=.104)
    for i, (ax, a) in enumerate(zip(axes.flat, alphas)):
        ax.grid(False)
        ax.set(xlim=(0, 4.5), ylim=(.1, 1.5))
        ax.set_xticks([0, 1, 2, 3, 4, 4.5], ["0", "1", "2", "3", "4", "4.5"])
        ax.set_xticks(x, minor=True)
        ax.set_yticks([.2, .4, .6, .8, 1., 1.2, 1.4, 1.5])
        ax.tick_params(length=3, pad=3, labelsize=10.8)
        ax.set_title(rf"$\alpha={a:g}$", fontsize=14, pad=8)
        ax.set_title(f"({chr(i+97)})", loc="left", fontsize=12, weight="bold", pad=8)
        if i % 3 == 0:
            ax.set_ylabel(r"$\Delta$", labelpad=4)
        if i >= 3:
            ax.set_xlabel(r"$d_{\rm F}$", labelpad=1)
        if clean:
            finite, zero = clean_panel(ax, x, fy[i], zy[i])
            continue
        background(ax, x, fy[i], fs[i], (grid_x, grid_y, field[i]),
                   last[i] if checks else None)
        if checks:
            extended_overlay(ax, x, zy[i], zs[i], last[i], amb[i])
        else:
            overlay(ax, x, zy[i], zs[i])
    if clean:
        fig.legend([Patch(fc=BLUE), Patch(fc=PEACH), finite, zero],
                   ["Stable", "Unstable", r"Finite-temperature AT trace ($\beta=20$)",
                    r"Zero-temperature AT trace ($\beta\to\infty$)"],
                   loc="lower center", bbox_to_anchor=(.52, .008), ncol=4,
                   fontsize=12, handlelength=2., handletextpad=.55, columnspacing=1.65)
    else:
        legend(fig, extended=bool(checks))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=PACKAGE / "config" / "at_overlay_20261228.json")
    config = parser.parse_args().config
    cfg = json.loads(config.read_text())
    out = e1.FIG / cfg["output"]
    out.mkdir(parents=True, exist_ok=True)
    clean = cfg.get("clean", False)
    data = (comparison_inputs(config.parent / cfg["comparison"], clean=clean)
            if "comparison" in cfg else inputs(cfg))
    fig = draw(data, clean=clean)
    for suffix in ("pdf", "png"):
        dest = out / f"{cfg['name']}.{suffix}"
        fig.savefig(dest, dpi=cfg["dpi"])
        print(dest)
    plt.close(fig)


if __name__ == "__main__":
    main()
