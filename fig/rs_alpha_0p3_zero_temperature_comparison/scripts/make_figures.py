"""make_figures.py -- Figure A (2x3 replication + cross-sections) and Figure B (signed differences).

Reads only saved data, so both figures can be regenerated without re-solving:
    data/comparison.csv      per-coordinate zero-T and beta=20 values
    data/reference_index.csv exact finite-T reference rows (source of truth)
    data/zeroT_scan.csv      raw zero-T records (status / failure masking)
    config/config.json       grid, thresholds, cross sections

Outputs (vector PDF + PNG):
    output/figA_zeroT_geometry.pdf / .png
    output/figB_difference.pdf / .png

Rules implemented (PLAN Sec. 6, AGENTS.md figure requirements)
  * coarse-grid heat maps are drawn as explicit cells -- no smoothing, no
    interpolation, failed/absent cells are masked grey and never filled;
  * the accuracy colour scale is fixed to [0.5, 1]; the two distance panels share
    one scale, and that scale is also used on the common finite-T grid;
  * cross sections use the ORIGINAL layout: same Delta order and colours, zero-T
    solid lines with filled markers, beta=20 dashed lines with open markers,
    common coordinates only;
  * panel tags (a)-(f) are placed identically in every panel;
  * Figure B uses diverging colour maps centred on zero and marks failed,
    invalid and branch-ambiguous points with distinct symbols.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common                                                     # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", common.P("tmp", "matplotlib"))
import matplotlib                                                 # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                # noqa: E402
from matplotlib import colors as mcolors                          # noqa: E402
from matplotlib.lines import Line2D                               # noqa: E402

CS_COLORS = ["#d62728", "#1f77b4", "#2ca02c"]
ACC_CMAP = "viridis"
DIST_CMAP = "viridis"
DIFF_CMAPS = ["RdBu_r", "PuOr_r", "BrBG"]
CONTOUR_COLOR = "#d62728"
FT_CONTOUR_COLOR = "#111111"
REF_COLOR = "0.20"
BOUND_COLOR = "0.45"
DF_BOUND = 4.0
ACC_LO, ACC_HI = 0.5, 1.0
ACC_THR = 0.9


def load_comparison():
    meta, hdr, rows = common.read_csv(common.P("data", "comparison.csv"))
    idx = {k: i for i, k in enumerate(hdr)}
    out = []
    for r in rows:
        d = {}
        for k, i in idx.items():
            if k in ("class", "zeroT_status", "branch_review"):
                d[k] = r[i]
            else:
                try:
                    d[k] = float(r[i])
                except ValueError:
                    d[k] = np.nan
        out.append(d)
    return meta, out


def grid_of(rows, key):
    dF = sorted(set(round(r["dF"], 6) for r in rows))
    Dl = sorted(set(round(r["Delta"], 6) for r in rows))
    Z = np.full((len(Dl), len(dF)), np.nan)
    for r in rows:
        i = Dl.index(round(r["Delta"], 6))
        j = dF.index(round(r["dF"], 6))
        Z[i, j] = r.get(key, np.nan)
    return np.array(Dl), np.array(dF), Z


def edges(v):
    v = np.asarray(v, dtype=float)
    m = 0.5 * (v[1:] + v[:-1])
    return np.concatenate([[v[0] - (m[0] - v[0])], m, [v[-1] + (v[-1] - m[-1])]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-prefix", default=None)
    args = ap.parse_args()
    cfg = json.load(open(common.within_root(common.P("config", "config.json")),
                         "r", encoding="utf-8"))
    xsec = cfg["comparison"]["cross_sections"]

    meta, rows = load_comparison()
    Dl, dFv, Z_zt_acc = grid_of(rows, "zt_Acc")
    _, _, Z_ref_acc = grid_of(rows, "ref_Acc")
    _, _, Z_zt_dm2 = grid_of(rows, "zt_Dm2")
    _, _, Z_ref_dm2 = grid_of(rows, "ref_Dm2")
    _, _, Z_zt_dp2 = grid_of(rows, "zt_Dp2")
    _, _, Z_ref_dp2 = grid_of(rows, "ref_Dp2")
    _, _, Z_cls = grid_of(rows, "zt_nfail")          # NaN where the row exists
    for r in rows:
        i = list(Dl).index(round(r["Delta"], 6))
        j = list(dFv).index(round(r["dF"], 6))
        Z_cls[i, j] = 0.0 if r["class"] == "compared" else (
            1.0 if r["class"] == "branch_ambiguous" else 2.0)

    xedge, yedge = edges(dFv), edges(Dl)

    # shared colour limits -------------------------------------------------
    dmax = np.nanmax([np.nanmax(np.abs(Z_zt_dm2)), np.nanmax(np.abs(Z_zt_dp2)),
                      np.nanmax(np.abs(Z_ref_dm2)), np.nanmax(np.abs(Z_ref_dp2))])
    dvmax = float(np.ceil(dmax * 10.0) / 10.0) if np.isfinite(dmax) else 2.0

    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "dejavuserif",
        "font.size": 8.5, "axes.labelsize": 9.5, "axes.titlesize": 10,
        "legend.fontsize": 7.0, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "savefig.bbox": "tight", "figure.dpi": 120,
    })

    # =====================================================================
    # Figure A
    # =====================================================================
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.6), constrained_layout=True)

    def panel_tag(ax, tag):
        ax.text(0.015, 0.985, tag, transform=ax.transAxes, ha="left", va="top",
                fontsize=10, fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                          alpha=0.75))

    def style_heat(ax):
        ax.set_xlim(dFv[0] - 0.25, dFv[-1] + 0.25)
        ax.set_ylim(Dl[0] - 0.1, Dl[-1] + 0.1)
        ax.set_xlabel(r"$d_{\rm F}$")
        ax.set_ylabel(r"$\Delta$")
        ax.tick_params(length=2.5)
        for c, col in zip(xsec, CS_COLORS):
            ax.axhline(c, color=col, lw=0.7, ls="--", alpha=0.85, zorder=4)
        ax.axvline(DF_BOUND, color=BOUND_COLOR, lw=0.7, ls=":", alpha=0.9, zorder=4)

    def heat(ax, Z, vmin, vmax, cmap, clabel, ticks=None):
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("0.82")
        Zm = np.ma.masked_invalid(Z)
        im = ax.pcolormesh(xedge, yedge, Zm, cmap=cm,
                           norm=mcolors.Normalize(vmin=vmin, vmax=vmax),
                           edgecolors="white", linewidth=0.25, rasterized=True)
        style_heat(ax)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label(clabel)
        cb.ax.tick_params(labelsize=7.5)
        if ticks is not None:
            cb.set_ticks(ticks)
        return im

    # (a) accuracy ------------------------------------------------------
    ax = axes[0, 0]
    heat(ax, Z_zt_acc, ACC_LO, ACC_HI, ACC_CMAP, "Accuracy",
         ticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    n_zt_seg = 0
    for Zc, col, ls, lw in ((Z_zt_acc, CONTOUR_COLOR, "-", 1.2),
                            (Z_ref_acc, FT_CONTOUR_COLOR, "--", 1.0)):
        if not np.any(np.isfinite(Zc)):
            continue
        CS = ax.contour(dFv, Dl, np.ma.masked_invalid(Zc), levels=[ACC_THR],
                        colors=col, linewidths=lw, linestyles=ls, zorder=5)
        if col == CONTOUR_COLOR:
            n_zt_seg = sum(len(s) for s in CS.allsegs[0])
    ax.text(0.985, 0.03, r"$\mathrm{Acc}=0.9$: zero-$T$ (solid), $\beta=20$ (dashed)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
            color="0.15", bbox=dict(boxstyle="round,pad=0.18", fc="white",
                                    ec="0.8", alpha=0.85))
    panel_tag(ax, "(a)")

    # (b), (c) distances ------------------------------------------------
    ax = axes[0, 1]
    heat(ax, Z_zt_dm2, 0.0, dvmax, DIST_CMAP, r"$D_-^2$")
    panel_tag(ax, "(b)")
    ax = axes[0, 2]
    heat(ax, Z_zt_dp2, 0.0, dvmax, DIST_CMAP, r"$D_+^2$")
    panel_tag(ax, "(c)")

    # (d)-(f) cross sections -------------------------------------------
    def section(ax, key_zt, key_ref, ylabel, tag, thrline=False):
        for c in xsec:
            i = int(np.argmin([abs(d - c) for d in Dl]))
            dd = Dl[i]
            sub = sorted([r for r in rows if abs(r["Delta"] - dd) < 1e-9],
                         key=lambda r: r["dF"])
            x = np.array([r["dF"] for r in sub])
            zt = np.array([r[key_zt] for r in sub])
            rf = np.array([r[key_ref] for r in sub])
            col = CS_COLORS[list(xsec).index(c)]
            ax.plot(x, zt, color=col, lw=1.4, ls="-", zorder=3,
                    label=r"zero-$T$, $\Delta=%.1f$" % dd)
            ax.plot(x, zt, color=col, marker="o", ms=3.0, ls="none", zorder=4)
            ax.plot(x, rf, color=col, lw=1.2, ls="--", alpha=0.95, zorder=2)
            ax.plot(x, rf, color=col, marker="o", ms=3.0, mfc="none", ls="none",
                    zorder=4)
            bad = ~np.isfinite(zt)
            if np.any(bad):
                ax.plot(x[bad], np.full(bad.sum(), np.nan), "x", color=col, ms=4)
        ax.axvline(DF_BOUND, color=BOUND_COLOR, lw=0.7, ls=":", alpha=0.9)
        ax.set_xlim(dFv[0] - 0.1, dFv[-1] + 0.1)
        ax.set_xlabel(r"$d_{\rm F}$")
        ax.set_ylabel(ylabel)
        ax.tick_params(length=2.5)
        if thrline:
            ax.axhline(ACC_THR, color=REF_COLOR, lw=1.0, ls="-", alpha=0.9)
            ax.text(dFv[0] + 0.05, ACC_THR + 0.006, "Acc = 0.9", color=REF_COLOR,
                    fontsize=7, va="bottom", ha="left")
            ax.set_ylim(0.45, 1.03)
        panel_tag(ax, tag)

    ax = axes[1, 0]
    section(ax, "zt_Acc", "ref_Acc", "Accuracy", "(d)", thrline=True)
    h = [Line2D([], [], color="0.25", lw=1.4, ls="-", marker="o", ms=3),
         Line2D([], [], color="0.25", lw=1.2, ls="--", marker="o", ms=3, mfc="none")]
    ax.legend(h, [r"zero-$T$ ($\beta=\infty$)", r"$\beta=20$"],
              loc="lower right", frameon=False, handlelength=2.0)
    ax = axes[1, 1]
    section(ax, "zt_Dm2", "ref_Dm2", r"$D_-^2$", "(e)")
    ax = axes[1, 2]
    section(ax, "zt_Dp2", "ref_Dp2", r"$D_+^2$", "(f)")

    fig.suptitle(r"Zero-temperature RS ($\alpha=0.3$, $m=1$, $\lambda=0.8$, "
                 r"$\tau=0.25$) on a $6\times10$ grid, compared with $\beta=20$",
                 fontsize=10)
    out_a = args.out_prefix or common.P("output", "figA_zeroT_geometry")
    out_a = common.assert_inside(out_a)
    fig.savefig(out_a + ".pdf")
    fig.savefig(out_a + ".png", dpi=300)
    print("saved %s.pdf/.png  (dvmax=%.2f, zero-T contour segments=%d)"
          % (out_a, dvmax, n_zt_seg))
    plt.close(fig)

    # =====================================================================
    # Figure B -- signed differences
    # =====================================================================
    fig2, axes2 = plt.subplots(1, 3, figsize=(11.8, 3.5), constrained_layout=True)
    specs = [("dAcc_pp", r"$\Delta$Acc  [percentage points]", "(a)", DIFF_CMAPS[0]),
             ("dDm2", r"$\Delta D_{-}^{\,2}$", "(b)", DIFF_CMAPS[1]),
             ("dDp2", r"$\Delta D_{+}^{\,2}$", "(c)", DIFF_CMAPS[2])]
    for ax, (key, lab, tag, cmap) in zip(axes2, specs):
        _, _, Z = grid_of(rows, key)
        lim = np.nanmax(np.abs(Z)) if np.any(np.isfinite(Z)) else 1.0
        lim = float(np.ceil(lim * 100.0) / 100.0) if np.isfinite(lim) and lim > 0 else 1.0
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("0.82")
        im = ax.pcolormesh(xedge, yedge, np.ma.masked_invalid(Z), cmap=cm,
                           norm=mcolors.Normalize(vmin=-lim, vmax=lim),
                           edgecolors="white", linewidth=0.25, rasterized=True)
        style_heat(ax)
        cb = fig2.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label(lab)
        cb.ax.tick_params(labelsize=7.5)
        # mark non-comparable cells explicitly
        for r in rows:
            i = list(Dl).index(round(r["Delta"], 6))
            j = list(dFv).index(round(r["dF"], 6))
            cx = 0.5 * (xedge[j] + xedge[j + 1])
            cy = 0.5 * (yedge[i] + yedge[i + 1])
            if r["class"] == "branch_ambiguous":
                ax.plot(cx, cy, marker="s", ms=5, mfc="none", mec="black", mew=0.8,
                        zorder=5)
            elif r["class"] == "not_comparable":
                ax.plot(cx, cy, marker="x", ms=5, color="black", mew=1.0, zorder=5)
        ax.text(0.015, 0.985, tag, transform=ax.transAxes, ha="left", va="top",
                fontsize=10, fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    hb = [Line2D([], [], color="black", marker="s", ms=5, mfc="none", mec="black",
                  ls="none"),
          Line2D([], [], color="black", marker="x", ms=5, ls="none")]
    fig2.legend(hb, ["branch ambiguous (excluded from the difference statistics)",
                     "not comparable (one side missing or failed)"],
                loc="lower center", ncol=2, frameon=False, fontsize=7.5,
                bbox_to_anchor=(0.5, -0.05))
    fig2.suptitle(r"Signed differences (zero-$T$ minus $\beta=20$) on the common "
                  r"$6\times10$ grid", fontsize=10)
    out_b = common.assert_inside(common.P("output", "figB_difference"))
    fig2.savefig(out_b + ".pdf")
    fig2.savefig(out_b + ".png", dpi=300)
    print("saved %s.pdf/.png" % out_b)
    plt.close(fig2)

    # audit record -------------------------------------------------------
    audit = {
        "created": common.now_iso(), "command": common.command_line(),
        "dvmax_shared_distance_scale": dvmax,
        "acc_colour_range": [ACC_LO, ACC_HI],
        "zeroT_contour_segments": int(n_zt_seg),
        "n_rows": len(rows),
        "n_compared": int(sum(1 for r in rows if r["class"] == "compared")),
        "n_branch_ambiguous": int(sum(1 for r in rows if r["class"] == "branch_ambiguous")),
        "n_not_comparable": int(sum(1 for r in rows if r["class"] == "not_comparable")),
        "cross_sections": list(xsec),
        "outputs": [out_a + ".pdf", out_a + ".png", out_b + ".pdf", out_b + ".png"],
    }
    common.write_json(common.P("output", "figure_audit.json"), audit,
                      dict(script="scripts/make_figures.py",
                           created=common.now_iso()))
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
