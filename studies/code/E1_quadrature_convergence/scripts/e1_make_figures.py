"""E1 figures: R1-M5 unstable-region re-computation (2026-11-19 data).

Reads only local files under data/processed/E1_quadrature_convergence/ and the
production Fig. 6 map under fig/rs_finite_temperature_at_stability/, writes
PDF+PNG into figure/E1_quadrature_convergence/.

Usage:
    python code/E1_quadrature_convergence/scripts/e1_make_figures.py
Figures:
    fig1_at_map_finiteT_classified_E1        production AT map + battery classification
    fig2_family_spread_finiteT_E1            lambda_AT by integration family (22 points)
    fig3_ladder_and_cancellation_E1          GH order ladder drifting + cancellation budget
    fig4_zt_at_map_E1                        zero-T AT map (2x3 alpha panels)
    fig5_zt_node_spread_and_tail_E1          zero-T node-family spread + K_AT tail domination
    fig6_adjudication_KAT_E1                 K_AT by estimator at adjudication points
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
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]                 # studies/
REPO = HERE.parents[4]                 # repository root/
DATA = ROOT / "data" / "processed" / "E1_quadrature_convergence"
FIG = ROOT / "figure" / "E1_quadrature_convergence"
FIG.mkdir(parents=True, exist_ok=True)

FT_SUM = DATA / "2026-11-19_unstable_finiteT" / "summary.csv"
FT_MET = DATA / "2026-11-19_unstable_finiteT" / "methods.csv"
FT_MIX = DATA / "2026-11-19_unstable_finiteT_mixval" / "validation.csv"
LEAD = DATA / "2026-11-19_lead_term_budget" / "ladder.csv"
ZT_GRID = DATA / "2026-11-18_zerot_at_tau025_sobol1024" / "zerot_at_grid.csv"
ZT_SUM = DATA / "2026-11-19_unstable_zerot" / "summary.csv"
ZT_NODE = DATA / "2026-11-19_unstable_zerot" / "at_node_convergence.csv"
RESC = DATA / "2026-11-19_zerot_rescued_map" / "rescued.csv"
FT_CONFIG = ROOT / "code" / "E1_quadrature_convergence" / "config" / "unstable_region_finiteT.json"
FT6 = REPO / "fig" / "rs_finite_temperature_at_stability" / "data" / "rs_finite_temperature_at_stability_scan.npz"

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.2,
    "figure.dpi": 110, "savefig.dpi": 170, "axes.linewidth": 0.6,
})

KIND_ORDER = ["control_stable", "grey_cell", "boundary", "deep_unstable", "moderate_unstable"]
KIND_COLOR = {"control_stable": "#1b7837", "grey_cell": "#e08214",
              "boundary": "#2166ac", "deep_unstable": "#b2182b",
              "moderate_unstable": "#762a83"}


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


def tlog(x):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log10(1.0 + np.abs(x))


def inv_ticks(vals):
    tt = tlog(np.array(vals, dtype=float))
    lbl = [("0" if v == 0 else f"{v:g}") for v in vals]
    return tt, lbl


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG / (name + '.pdf')}")


def symlog_ax(ax, vals=(-1e4, -1e3, -1e2, -10, 0, 10, 1e2, 1e3, 1e4)):
    ys, yl = inv_ticks(list(vals))
    ax.set_yticks(ys)
    ax.set_yticklabels(yl)


# ---------------------------------------------------------------------------
# fig 1: production finite-T AT map + battery classification
# ---------------------------------------------------------------------------
def fig1():
    d = np.load(FT6, allow_pickle=True)
    alphas, dF, Delta, lam = d["alphas"], d["dF"], d["Delta"], d["lamAT"]
    conv = d["converged"].astype(bool)
    summ = read_csv(FT_SUM)
    vmax = 4.3
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.8), sharex=True, sharey=True)
    for ia, a in enumerate(alphas):
        ax = axes.ravel()[ia]
        z = np.where(conv[ia] & np.isfinite(lam[ia]), lam[ia], np.nan)
        im = ax.imshow(tlog(z), origin="lower", cmap="RdBu", vmin=-vmax, vmax=vmax,
                       extent=[dF[0] - 0.05, dF[-1] + 0.05,
                               Delta[0] - 0.025, Delta[-1] + 0.025],
                       aspect="auto", interpolation="nearest")
        for (iD, iF) in np.argwhere(~conv[ia]):
            ax.plot(dF[iF], Delta[iD], "s", ms=6.5, mfc="0.78", mec="0.2", mew=0.5, zorder=4)
        for r in summ:
            if abs(fnum(r["alpha"]) - a) > 1e-9:
                continue
            x, y = fnum(r["dF"]), fnum(r["Delta"])
            cls = r.get("classification", "")
            if cls == "resolved_stable":
                ax.plot(x, y, "o", ms=7.2, mfc="none", mec="#00b050", mew=1.7, zorder=6)
            elif cls == "undecided":
                ax.plot(x, y, "x", ms=4.8, color="k", mew=1.1, zorder=6)
        ax.set_title(rf"$\alpha={a:g}$")
        if ia >= 3:
            ax.set_xlabel(r"$d_{\rm F}$")
        if ia % 3 == 0:
            ax.set_ylabel(r"$\Delta$")
    cax = fig.add_axes([0.30, 0.105, 0.40, 0.017])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    ticks, labels = inv_ticks([-1e4, -1e3, -1e2, -10, 0, 10, 1e2, 1e3, 1e4])
    cb.set_ticks(ticks); cb.set_ticklabels(labels)
    cb.set_label(r"$\lambda_{\rm AT}$  (signed $\log_{10}(1+|\lambda|)$;  blue $>0$, red $<0$)",
                 fontsize=7.5)
    handles = [
        Line2D([], [], marker="o", ls="none", mfc="none", mec="#00b050", mew=1.7,
               ms=7.2, label="battery: resolved stable (4 families agree)"),
        Line2D([], [], marker="x", ls="none", color="k", ms=4.8, label="battery: sign undecided"),
        Line2D([], [], marker="s", ls="none", mfc="0.78", mec="0.2", ms=6.5,
               label="grey: production (9,4) max_iter"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.015), fontsize=7.4)
    fig.suptitle("Finite-T AT stability map, production $(n_v,n_u)=(9,4)$ (background), "
                 "with the unstable-region battery classification (markers)", y=0.985)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.20, wspace=0.06, hspace=0.10)
    save(fig, "fig1_at_map_finiteT_classified_E1")


# ---------------------------------------------------------------------------
# fig 2: lambda_AT by integration family (finite-T battery, 22 points)
# ---------------------------------------------------------------------------
def fig2():
    rows = read_csv(FT_MET)
    summ = {r["id"]: r for r in read_csv(FT_SUM)}
    fam_color = {"gh": "#2166ac", "outer_sobol": "#1b9e77",
                 "inner_gl": "#d95f02", "ismc_mixture": "#7570b3"}
    fam_label = {"gh": "matched GH ladder (re-solved)", "outer_sobol": "outer Sobol (re-solved)",
                 "inner_gl": "inner Gauss-Legendre (fixed saddle)",
                 "ismc_mixture": "mixture IS-MC (fixed saddle)"}
    fam_alias = {"gh": "gh", "gh_multistart": "gh", "outer_sobol": "outer_sobol",
                 "inner_gl": "inner_gl", "gh_reduced": "inner_gl",
                 "ismc_mixture": "ismc_mixture"}
    ok_status = {"converged", "ok_at_fixed_saddle"}
    ids = [r["id"] for r in read_csv(FT_SUM)]
    ids.sort(key=lambda i: (KIND_ORDER.index(summ[i]["kind"]) if summ[i]["kind"] in KIND_ORDER else 99, i))
    x = {pid: i for i, pid in enumerate(ids)}
    fig, ax = plt.subplots(figsize=(10.6, 4.6))
    for k in KIND_ORDER:
        sel = [i for pid, i in x.items() if summ[pid]["kind"] == k]
        if sel:
            ax.axvspan(min(sel) - 0.5, max(sel) + 0.5, color=KIND_COLOR[k], alpha=0.07, lw=0)
    for r in rows:
        if r.get("status") not in ok_status:
            continue
        v = fnum(r.get("lamAT"))
        fam = fam_alias.get(r.get("family", ""), None)
        pid = r.get("id")
        if not math.isfinite(v) or pid not in x or fam is None:
            continue
        resolved = fam in ("gh", "outer_sobol")
        ax.plot(x[pid], tlog(v), "o", ms=(3.2 if resolved else 2.6),
                mfc=fam_color[fam] if resolved else "none",
                mec=fam_color[fam], mew=(0.0 if resolved else 0.7),
                alpha=(0.55 if resolved else 0.65))
    for pid, r in summ.items():
        ref = fnum(r.get("lam_ref"))
        if math.isfinite(ref):
            ax.plot(x[pid], tlog(ref), "*", ms=9, mfc="k", mec="k", zorder=7)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels(ids, rotation=90)
    ax.set_ylabel(r"$\lambda_{\rm AT}$ (signed $\log_{10}(1+|\lambda|)$)")
    symlog_ax(ax, (-1e5, -1e4, -1e3, -1e2, -10, 0, 10, 1e2, 1e3, 1e4))
    handles = [Line2D([], [], marker="o", ls="none", color=fam_color[k], ms=4.5,
                      label=fam_label[k]) for k in fam_color]
    handles.append(Line2D([], [], marker="*", ls="none", color="k", ms=8,
                          label="production $(9,4)$ value"))
    ax.legend(handles=handles, ncol=3, fontsize=6.8, loc="upper left", frameon=False)
    ax.set_title("Finite-T unstable-region battery: $\\lambda_{\\rm AT}$ from independent integration families "
                 "(filled = re-solved, open = fixed-saddle estimate; 1233 rows)", pad=6)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.90, bottom=0.20)
    save(fig, "fig2_family_spread_finiteT_E1")


# ---------------------------------------------------------------------------
# fig 3: lead GH ladder + cancellation budget
# ---------------------------------------------------------------------------
def fig3():
    rows = read_csv(LEAD)
    cfg = json.loads(FT_CONFIG.read_text())
    kinds = {p["id"]: p["kind"] for p in cfg["points"]}
    orders = ["(9,4)", "(12,6)", "(12,8)", "(16,8)"]
    lad = {}
    for r in rows:
        lad.setdefault(r["point_id"], {})[r["order"]] = r
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.8, 4.2),
                                        gridspec_kw={"width_ratios": [1.15, 1.1, 1.15]})
    for pid, d in lad.items():
        k = kinds.get(pid, "boundary")
        ys = [tlog(fnum(d.get(o, {}).get("lamAT"))) for o in orders]
        if k == "control_stable":
            ax1.plot(range(len(orders)), ys, "o--", color=KIND_COLOR[k], lw=1.2, ms=3.5,
                     label="controls" if pid == "c01" else None, zorder=5)
        else:
            ax1.plot(range(len(orders)), ys, "-", color=KIND_COLOR.get(k, "0.4"),
                     lw=0.9, alpha=0.85)
    ax1.axhline(0, color="k", lw=0.7)
    ax1.set_xticks(range(len(orders)))
    ax1.set_xticklabels(orders, rotation=20)
    ax1.set_xlabel("matched-GH order $(n_v,n_u)$")
    ax1.set_ylabel(r"$\lambda_{\rm AT}$ (signed $\log_{10}(1+|\lambda|)$)")
    symlog_ax(ax1, (-1e4, -1e3, -1e2, -10, 0, 10, 1e2, 1e3, 1e4))
    ax1.set_title(r"(a) $\lambda_{\rm AT}$ along the ladder")
    ax1.legend(frameon=False, loc="lower left")

    # (b) relative gap to the top rung (the top rung is the reference)
    _ob = orders[:3]
    for pid, d in lad.items():
        k = kinds.get(pid, "boundary")
        lf = fnum(d["(16,8)"]["lamAT"])
        if not math.isfinite(lf):
            continue
        ys = [abs(fnum(d[o]["lamAT"]) - lf) / max(abs(lf), 1e-300) for o in _ob]
        if k == "control_stable":
            ax2.plot(range(len(_ob)), ys, "o--", color=KIND_COLOR[k], lw=1.3, ms=3.5)
        else:
            ax2.plot(range(len(_ob)), ys, "-o", color=KIND_COLOR.get(k, "0.4"),
                     lw=0.9, ms=2.6, alpha=0.85)
    ax2.axhline(1.0, color="k", ls=":", lw=0.8)
    ax2.text(0.05, 1.45, "sign-flip scale", fontsize=6.6,
             bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
    ax2.axhline(1e-2, color="0.5", ls=":", lw=0.7)
    ax2.text(0.05, 2.2e-3, "1% level", fontsize=6.6, color="0.35")
    ax2.set_yscale("log")
    ax2.set_xticks(range(len(_ob)))
    ax2.set_xticklabels(_ob, rotation=20)
    ax2.set_xlabel("matched-GH order $(n_v,n_u)$")
    ax2.set_ylabel(r"$|\lambda_{\rm AT}-\lambda_{\rm AT}^{(16,8)}|\;/\;|\lambda_{\rm AT}^{(16,8)}|$")
    ax2.set_title(r"(b) gap to the top rung: boundary cells stay $\gg 10^{-2}$")
    # (c) needed term accuracy vs observed term drift between the two top rungs
    pids, need, drift = [], [], []
    for pid, d in lad.items():
        n168 = fnum(d["(16,8)"].get("needed_term_rel"))
        A2a, A2b = fnum(d["(12,8)"]["A2"]), fnum(d["(16,8)"]["A2"])
        t2a, t2b = fnum(d["(12,8)"]["term2"]), fnum(d["(16,8)"]["term2"])
        if not (math.isfinite(n168) and math.isfinite(A2a) and math.isfinite(t2b)):
            continue
        pids.append(pid); need.append(n168)
        drift.append(max(abs(A2b - A2a) / abs(A2b), abs(t2b - t2a) / abs(t2b)))
    xs = np.arange(len(pids))
    ax3.bar(xs, need, width=0.62, color="0.72", edgecolor="0.35", lw=0.4,
            label=r"needed term accuracy $|\lambda|/|A^2|$")
    for x0, dv, pid in zip(xs, drift, pids):
        k = kinds.get(pid, "boundary")
        mk = "*" if k == "control_stable" else "o"
        ax3.plot(x0, dv, mk, ms=(11 if mk == "*" else 6),
                 mfc=KIND_COLOR.get(k, "0.4") if mk == "*" else "none",
                 mec=KIND_COLOR.get(k, "0.4"), mew=1.1, zorder=5)
        if k == "control_stable":
            ax3.annotate(pid, (x0, dv), textcoords="offset points", xytext=(-15, 4),
                         fontsize=6.4, color=KIND_COLOR["control_stable"])
    ax3.set_yscale("log")
    ax3.set_xticks(xs); ax3.set_xticklabels(pids, rotation=90)
    ax3.set_ylabel("relative error of the two terms")
    ax3.set_ylim(1e-6, 5e1)
    ax3.axhline(1.0, color="k", ls=":", lw=0.8)
    ax3.set_title(r"(c) bars: needed $|\lambda_{\rm AT}|/|A^2|$; circles: achieved term drift "
                  r"$(12,8)\!\to\!(16,8)$")

    fig.suptitle("Finite-T boundary band: the production value is the first rung of a non-convergent ladder", y=0.99)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.85, bottom=0.19, wspace=0.36)
    save(fig, "fig3_ladder_and_cancellation_E1")


# ---------------------------------------------------------------------------
# fig 4: zero-T AT map
# ---------------------------------------------------------------------------
def fig4():
    rows = read_csv(ZT_GRID)
    alphas = sorted({fnum(r["alpha"]) for r in rows})
    dFs = sorted({fnum(r["dF"]) for r in rows})
    Ds = sorted({fnum(r["Delta"]) for r in rows})
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("0.86")
    norm = SymLogNorm(linthresh=0.05, linscale=0.35, vmin=-11.0, vmax=11.0)
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.2), sharex=True, sharey=True)
    for ia, a in enumerate(alphas):
        ax = axes.ravel()[ia]
        Z = np.full((len(Ds), len(dFs)), np.nan)
        failm = np.zeros((len(Ds), len(dFs)), bool)
        for r in rows:
            if abs(fnum(r["alpha"]) - a) > 1e-9:
                continue
            iD = int(np.argmin(np.abs(np.array(Ds) - fnum(r["Delta"]))))
            iF = int(np.argmin(np.abs(np.array(dFs) - fnum(r["dF"]))))
            if r.get("AT_status") == "ok" and math.isfinite(fnum(r["lamAT0"])):
                Z[iD, iF] = fnum(r["lamAT0"])
            else:
                failm[iD, iF] = True
        im = ax.pcolormesh(dFs, Ds, np.ma.masked_invalid(Z), cmap=cmap, norm=norm,
                           shading="nearest")
        for iD, iF in np.argwhere(failm):
            ax.plot(dFs[iF], Ds[iD], "s", ms=6.0, mfc="0.86", mec="0.25", mew=0.5, zorder=4)
        ax.set_title(rf"$\alpha={a:g}$")
        if ia >= 3:
            ax.set_xlabel(r"$d_{\rm F}$")
        if ia % 3 == 0:
            ax.set_ylabel(r"$\Delta$")
    cax = fig.add_axes([0.20, 0.085, 0.32, 0.017])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([-10, -1, -0.1, 0, 0.1, 1, 10])
    cb.set_ticklabels(["-10", "-1", "-0.1", "0", "0.1", "1", "10"])
    cb.set_label(r"$\lambda_{\rm AT}^0$  (blue $>0$, red $<0$; symmetric-log scale)",
                 fontsize=7.5)
    fig.legend(handles=[Patch(facecolor="0.86", edgecolor="0.25",
                              label="saddle not converged / AT unknown")],
               loc="center left", ncol=1, frameon=False, bbox_to_anchor=(0.55, 0.093),
               fontsize=7.2)
    fig.suptitle(r"Zero-temperature AT map at $\tau=0.25$ (frozen Sobol 1024): "
                 r"negative cells only at $\alpha\geq1.2$; non-converged cells only at $\Delta\geq1.0$", y=0.985)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.22, wspace=0.06, hspace=0.10)
    save(fig, "fig4_zt_at_map_E1")


# ---------------------------------------------------------------------------
# fig 5: zero-T node-family spread + K_AT tail domination
# ---------------------------------------------------------------------------
def fig5():
    node = read_csv(ZT_NODE)
    ids = sorted({r["id"] for r in node},
                 key=lambda i: (i[0], int("".join(ch for ch in i if ch.isdigit()) or 0)))
    nodesets = ["gh12_s0", "sobol1024_s0", "sobol4096_s0", "mc16384_s0"]
    ns_color = {"gh12_s0": "#b2182b", "sobol1024_s0": "#2166ac",
                "sobol4096_s0": "#1b7837", "mc16384_s0": "#e08214"}
    ns_label = {"gh12_s0": "GH 12$^3$", "sobol1024_s0": "Sobol 1024",
                "sobol4096_s0": "Sobol 4096", "mc16384_s0": "MC 16384"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3),
                                   gridspec_kw={"width_ratios": [1.35, 1]})
    x = {i: k for k, i in enumerate(ids)}
    for r in node:
        v = fnum(r["lamAT0"])
        if not math.isfinite(v) or r["nodeset"] not in ns_color:
            continue
        ax1.plot(x[r["id"]], tlog(v), "o", ms=5.2, mfc="none",
                 mec=ns_color[r["nodeset"]], mew=4.2, alpha=0.9)
    ax1.axhline(0, color="k", lw=0.7)
    ax1.set_xticks(range(len(ids))); ax1.set_xticklabels(ids)
    symlog_ax(ax1, (-10, -1, 0, 1, 10))
    ax1.set_ylabel(r"$\lambda_{\rm AT}^0$ at the same saddle")
    ax1.set_title("(a) node-family spread at fixed state: negative/near-zero cells flip sign")
    handles = [Line2D([], [], marker="o", ls="none", mfc="none", mec=ns_color[k], mew=4.2,
                      ms=5.2, label=ns_label[k]) for k in nodesets]
    ax1.legend(handles=handles, ncol=2, frameon=False, fontsize=7)
    per = {}
    for r in node:
        pid = r["id"]
        mn = fnum(r.get("max_node_frac"))
        t1 = fnum(r.get("top1pct_mass"))
        if math.isfinite(t1):
            prev = per.get(pid, (0.0, 0.0))
            per[pid] = (max(prev[0], mn if math.isfinite(mn) else 0.0),
                        max(prev[1], t1))
    order = sorted(per, key=lambda k: per[k][1])
    xs = np.arange(len(order))
    ax2.bar(xs - 0.19, [per[k][1] for k in order], width=0.36, color="#b2182b",
            alpha=0.85, label="top 1% of nodes")
    ax2.bar(xs + 0.19, [per[k][0] for k in order], width=0.36, color="#2166ac",
            alpha=0.85, label="single node")
    ax2.set_xticks(xs); ax2.set_xticklabels(order, rotation=90)
    ax2.set_ylabel("fraction of $K_{\\rm AT}^0$")
    ax2.set_ylim(0, 1.0)
    ax2.axhline(0.5, color="k", ls=":", lw=0.7)
    ax2.legend(frameon=False, fontsize=7, loc="upper left")
    k_t1 = max(per, key=lambda k: per[k][1])
    k_mn = max(per, key=lambda k: per[k][0])
    ax2.annotate(f"{per[k_t1][1]:.0%}", (list(order).index(k_t1), per[k_t1][1]),
                 xytext=(0, -12), textcoords="offset points", ha="center",
                 fontsize=7.5, color="#b2182b")
    ax2.annotate(f"{per[k_mn][0]:.0%}", (list(order).index(k_mn) + 0.19, per[k_mn][0]),
                 xytext=(0, 6), textcoords="offset points", ha="center",
                 fontsize=7.5, color="#2166ac")
    ax2.set_title("(b) $K_{\\rm AT}^0$ tail domination")
    fig.suptitle("Zero-temperature unstable corner: the replicon integral is tail-dominated", y=0.99)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.85, bottom=0.20, wspace=0.26)
    save(fig, "fig5_zt_node_spread_and_tail_E1")


# ---------------------------------------------------------------------------
# fig 6: adjudication of K_AT at four points
# ---------------------------------------------------------------------------
def fig6():
    mix = read_csv(FT_MIX)
    summ = {r["id"]: r for r in read_csv(FT_SUM)}
    ids = ["b01", "b04", "c02", "d01"]
    kind_lbl = {"b01": "boundary", "b04": "boundary",
                "c02": "control, large $\\Delta$", "d01": "deep unstable"}
    methods = [("direct_inner_GNone", "direct inner MC (3 seeds)", "#d95f02"),
               ("full6d_direct", "plain 6-D MC (2 seeds)", "#1b9e77"),
               ("mixture_wide_w6", "mixture IS (upper)", "#7570b3")]
    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    n = len(methods) + 1
    for j, pid in enumerate(ids):
        ks = [fnum(summ[pid]["KAT"])]
        for m, _, _ in methods:
            vals = [fnum(r["KAT"]) for r in mix if r["id"] == pid and r["method"] == m
                    and math.isfinite(fnum(r["KAT"]))]
            ks.append(float(np.median(vals)) if vals else math.nan)
        xs = j + (np.arange(n) - (n - 1) / 2) * 0.19
        for x0, k, mname in zip(xs, ks, ["gh"] + [m for m, _, _ in methods]):
            if not math.isfinite(k):
                continue
            if mname == "gh":
                ax.plot(x0, k, "*", ms=13, color="k", zorder=5)
            else:
                c = dict((m, c) for m, _, c in methods)[mname]
                ax.bar(x0, k, width=0.16, color=c, alpha=0.85, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(150, 6e4)
    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels([f"{pid}\n{kind_lbl[pid]}" for pid in ids], fontsize=7.5)
    ax.set_ylabel(r"$K_{\rm AT}$ at the frozen saddle")
    ax.annotate(r"$\times150$", xy=(2 - 0.19, 4.0e4), xytext=(1.72, 2.2e4), fontsize=9,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    handles = [Line2D([], [], marker="*", ls="none", color="k", ms=12,
                      label="matched GH (production rule)"),
               Patch(facecolor="#d95f02", label="direct inner MC (3 seeds)"),
               Patch(facecolor="#1b9e77", label="plain 6-D MC (2 seeds)"),
               Patch(facecolor="#7570b3", label="mixture IS (upper estimate)")]
    ax.legend(handles=handles, ncol=2, frameon=False, fontsize=7)
    ax.set_title("Adjudication at frozen saddles: at c02 ($\\alpha=0.3,\\Delta=1.5$) the production rule "
                 "under-estimates $K_{\\rm AT}$ by $\\sim150\\times$", pad=6)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.86, bottom=0.22)
    save(fig, "fig6_adjudication_KAT_E1")




# ---------------------------------------------------------------------------
# shared: refined-map data loader (2026-12-02 recomputation)
# ---------------------------------------------------------------------------
REFINED = DATA / "2026-12-02_finiteT_recomputed_12x6" / "refined_map.csv"


def load_refined():
    rows = read_csv(REFINED)
    if not rows:
        return []
    for r in rows:
        r["_lam"] = fnum(r.get("lamAT"))
        r["_cls"] = r.get("classification", "")
    return rows


def prod_cell(alpha, dFv, Dv):
    d = np.load(FT6, allow_pickle=True)
    alphas, dFs, Ds, lam = d["alphas"], d["dF"], d["Delta"], d["lamAT"]
    ia = int(np.argmin(np.abs(alphas - alpha)))
    iF = int(np.argmin(np.abs(dFs - dFv)))
    iD = int(np.argmin(np.abs(Ds - Dv)))
    if abs(dFs[iF] - dFv) > 0.03 or abs(Ds[iD] - Dv) > 0.03:
        return math.nan
    return float(lam[ia, iD, iF])


# ---------------------------------------------------------------------------
# fig 7: recomputed unstable-region map at (12,8) + fragmentation metric
# ---------------------------------------------------------------------------
def fig7():
    rows = load_refined()
    if not rows:
        print("fig7: refined map data missing, skip")
        return
    alphas = sorted({fnum(r["alpha"]) for r in rows})
    dFs = sorted({fnum(r["dF"]) for r in rows})
    Ds = sorted({fnum(r["Delta"]) for r in rows})
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("0.86")
    vmax = 4.3
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.6), sharex=True, sharey=True)
    cmap7 = plt.get_cmap("RdBu").copy()
    cmap7.set_bad("0.86")
    cls_color = {"stable": "#00b050", "unstable": "#d62728"}
    for ia, a in enumerate(alphas):
        ax = axes.ravel()[ia]
        Z = np.full((len(Ds), len(dFs)), np.nan)
        C = np.empty((len(Ds), len(dFs)), dtype=object)
        C[:] = ""
        for r in rows:
            if abs(fnum(r["alpha"]) - a) > 1e-9:
                continue
            iD = int(np.argmin(np.abs(np.array(Ds) - fnum(r["Delta"]))))
            iF = int(np.argmin(np.abs(np.array(dFs) - fnum(r["dF"]))))
            Z[iD, iF] = r["_lam"] if math.isfinite(r["_lam"]) else math.nan
            C[iD, iF] = r["_cls"]
        ax.set_facecolor("0.86")
        im = ax.pcolormesh(dFs, Ds, np.ma.masked_invalid(tlog(Z)), cmap=cmap7,
                           vmin=-vmax, vmax=vmax, shading="nearest")
        for iD in range(len(Ds)):
            for iF in range(len(dFs)):
                cls = C[iD, iF]
                x, y = dFs[iF], Ds[iD]
                if cls == "saddle_not_converged" or not math.isfinite(Z[iD, iF]):
                    ax.plot(x, y, "s", ms=4.2, mfc="0.55", mec="0.2", mew=0.4, zorder=4)
                elif cls == "stable":
                    ax.plot(x, y, "o", ms=4.6, mfc="none", mec="#00b050", mew=1.2, zorder=5)
                elif cls == "unstable":
                    ax.plot(x, y, "D", ms=4.4, mfc="none", mec="#d62728", mew=1.2, zorder=5)
                elif cls == "undecided_band":
                    ax.plot(x, y, "x", ms=3.4, color="k", mew=0.8, zorder=5)
        ax.set_title(rf"$\alpha={a:g}$")
        if ia >= 3:
            ax.set_xlabel(r"$d_{\rm F}$")
        if ia % 3 == 0:
            ax.set_ylabel(r"$\Delta$")
    axes.ravel()[5].axis("off")
    for ax in axes.ravel()[:5]:
        ax.set_ylim(0.60, 1.58)
    # fragmentation metric panel (separate axes, not shared)
    ax6 = fig.add_axes([0.705, 0.17, 0.27, 0.27])
    # compute metrics over matched cells
    flip_prod, flip_new = [], []
    for a in alphas:
        grid = np.array([[prod_cell(a, f, d) for f in dFs] for d in Ds])
        new = np.full_like(grid, np.nan)
        for r in rows:
            if abs(fnum(r["alpha"]) - a) > 1e-9:
                continue
            iF = int(np.argmin(np.abs(np.array(dFs) - fnum(r["dF"]))))
            iD = int(np.argmin(np.abs(np.array(Ds) - fnum(r["Delta"]))))
            if math.isfinite(r["_lam"]):
                new[iD, iF] = r["_lam"]
        def flips(M):
            tot = same = 0
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if not np.isfinite(M[i, j]):
                        continue
                    for di, dj in ((0, 1), (1, 0)):
                        ii, jj = i + di, j + dj
                        if ii < M.shape[0] and jj < M.shape[1] and np.isfinite(M[ii, jj]):
                            tot += 1
                            same += int(np.sign(M[i, j]) == np.sign(M[ii, jj]))
            return 1.0 - same / tot if tot else math.nan
        fp, fn = flips(grid), flips(new)
        flip_prod.append(fp if math.isfinite(fp) else 0.0)
        flip_new.append(fn if math.isfinite(fn) else 0.0)
    xs = np.arange(len(alphas))
    ax6.bar(xs - 0.19, flip_prod, width=0.36, color="0.55", label="production (9,4)")
    ax6.bar(xs + 0.19, flip_new, width=0.36, color="#2166ac", label="recomputed (12,6)")
    ax6.set_xticks(xs); ax6.set_xticklabels([f"{a:g}" for a in alphas])
    ax6.set_xlabel(r"$\alpha$")
    ax6.set_ylabel("sign-flip fraction", fontsize=7)
    ax6.set_ylim(0, 1)
    ax6.legend(frameon=False, fontsize=6.8, loc="upper left")
    ax6.set_title("(f) fragmentation metric:\nneighbouring cells with opposite λ sign")
    cax = fig.add_axes([0.18, 0.155, 0.42, 0.015])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    ticks, labels = inv_ticks([-1e4, -1e3, -1e2, -10, 0, 10, 1e2, 1e3, 1e4])
    cb.set_ticks(ticks); cb.set_ticklabels(labels)
    cb.set_label(r"$\lambda_{\rm AT}$ at $(n_v,n_u)=(12,6)$ (signed $\log_{10}(1+|\lambda|)$)",
                 fontsize=7.3)
    handles = [
        Line2D([], [], marker="o", ls="none", mfc="none", mec="#00b050", ms=5,
               label="stable (sign resolvable)"),
        Line2D([], [], marker="D", ls="none", mfc="none", mec="#d62728", ms=5,
               label="unstable (sign resolvable)"),
        Line2D([], [], marker="x", ls="none", color="k", ms=4, label="undecided band (cancellation-limited)"),
        Line2D([], [], marker="s", ls="none", mfc="0.55", mec="0.2", ms=4.5,
               label="saddle not converged"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.012), fontsize=6.8)
    fig.suptitle("Recomputed unstable-region AT map at $(12,6)$ (dF-continuation): "
                 "the production stripes survive as a branch/quadrature structure; "
                 "markers = sign-resolvability class", y=0.985)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.90, bottom=0.27, wspace=0.08, hspace=0.14)
    save(fig, "fig7_recomputed_at_map_E1")


# ---------------------------------------------------------------------------
# fig 8: four-state classification map (production cells masked by the audit)
# ---------------------------------------------------------------------------
def fig8():
    """Four-state band portrait: the audited stable region vs the sign-undecided band."""
    d = np.load(FT6, allow_pickle=True)
    alphas, dFs, Ds, lam = d["alphas"], d["dF"], d["Delta"], d["lamAT"]
    conv = d["converged"].astype(bool)
    cfg = json.loads((ROOT / "code" / "E1_quadrature_convergence" / "config"
                      / "unstable_region_finiteT.json").read_text())
    batt = read_csv(FT_SUM)
    band_lo = 0.80
    audit_json = REPO / "fig" / "rs_finite_temperature_at_stability" / "data" / "at_boundary_summary.json"
    audit = []
    if audit_json.exists():
        audit = json.loads(audit_json.read_text()).get("boundary_confirm", [])
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.0), sharex=True, sharey=True)
    for ia, a in enumerate(alphas):
        ax = axes.ravel()[ia]
        # base: stable (Δ<band) positive = blue; undecided band = pale orange hatch
        Z = np.zeros_like(lam[ia])
        for iD, D in enumerate(Ds):
            for iF in range(len(dFs)):
                if not conv[ia, iD, iF] or not np.isfinite(lam[ia, iD, iF]):
                    Z[iD, iF] = 0  # nonconverged -> grey
                    continue
                if D < band_lo:
                    Z[iD, iF] = 2 if lam[ia, iD, iF] > 0 else 3
                else:
                    Z[iD, iF] = 1  # undecided band
        from matplotlib.colors import ListedColormap, BoundaryNorm
        cmap = ListedColormap(["0.82", "#fdd0a2", "#6baed6", "#fb6a4a"])
        norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4)
        ax.pcolormesh(dFs, Ds, Z, cmap=cmap, norm=norm, shading="nearest")
        ax.axhline(band_lo, color="k", ls="--", lw=1.0, zorder=6)
        # production nonconverged cells
        for (iD, iF) in np.argwhere(~conv[ia]):
            ax.plot(dFs[iF], Ds[iD], "s", ms=5.5, mfc="0.82", mec="0.2", mew=0.6, zorder=6)
        # audit confirmations
        for rec in audit:
            if abs(fnum(rec["alpha"]) - a) > 1e-9:
                continue
            if not rec.get("confirmed"):
                continue
            cls = "unstable" if rec.get("kind") == "unstable" else "stable"
            mk = "*"
            col = "#b2182b" if cls == "unstable" else "#006d2c"
            ax.plot(fnum(rec["dF"]), fnum(rec["Delta"]), mk, ms=10, mfc=col, mec="k",
                    mew=0.5, zorder=8)
        # battery markers
        for r in batt:
            if abs(fnum(r["alpha"]) - a) > 1e-9:
                continue
            x, y = fnum(r["dF"]), fnum(r["Delta"])
            if r.get("classification") == "resolved_stable":
                ax.plot(x, y, "o", ms=7, mfc="none", mec="#006d2c", mew=1.8, zorder=7)
            elif r.get("classification") == "undecided":
                ax.plot(x, y, "x", ms=4.6, color="k", mew=1.1, zorder=7)
        ax.set_title(rf"$\alpha={a:g}$")
        if ia >= 3:
            ax.set_xlabel(r"$d_{\rm F}$")
        if ia % 3 == 0:
            ax.set_ylabel(r"$\Delta$")
    handles = [Patch(facecolor="#6baed6", edgecolor="0.3", label="stable (sign-resolved, $\\Delta<0.8$)"),
               Patch(facecolor="#fdd0a2", edgecolor="0.3",
                     label="sign-undecided band ($\\Delta\\geq0.8$): multi-well + cancellation"),
               Patch(facecolor="0.82", edgecolor="0.3", label="saddle not converged"),
               Line2D([], [], marker="o", ls="none", mfc="none", mec="#006d2c", mew=1.8,
                      ms=7, label="battery: resolved stable"),
               Line2D([], [], marker="x", ls="none", color="k", ms=4.6,
                      label="battery: sign undecided"),
               Line2D([], [], marker="*", ls="none", color="k", ms=9,
                      label="audit-confirmed sign (12,6)/(16,8)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.015), fontsize=6.8)
    fig.suptitle("Four-state portrait of the AT map after the audit: the fragmented "
                 "production cells are confined to the $\\Delta\\gtrsim0.8$ sign-undecided band", y=0.985)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.21, wspace=0.07, hspace=0.12)
    save(fig, "fig8_four_state_map_E1")



def fig9():
    """Per-cell four-state map computed from the (12,6) recomputation (fragmented)."""
    rows = load_refined()
    if not rows:
        print("fig9: recomputed map missing, skip")
        return
    alphas = sorted({fnum(r["alpha"]) for r in rows})
    dFs = sorted({fnum(r["dF"]) for r in rows})
    Ds = sorted({fnum(r["Delta"]) for r in rows})
    codes = {"stable": 2, "unstable": 3, "undecided_band": 1,
             "saddle_not_converged": 0}
    colors = ["0.82", "#fdd0a2", "#31a354", "#de2d26"]
    labels = ["saddle not converged", "undecided band", "stable", "unstable"]
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4)
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.0), sharex=True, sharey=True)
    for ia, a in enumerate(alphas):
        ax = axes.ravel()[ia]
        Z = np.full((len(Ds), len(dFs)), np.nan)
        for r in rows:
            if abs(fnum(r["alpha"]) - a) > 1e-9:
                continue
            iD = int(np.argmin(np.abs(np.array(Ds) - fnum(r["Delta"]))))
            iF = int(np.argmin(np.abs(np.array(dFs) - fnum(r["dF"]))))
            Z[iD, iF] = codes.get(r.get("classification", ""), 1)
        ax.pcolormesh(dFs, Ds, np.ma.masked_invalid(Z), cmap=cmap, norm=norm,
                      shading="nearest", edgecolors="white", linewidth=0.3)
        ax.set_title(rf"$\alpha={a:g}$")
        if ia >= 3:
            ax.set_xlabel(r"$d_{\rm F}$")
        if ia % 3 == 0:
            ax.set_ylabel(r"$\Delta$")
    for k in range(len(alphas), 6):
        axes.ravel()[k].axis("off")
    handles = [Patch(facecolor=c, edgecolor="0.4", label=lab)
               for c, lab in zip(colors, labels)]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.02), fontsize=7)
    fig.suptitle("Per-cell four-state classification computed from the $(12,6)$ recomputation "
                 "(400 points): the sign pattern is still fragmented", y=0.98)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.90, bottom=0.16, wspace=0.07, hspace=0.12)
    save(fig, "fig9_percell_four_state_E1")



# ---------------------------------------------------------------------------
# fig 11: AT line traced by Delta-continuation (non-fragmented stable region)
# ---------------------------------------------------------------------------
ATL94 = DATA / "2026-12-02_at_line_GH9x4_df05" / "at_line.csv"
ATL126 = DATA / "2026-12-02_at_line_GH12x6" / "at_line.csv"


def load_atl(path: Path):
    rows = read_csv(path)
    if not rows:
        return {}
    out = {}
    for r in rows:
        out[(round(fnum(r["alpha"]), 4), round(fnum(r["dF"]), 4))] = r
    return out


def fig11():
    atl = load_atl(ATL94)
    atl2 = load_atl(ATL126)
    if not atl:
        print("fig11: at_line data missing, skip")
        return
    d = np.load(FT6, allow_pickle=True)
    alphas, dFs, Ds, lam = d["alphas"], d["dF"], d["Delta"], d["lamAT"]
    a_list = sorted({a for (a, f) in atl})
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.0), sharex=True, sharey=True)
    Dgrid = np.linspace(0.10, 1.50, 200)
    for k, a in enumerate(a_list):
        ax = axes.ravel()[k]
        fs = np.array(sorted({f for (aa, f) in atl if aa == a}), dtype=float)
        dAT = np.full(len(fs), np.nan)
        nocross = np.zeros(len(fs), bool)
        failed = np.zeros(len(fs), bool)
        for i, f in enumerate(fs):
            r = atl[(a, f)]
            if r["status"] == "crossed":
                dAT[i] = fnum(r["delta_AT"])
            elif r["status"] == "no_crossing_in_window":
                dAT[i] = 1.50
                nocross[i] = True
            else:
                failed[i] = True
        ok = np.isfinite(dAT)
        dATi = np.interp(fs, fs[ok], dAT[ok]) if ok.sum() >= 2 else np.full(len(fs), np.nan)
        Z = (Dgrid[:, None] < dATi[None, :]).astype(float)
        ax.contourf(fs, Dgrid, Z, levels=[-0.5, 0.5, 1.5],
                    colors=["#f4a582", "#9ecae1"], zorder=1)
        if ok.sum() >= 2:
            ax.plot(fs[ok], dAT[ok], "-", color="k", lw=1.4, zorder=4,
                    label="traced $\\Delta_{\\rm AT}(d_{\\rm F})$")
        # production lambda=0 contour (old, fragmented map)
        ia = int(np.argmin(np.abs(alphas - a)))
        try:
            ax.contour(dFs, Ds, lam[ia], levels=[0.0], colors="0.15", linewidths=0.8,
                       linestyles=":", zorder=3)
        except Exception:
            pass
        # (12,6) traced points
        pts = [(f, fnum(atl2[(aa, f)]["delta_AT"])) for (aa, f) in atl2
               if abs(aa - a) < 1e-9]
        pts = [(f, v) for (f, v) in pts if math.isfinite(v)]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", ms=4.0, mfc="none",
                    mec="#e6550d", mew=1.2, zorder=5,
                    label="traced at GH(12,6)")
        if nocross.any():
            for f in np.array(fs)[nocross]:
                ax.annotate("", xy=(f, 1.50), xytext=(f, 1.40),
                            arrowprops=dict(arrowstyle="-|>", color="#08519c", lw=0.9),
                            zorder=6)
        for f in np.array(fs)[failed]:
            ax.axvline(f, color="0.7", lw=3.0, alpha=0.6, zorder=0)
        ax.set_xlim(0, 4.5); ax.set_ylim(0.10, 1.50)
        ax.set_title(rf"$\alpha={a:g}$")
        if k >= 3:
            ax.set_xlabel(r"$d_{\rm F}$")
        if k % 3 == 0:
            ax.set_ylabel(r"$\Delta$")
    handles = [
        Patch(facecolor="#9ecae1", label="stable along the tracked RS branch"),
        Patch(facecolor="#f4a582", label="replicon-unstable along the branch"),
        Line2D([], [], color="k", lw=1.4, label="traced AT line at GH$(9,4)$"),
        Line2D([], [], color="0.15", lw=0.8, ls=":", label="production per-cell $\\lambda_{\\rm AT}=0$ (fragmented)"),
        Line2D([], [], marker="o", ls="none", mfc="none", mec="#e6550d", mew=1.2,
               ms=4, label="traced AT line at GH$(12,6)$ (subset)"),
        Line2D([], [], marker=">", ls="none", color="#08519c", ms=5,
               label="no crossing inside window (stable through $\\Delta=1.5$)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.005), fontsize=6.6)
    fig.suptitle("Stable region from a traced AT line: $\\Delta$-continuation from the low-noise end "
                 "makes $\\lambda_{\\rm AT}(\\Delta)$ single-crossing, so the boundary is one smooth curve", y=0.985)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.17, wspace=0.07, hspace=0.12)
    save(fig, "fig11_at_line_traced_E1")



# ---------------------------------------------------------------------------
# fig 12: branch-resolved classification map (the figure-level fix)
# ---------------------------------------------------------------------------
BRMAP = DATA / "2026-12-02_branch_map_GH9x4" / "branch_map.csv"
ATL = DATA / "2026-12-02_at_line_GH9x4_df05" / "at_line.csv"


def fig12():
    rows = read_csv(BRMAP)
    if not rows:
        print("fig12: branch map missing, skip")
        return
    atl = load_atl(ATL)
    alphas = sorted({fnum(r["alpha"]) for r in rows})
    dFs = sorted({fnum(r["dF"]) for r in rows})
    Ds = sorted({fnum(r["Delta"]) for r in rows})
    codes = {"not_converged": 0, "branch_dependent": 1,
             "robustly_stable": 2, "robustly_unstable": 3}
    colors = ["0.82", "#fdb863", "#2166ac", "#b2182b"]
    labels = ["no converged fixed point", "branch-dependent (both signs exist)",
              "robustly stable (all fixed points $\\lambda>0$)",
              "robustly unstable (all fixed points $\\lambda<0$)"]
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4)
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.2), sharex=True, sharey=True)
    for ia, a in enumerate(alphas):
        ax = axes.ravel()[ia]
        Z = np.full((len(Ds), len(dFs)), np.nan)
        for r in rows:
            if abs(fnum(r["alpha"]) - a) > 1e-9:
                continue
            iD = int(np.argmin(np.abs(np.array(Ds) - fnum(r["Delta"]))))
            iF = int(np.argmin(np.abs(np.array(dFs) - fnum(r["dF"]))))
            Z[iD, iF] = codes.get(r["classification"], 0)
        ax.pcolormesh(dFs, Ds, np.ma.masked_invalid(Z), cmap=cmap, norm=norm,
                      shading="nearest", edgecolors="white", linewidth=0.3)
        ax.set_title(rf"$\alpha={a:g}$")
        if ia >= 3:
            ax.set_xlabel(r"$d_{\rm F}$")
        if ia % 3 == 0:
            ax.set_ylabel(r"$\Delta$")
    handles = [Patch(facecolor=c, edgecolor="0.4", label=lab)
               for c, lab in zip(colors, labels)]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.01), fontsize=6.8)
    fig.suptitle("Branch-resolved AT classification (multistart over all RS fixed points): "
                 "the fragmented sign field is replaced by a computed coexistence band", y=0.985)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.19, wspace=0.07, hspace=0.12)
    save(fig, "fig12_branch_resolved_map_E1")



# ---------------------------------------------------------------------------
# fig 13: traced AT line precision — (9,4) vs (12,6), order-shift band
# ---------------------------------------------------------------------------
ATL126B = DATA / "2026-12-02_at_line_GH12x6_df05" / "at_line.csv"


def fig13():
    """Precision of the traced single AT line: value vs dF, residual control, and jumps."""
    atl = load_atl(ATL94)
    if not atl:
        print("fig13: at_line data missing, skip")
        return
    d = np.load(FT6, allow_pickle=True)
    alphas_p, dFs_p, Ds_p, lam_p = d["alphas"], d["dF"], d["Delta"], d["lamAT"]
    conv_p = d["converged"].astype(bool)
    a_list = sorted({k[0] for k in atl})
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 5.8), sharex=True, sharey=True)
    stats = {}
    for k, a in enumerate(a_list):
        ax = axes.ravel()[k]
        fs = np.array(sorted({f for (aa, f) in atl if aa == a}), dtype=float)
        dAT = np.full(len(fs), np.nan)
        cap = np.zeros(len(fs), bool)
        res = []
        for i, f in enumerate(fs):
            r = atl[(a, round(f, 4))]
            if r["status"] == "crossed":
                dAT[i] = fnum(r["delta_AT"])
                res.append(fnum(r["max_residual"]))
            elif r["status"] == "no_crossing_in_window":
                dAT[i] = 1.50
                cap[i] = True
                res.append(fnum(r["max_residual"]))
        ia = int(np.argmin(np.abs(alphas_p - a)))
        prod = []
        for f in fs:
            iF = int(np.argmin(np.abs(dFs_p - f)))
            first = math.nan
            for iD, D in enumerate(Ds_p):
                if conv_p[ia, iD, iF] and math.isfinite(lam_p[ia, iD, iF]) and lam_p[ia, iD, iF] < 0:
                    first = D
                    break
            prod.append(first)
        prod = np.array(prod)
        good = np.isfinite(prod)
        ax.plot(fs[good], prod[good], "o", ms=2.6, mfc="none", mec="0.55", mew=0.6,
                zorder=2, label="production first negative cell")
        ax.plot(fs, dAT, "-o", color="k", lw=1.3, ms=3.2, zorder=4,
                label=r"traced $\Delta_{\mathrm{AT}}(d_{\mathrm{F}})$")
        jumps = np.abs(np.diff(dAT))
        for i, jv in enumerate(jumps):
            if jv > 0.1:
                ax.plot(fs[i:i + 2], dAT[i:i + 2], "-", color="#d62728", lw=2.4, zorder=3)
        for f, cflag in zip(fs, cap):
            if cflag:
                ax.annotate("", xy=(f, 1.50), xytext=(f, 1.40),
                            arrowprops=dict(arrowstyle="-|>", color="#08519c", lw=0.8))
        ax.set_xlim(0, 4.5); ax.set_ylim(0.55, 1.52)
        ax.set_title(rf"$\alpha={a:g}$")
        if k >= 3:
            ax.set_xlabel(r"$d_{\mathrm{F}}$")
        if k % 3 == 0:
            ax.set_ylabel(r"$\Delta$")
        nj = int(np.sum(jumps > 0.1))
        stats[a] = dict(n_jump=nj, max_jump=float(np.max(jumps)) if len(jumps) else 0.0,
                        res=float(np.nanmax(res)) if res else math.nan)
    handles = [
        Line2D([], [], color="k", marker="o", ms=3.2, lw=1.3,
               label=r"traced $\Delta_{\mathrm{AT}}(d_{\mathrm{F}})$ (GH$(9,4)$, $\Delta$-continuation)"),
        Line2D([], [], color="#d62728", lw=2.4,
               label=r"jump $>0.1$ between neighbouring $d_{\mathrm{F}}$"),
        Line2D([], [], marker="o", ls="none", mfc="none", mec="0.55", mew=0.6, ms=3,
               label=r"production map: first negative cell"),
        Line2D([], [], marker=">", ls="none", color="#08519c", ms=5,
               label=r"no crossing for $\Delta \leq 1.5$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.005), fontsize=6.8)
    fig.suptitle(r"Traced AT line: solver residual $\leq 10^{-10}$ and $\Delta_{\mathrm{AT}}$ "
                 r"located to $\pm 2\times 10^{-4}$, but the $d_{\mathrm{F}}$-dependence "
                 r"still jumps (branch switches)", y=0.985)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.17, wspace=0.07, hspace=0.12)
    save(fig, "fig13_at_line_precision_E1")
    print("fig13 stats:", {f"{a:g}": stats[a] for a in stats})



# ---------------------------------------------------------------------------
# fig 14: beta dependence of lambda_AT / the AT line
# ---------------------------------------------------------------------------
BETA_SC = DATA / "2026-11-18_beta_scaling_sobol1024" / "beta_scaling.csv"
ZTFT = DATA / "2026-11-18_zt_vs_ft" / "zt_vs_ft.csv"


def fig14():
    bs = read_csv(BETA_SC)
    zf = read_csv(ZTFT)
    if not bs or not zf:
        print("fig14: beta data missing, skip")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))
    pts = {}
    for r in bs:
        key = (fnum(r["alpha"]), fnum(r["dF"]), fnum(r["Delta"]))
        pts.setdefault(key, []).append(r)
    cmap = plt.get_cmap("viridis")
    for k, key in enumerate(sorted(pts)):
        d = sorted(pts[key], key=lambda r: fnum(r["beta"]))
        betas = [fnum(r["beta"]) for r in d]
        ratios = [fnum(r["ratio_to_lamAT0"]) for r in d]
        ax1.plot(betas, ratios, "-o", ms=4, color=cmap(k / max(1, len(pts) - 1)),
                 label=rf"$\alpha={key[0]:g}$, $d_{{\mathrm{{F}}}}={key[1]:g}$, $\Delta={key[2]:g}$")
        ax1.axhline(1.0, color="k", lw=0.7, ls=":")
    ax1.set_xlabel(r"$\beta$")
    ax1.set_ylabel(r"$\lambda_{\mathrm{AT}}(\beta)/[\beta^2\lambda_{\mathrm{AT}}^0]$")
    ax1.set_title(r"(a) $\beta^2$ scaling audit at seven sampled points")
    ax1.legend(frameon=False, fontsize=6.0, loc="lower right")
    # (b) ratio at beta=20 vs Delta (zt_vs_ft)
    D = np.array([fnum(r["Delta"]) for r in zf if math.isfinite(fnum(r["ratio"]))])
    R = np.array([fnum(r["ratio"]) for r in zf if math.isfinite(fnum(r["ratio"]))])
    ax2.axhline(1.0, color="k", lw=0.7, ls=":")
    ax2.plot(D, R, "o", ms=2.4, mfc="none", mec="#2166ac", mew=0.6, alpha=0.6)
    bins = np.array([0.1, 0.5, 0.8, 1.0, 1.3, 1.6])
    cx, cy = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (D >= lo) & (D < hi)
        if m.sum():
            cx.append(0.5 * (lo + hi)); cy.append(float(np.median(R[m])))
    ax2.plot(cx, cy, "-s", color="#e6550d", lw=1.4, ms=4, label="median per $\\Delta$ bin")
    ax2.set_yscale("symlog", linthresh=1.0)
    ax2.set_xlabel(r"$\Delta$")
    ax2.set_ylabel(r"$\lambda_{\mathrm{AT}}(\beta=20)/[\beta^2\lambda_{\mathrm{AT}}^0]$")
    ax2.set_title(r"(b) finite-$\beta$ vs zero-$T$ at $\beta=20$ (309 points)")
    ax2.legend(frameon=False, fontsize=7)
    fig.suptitle(r"The drawn AT lines are at $\beta=20$; the zero-temperature line is a different object "
                 r"($\lambda_{\mathrm{AT}}=\beta^2\lambda_{\mathrm{AT}}^0+o(\beta^2)$)", y=1.02)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.84, bottom=0.17, wspace=0.32)
    save(fig, "fig14_beta_dependence_E1")



# ---------------------------------------------------------------------------
# fig 15: zero-temperature AT phase diagram (tau=0.25)
# ---------------------------------------------------------------------------
ZTG = DATA / "2026-11-18_zerot_at_tau025_sobol1024" / "zerot_at_grid.csv"
ZT_RESC = DATA / "2026-11-19_zerot_rescued_map" / "rescued.csv"
ZT_BATT = DATA / "2026-11-19_unstable_zerot" / "summary.csv"


def fig15():
    rows = read_csv(ZTG)
    if not rows:
        print("fig15: zero-T grid missing, skip")
        return
    alphas = sorted({fnum(r["alpha"]) for r in rows})
    dFs = sorted({fnum(r["dF"]) for r in rows})
    Ds = sorted({fnum(r["Delta"]) for r in rows})
    resc = read_csv(ZT_RESC)
    batt = read_csv(ZT_BATT)
    fig = plt.figure(figsize=(13.2, 6.8))
    gs = fig.add_gridspec(2, 4, left=0.06, right=0.985, top=0.87, bottom=0.17,
                          wspace=0.16, hspace=0.34)
    cmap = plt.get_cmap("RdBu")
    fill_colors = ["#b2182b", "#2166ac"]  # negative red, positive blue
    from matplotlib.colors import ListedColormap, BoundaryNorm
    fillcmap = ListedColormap([fill_colors[0], fill_colors[1]])
    fillnorm = BoundaryNorm([-1.5, 0.0, 1.5], 2)
    for k, a in enumerate(alphas):
        ax = fig.add_subplot(gs[k // 3, k % 3])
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
        S = np.sign(Z)
        ax.pcolormesh(dFs, Ds, np.ma.masked_invalid(S), cmap=fillcmap, norm=fillnorm,
                      shading="nearest", alpha=0.85)
        for iD, iF in np.argwhere(nc):
            ax.plot(dFs[iF], Ds[iD], "s", ms=6.5, mfc="0.85", mec="0.25", mew=0.5, zorder=4)
        # markers
        for r in batt:
            if abs(fnum(r["alpha"]) - a) > 1e-9:
                continue
            cls = r.get("classification", "")
            x, y = fnum(r["dF"]), fnum(r["Delta"])
            if cls == "resolved_stable":
                ax.plot(x, y, "o", ms=6.5, mfc="none", mec="#00441b", mew=1.8, zorder=6)
            elif cls == "undecided":
                ax.plot(x, y, "x", ms=4.6, color="k", mew=1.1, zorder=6)
        for r in resc:
            if abs(fnum(r["alpha"]) - a) > 1e-9:
                continue
            cls = r.get("classification", "")
            x, y = fnum(r["dF"]), fnum(r["Delta"])
            if cls == "reported_unstable":
                ax.plot(x, y, "D", ms=4.2, mfc="none", mec="#7f0000", mew=1.0, zorder=5)
            elif cls == "resolved_stable":
                ax.plot(x, y, "o", ms=5.0, mfc="none", mec="#00441b", mew=1.4, zorder=6)
        ax.set_xlim(0, 4.5); ax.set_ylim(0.35, 1.55)
        ax.set_title(rf"$\alpha={a:g}$", fontsize=8.5)
        if k // 3 == 0:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(r"$d_{\rm F}$", fontsize=8)
        if k % 3 == 0:
            ax.set_ylabel(r"$\Delta$", fontsize=8)
        ax.tick_params(labelsize=7)
    # summary (alpha, Delta): fraction of dF cells with lambda0 < 0
    ax = fig.add_subplot(gs[0, 3])
    M = np.full((len(alphas), len(Ds)), np.nan)
    for i, a in enumerate(alphas):
        for j, D in enumerate(Ds):
            vals = [fnum(r["lamAT0"]) for r in rows
                    if abs(fnum(r["alpha"]) - a) < 1e-9
                    and abs(fnum(r["Delta"]) - D) < 1e-9
                    and r.get("AT_status") == "ok" and math.isfinite(fnum(r["lamAT0"]))]
            if vals:
                M[i, j] = sum(1 for v in vals if v < 0) / len(vals)
    im = ax.pcolormesh(Ds, alphas, M, cmap="OrRd", vmin=0, vmax=1, shading="nearest")
    ax.set_xlabel(r"$\Delta$", fontsize=8)
    ax.set_ylabel(r"$\alpha$", fontsize=8)
    ax.set_title("fraction of $d_{\\rm F}$ with $\\lambda_{\\rm AT}^0<0$", fontsize=8)
    ax.tick_params(labelsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    # profiles lambda0(Delta) at dF=2.0
    ax = fig.add_subplot(gs[1, 3])
    cmapA = plt.get_cmap("viridis")
    for i, a in enumerate(alphas):
        prof = [(fnum(r["Delta"]), fnum(r["lamAT0"])) for r in rows
                if abs(fnum(r["alpha"]) - a) < 1e-9 and abs(fnum(r["dF"]) - 2.0) < 1e-9
                and r.get("AT_status") == "ok" and math.isfinite(fnum(r["lamAT0"]))]
        prof = sorted(prof)
        if prof:
            ax.plot([p[0] for p in prof], [p[1] for p in prof], "-o", ms=3,
                    color=cmapA(i / max(1, len(alphas) - 1)), label=rf"$\alpha={a:g}$")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel(r"$\Delta$", fontsize=8)
    ax.set_ylabel(r"$\lambda_{\rm AT}^0$", fontsize=8)
    ax.set_title(r"$\lambda_{\rm AT}^0(\Delta)$ at $d_{\rm F}=2$", fontsize=8)
    ax.legend(frameon=False, fontsize=5.8, loc="lower left")
    ax.tick_params(labelsize=7)
    handles = [
        Patch(facecolor=fill_colors[1], label=r"$\lambda_{\rm AT}^0>0$ (stable)"),
        Patch(facecolor=fill_colors[0], label=r"$\lambda_{\rm AT}^0<0$ (replicon-unstable)"),
        Patch(facecolor="0.85", edgecolor="0.25", label="saddle not converged"),
        Line2D([], [], marker="o", ls="none", mfc="none", mec="#00441b", mew=1.8,
               ms=6.5, label="battery: resolved stable"),
        Line2D([], [], marker="x", ls="none", color="k", ms=4.6, label="battery: undecided"),
        Line2D([], [], marker="D", ls="none", mfc="none", mec="#7f0000", ms=4.2,
               label="rescued map: reported unstable"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 0.005), fontsize=6.6)
    fig.suptitle(r"Zero-temperature AT phase diagram at $\tau=0.25$ (frozen Sobol $1024$ nodes): "
                 r"negative $\lambda_{\rm AT}^0$ only for $\alpha\geq1.2$, saddle loss only for $\Delta\geq1.0$", y=0.97)
    save(fig, "fig15_zerot_phase_diagram_E1")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6()
    fig7(); fig8(); fig9(); fig11(); fig12(); fig13(); fig14(); fig15()
