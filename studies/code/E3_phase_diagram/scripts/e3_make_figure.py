"""e3_make_figure.py -- W4: phase-diagram / stability / reachability figures.

Reads the W1/W2/W3 CSVs in data/processed/E3_phase_diagram/ and writes the
figures to figure/E3_phase_diagram/.  Run AFTER the data are retrieved locally.

Usage:
  python scripts/e3_make_figure.py --m0 2026-12-02_m0 --phase-ad 2026-12-02_phase_ad \
        --phase-adf 2026-12-02_phase_adf --lambda 2026-12-02_lambda --reach 2026-12-02_reach
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import e3_io as IO
import response_style


def _f(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return np.nan
    return f


def load(tag):
    meta, rows = IO.read_csv(IO.data_path(tag + ".csv"))
    return rows


def _grid_pivot(rows, xkey, ykey, zkey, branch=None):
    """Pivot rows into x, y, z matrices (first occurrence wins)."""
    xs = sorted({_f(r[xkey]) for r in rows if np.isfinite(_f(r[xkey]))})
    ys = sorted({_f(r[ykey]) for r in rows if np.isfinite(_f(r[ykey]))})
    Z = np.full((len(ys), len(xs)), np.nan)
    for r in rows:
        if branch is not None and r.get("branch") != branch:
            continue
        x, y, z = _f(r[xkey]), _f(r[ykey]), _f(r[zkey])
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
            continue
        i, j = ys.index(y), xs.index(x)
        if not np.isfinite(Z[i, j]):
            Z[i, j] = z
    return np.array(xs), np.array(ys), Z


def fig_m0(tag):
    rows = load(tag)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    groups = {}
    for r in rows:
        if not (r.get("converged") in ("1", 1, True)):
            continue
        key = (_f(r["alpha"]), _f(r["dF"]))
        groups.setdefault(key, []).append((_f(r["Delta"]), _f(r["lambda_align"])))
    for (a, f), pts in sorted(groups.items()):
        pts = sorted(pts)
        D = [p[0] for p in pts if np.isfinite(p[1])]
        la = [p[1] for p in pts if np.isfinite(p[1])]
        ax.plot(D, la, "-o", ms=3, label=fr"$\alpha={a:.1f},\,d_F={f:g}$")
    ax.axhline(1.0, color="k", ls="--", lw=1, label=r"$\lambda_{\rm align}=1$")
    ax.axhline(0.0, color="grey", ls=":", lw=1)
    ax.set_xlabel(r"$\Delta$")
    ax.set_ylabel(r"$\lambda_{\rm align}$")
    ax.set_title("Linear stability of the $M=0$ branch ($\\tau=0.25$)")
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = IO.figure_dir("fig_M0_stability_E3")
    fig.savefig(os.path.join(out, "fig_M0_stability_E3.pdf"))
    fig.savefig(os.path.join(out, "fig_M0_stability_E3.png"), dpi=150)
    plt.close(fig)
    print("[fig] wrote", IO.rel(os.path.join(out, "fig_M0_stability_E3.pdf")))


def _branch_energy(rows):
    """Return (m0_e0, aligned_min_e0) per (alpha, Delta, dF)."""
    pts = {}
    for r in rows:
        key = (_f(r["alpha"]), _f(r["Delta"]), _f(r["dF"]))
        pts.setdefault(key, {"m0": [], "aligned": []})
        b = r.get("branch", "")
        if b == "m0":
            if np.isfinite(_f(r["e0"])):
                pts[key]["m0"].append(_f(r["e0"]))
        elif b.startswith("aligned") and r.get("converged") in ("1", 1, True):
            if np.isfinite(_f(r["e0"])):
                pts[key]["aligned"].append(_f(r["e0"]))
    out = {}
    for k, v in pts.items():
        e0m0 = min(v["m0"]) if v["m0"] else np.nan
        e0al = min(v["aligned"]) if v["aligned"] else np.nan
        out[k] = (e0m0, e0al)
    return out


def fig_phase_ad(tag):
    """(alpha, Delta) zero-T phase diagram at fixed dF (3 panels).

    Colour = clean accuracy of the THERMODYNAMICALLY DOMINANT branch:
      * both branches found -> the one with the lower e0;
      * only one found      -> that one;
    White cells = neither branch found (undecided).
    A small white ring marks cells where the M=0 branch was not found
    (its q->0 degeneracy / secondary-bifurcation hard points), so the cell
    colour there is the aligned branch's accuracy.
    """
    rows = load(tag)
    dFs = sorted({_f(r["dF"]) for r in rows if np.isfinite(_f(r["dF"]))})
    fig, axes = plt.subplots(1, len(dFs), figsize=(4.6 * len(dFs), 4.0),
                             squeeze=False, constrained_layout=True)
    for ax, f in zip(axes[0], dFs):
        sub = [r for r in rows if abs(_f(r["dF"]) - f) < 1e-9]
        xs = sorted({_f(r["alpha"]) for r in sub if np.isfinite(_f(r["alpha"]))})
        ys = sorted({_f(r["Delta"]) for r in sub if np.isfinite(_f(r["Delta"]))})
        Zacc = np.full((len(ys), len(xs)), np.nan)
        m0_fail = np.zeros((len(ys), len(xs)), dtype=bool)
        Ddom = np.full((len(ys), len(xs)), np.nan)
        for i, d in enumerate(ys):
            for j, a in enumerate(xs):
                rs = [r for r in sub if abs(_f(r["alpha"]) - a) < 1e-9
                      and abs(_f(r["Delta"]) - d) < 1e-9]
                m0 = [r for r in rs if r["branch"] == "m0"]
                al = [r for r in rs if r["branch"].startswith("aligned")]
                m0_ok = bool(m0) and m0[0].get("converged") in ("1", 1, True) \
                    and np.isfinite(_f(m0[0]["e0"]))
                al_ok = bool(al) and np.isfinite(_f(al[0]["e0"]))
                if not m0_ok:
                    m0_fail[i, j] = True
                if m0_ok and al_ok:
                    e0m0 = min(_f(r["e0"]) for r in m0)
                    e0al = min(_f(r["e0"]) for r in al)
                    if e0al < e0m0:
                        Zacc[i, j] = _f(al[0]["Acc"])
                        Ddom[i, j] = 1.0   # aligned dominated
                    else:
                        Zacc[i, j] = _f(m0[0]["Acc"])
                        Ddom[i, j] = 0.0   # M=0 dominated
                elif al_ok:
                    Zacc[i, j] = _f(al[0]["Acc"])   # only aligned found
                elif m0_ok:
                    Zacc[i, j] = _f(m0[0]["Acc"])   # only M=0 found
        X, Y = np.meshgrid(xs, ys)
        im = ax.pcolormesh(xs, ys, Zacc, shading="nearest", cmap="viridis",
                           vmin=0.5, vmax=1.0)
        # ring-marker cells where the M=0 branch was not found (undecided M=0)
        if m0_fail.any():
            ax.plot(X[m0_fail], Y[m0_fail], "o", mfc="none", mec="white",
                    ms=5, mew=1.0, zorder=3)
        ax.set_title(fr"$d_F={f:g}$")
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel(r"$\Delta$")
    # colourbar placed to the right of all panels (constrained layout aware)
    fig.colorbar(im, ax=list(axes.ravel()), label="clean Acc (dominant branch)",
                 pad=0.02, fraction=0.03)
    fig.suptitle("Zero-T phase diagram $\\tau=0.25$: colour = dominant-branch Acc, "
                 r"white ring = M=0 branch not found", y=1.03)
    out = IO.figure_dir("fig_phase_alpha_Delta_E3")
    fig.savefig(os.path.join(out, "fig_phase_alpha_Delta_E3.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, "fig_phase_alpha_Delta_E3.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[fig] wrote", IO.rel(os.path.join(out, "fig_phase_alpha_Delta_E3.pdf")))


def fig_phase_adf(tag):
    """(alpha, dF) zero-T phase diagram at fixed Delta (2 panels).

    Same encoding as fig_phase_ad: colour = dominant-branch clean accuracy,
    white cells = neither branch found, white ring = M=0 branch not found.
    """
    rows = load(tag)
    Ds = sorted({_f(r["Delta"]) for r in rows if np.isfinite(_f(r["Delta"]))})
    fig, axes = plt.subplots(1, len(Ds), figsize=(4.9 * len(Ds), 4.0),
                             squeeze=False, constrained_layout=True)
    for ax, d in zip(axes[0], Ds):
        sub = [r for r in rows if abs(_f(r["Delta"]) - d) < 1e-9]
        xs = sorted({_f(r["alpha"]) for r in sub if np.isfinite(_f(r["alpha"]))})
        ys = sorted({_f(r["dF"]) for r in sub if np.isfinite(_f(r["dF"]))})
        Zacc = np.full((len(ys), len(xs)), np.nan)
        m0_fail = np.zeros((len(ys), len(xs)), dtype=bool)
        for i, fv in enumerate(ys):
            for j, a in enumerate(xs):
                rs = [r for r in sub if abs(_f(r["alpha"]) - a) < 1e-9
                      and abs(_f(r["dF"]) - fv) < 1e-9]
                m0 = [r for r in rs if r["branch"] == "m0"]
                al = [r for r in rs if r["branch"].startswith("aligned")]
                m0_ok = bool(m0) and m0[0].get("converged") in ("1", 1, True) \
                    and np.isfinite(_f(m0[0]["e0"]))
                al_ok = bool(al) and np.isfinite(_f(al[0]["e0"]))
                if not m0_ok:
                    m0_fail[i, j] = True
                if m0_ok and al_ok:
                    e0m0 = min(_f(r["e0"]) for r in m0)
                    e0al = min(_f(r["e0"]) for r in al)
                    Zacc[i, j] = _f(al[0]["Acc"]) if e0al < e0m0 else _f(m0[0]["Acc"])
                elif al_ok:
                    Zacc[i, j] = _f(al[0]["Acc"])
                elif m0_ok:
                    Zacc[i, j] = _f(m0[0]["Acc"])
        X, Y = np.meshgrid(xs, ys)
        im = ax.pcolormesh(xs, ys, Zacc, shading="nearest", cmap="viridis",
                           vmin=0.5, vmax=1.0)
        if m0_fail.any():
            ax.plot(X[m0_fail], Y[m0_fail], "o", mfc="none", mec="white",
                    ms=5, mew=1.0, zorder=3)
        ax.set_title(fr"$\Delta={d:g}$")
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel(r"$d_{\rm F}$")
    fig.colorbar(im, ax=list(axes.ravel()), label="clean Acc (dominant branch)",
                 pad=0.02, fraction=0.03)
    fig.suptitle("Zero-T $(\\alpha,d_F)$ phase diagram $\\tau=0.25$: colour = "
                 r"dominant-branch Acc, white ring = M=0 not found", y=1.03)
    out = IO.figure_dir("fig_phase_alpha_dF_E3")
    fig.savefig(os.path.join(out, "fig_phase_alpha_dF_E3.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, "fig_phase_alpha_dF_E3.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[fig] wrote", IO.rel(os.path.join(out, "fig_phase_alpha_dF_E3.pdf")))


def fig_lambda(tag):
    """lambda section: aligned Acc and dominance vs lambda."""
    response_style.apply()
    rows = load(tag)
    fig, ax = plt.subplots(figsize=(response_style.FIG_WIDTH, 6.0))
    groups = {}
    for r in rows:
        key = (_f(r["alpha"]), _f(r["Delta"]))
        groups.setdefault(key, []).append(r)
    for (a, d), rs in sorted(groups.items()):
        pts = [( _f(r["lambda_"]), _f(r["Acc"])) for r in rs
               if r.get("branch", "").startswith("aligned") and np.isfinite(_f(r["Acc"]))]
        pts = sorted(pts)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", ms=4.5,
                    label=fr"$\alpha={a:.1f},\Delta={d:g}$")
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel("aligned-branch clean Acc")
    handles, labels = ax.get_legend_handles_labels()
    fig.subplots_adjust(left=0.085, right=0.985, top=0.97, bottom=0.30)
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.02))
    out = IO.figure_dir("fig_lambda_section_E3")
    fig.savefig(os.path.join(out, "fig_lambda_section_E3.pdf"))
    fig.savefig(os.path.join(out, "fig_lambda_section_E3.png"), dpi=150)
    plt.close(fig)
    print("[fig] wrote", IO.rel(os.path.join(out, "fig_lambda_section_E3.pdf")))


def fig_reach(tag):
    """reachability: M_emp vs init type per point."""
    response_style.apply()
    rows = load(tag)
    fig, axes = plt.subplots(2, 3, figsize=(response_style.FIG_WIDTH, 7.0),
                             squeeze=False, sharex=True)
    pts = sorted({(_f(r["alpha"]), _f(r["Delta"])) for r in rows})
    for k, (ax, (a, d)) in enumerate(zip(axes.ravel(), pts)):
        inits = sorted({r["init"] for r in rows})
        for it in inits:
            sub = [r for r in rows
                   if abs(_f(r["alpha"]) - a) < 1e-9
                   and abs(_f(r["Delta"]) - d) < 1e-9 and r["init"] == it]
            M = [_f(r["M_emp"]) for r in sub]
            ax.plot(np.arange(len(M)) + 1, M, "o", ms=4.5, label=it)
        ax.axhline(0.05, color="k", ls="--", lw=0.8)
        ax.axhline(-0.05, color="k", ls="--", lw=0.8)
        ax.set_title(fr"$\alpha={a:.1f},\Delta={d:g}$")
        if k >= 3:
            ax.set_xlabel("repeat")
        ax.set_ylabel(r"$M_{\rm emp}$")
    axes[0, 0].legend(loc="best")
    fig.tight_layout()
    out = IO.figure_dir("fig_reachability_E3")
    fig.savefig(os.path.join(out, "fig_reachability_E3.pdf"))
    fig.savefig(os.path.join(out, "fig_reachability_E3.png"), dpi=160)
    plt.close(fig)
    print("[fig] wrote", IO.rel(os.path.join(out, "fig_reachability_E3.pdf")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m0", default="2026-12-02_m0")
    ap.add_argument("--phase-ad", default="2026-12-02_phase_ad")
    ap.add_argument("--phase-adf", default="2026-12-02_phase_adf")
    ap.add_argument("--lambda", dest="lam", default="2026-12-02_lambda")
    ap.add_argument("--reach", default="2026-12-02_reach")
    args = ap.parse_args()
    fig_m0(args.m0)
    fig_phase_ad(args.phase_ad)
    fig_phase_adf(args.phase_adf)
    fig_lambda(args.lam)
    fig_reach(args.reach)


if __name__ == "__main__":
    sys.exit(main())
