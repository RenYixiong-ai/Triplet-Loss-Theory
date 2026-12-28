"""e2_make_figure.py -- figures for R1-M1 (E2).  Reads saved tables only.

Outputs (new files only), each as .pdf + .png:
  figure/E2_zero_temperature/fig2_zero_temperature_E2/     Fig. 2(d)-(f) with beta=inf overlay
  figure/E2_zero_temperature/fig5_small_dF_temperature_E2/ Fig. 5 analogue at small d_F
  figure/E2_zero_temperature/fig7_zero_temperature_E2/     Fig. 7 three-way comparison
  figure/E2_zero_temperature/fig8_zero_temperature_E2/     Fig. 8 independent RS layers
  figure/E2_zero_temperature/diagnostics_certify_E2/       quadrature certification spread

Usage: python scripts/e2_make_figure.py --date 2026-11-18
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

import e2_io as IO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402

import e2_summarize as S                            # noqa: E402

CREF = ["#009E73", "#0072B2", "#D55E00", "#CC79A7", "#E69F00"]


def segments(xs, ys, maxgap=0.65):
    """Split a curve where consecutive d_F values are farther apart than maxgap
    (no interpolation across failed points)."""
    seg_x, seg_y = [], []
    for x, y in zip(xs, ys):
        if seg_x and (x - seg_x[-1]) > maxgap:
            yield seg_x, seg_y
            seg_x, seg_y = [], []
        seg_x.append(x); seg_y.append(y)
    if seg_x:
        yield seg_x, seg_y
CMAP5 = {0.3: "#0072B2", 0.4: "#009E73", 0.5: "#E69F00",
         0.6: "#D55E00", 0.7: "#CC79A7"}
C_INF = "#D55E00"
C_20 = "#0072B2"


def _save(fig, fig_id, name="fig"):
    d = IO.figure_dir(fig_id)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(d, name + "." + ext), dpi=200,
                    bbox_inches="tight")
    plt.close(fig)
    print("[fig] %s/%s.{pdf,png}" % (IO.rel(d), name))


def load_zt_merged(date):
    zt, _ = S.load_zt(date)
    legacy = S.load_legacy_zeroT()
    d = dict(legacy)
    d.update(zt)
    return d


def load_csv(name):
    p = IO.data_path(name)
    if not os.path.exists(p):
        raise SystemExit("missing table: " + IO.rel(p))
    _, rows = IO.read_csv(p)
    return rows


# ---------------------------------------------------------------------------
def fig2(date):
    rows = load_csv("comparison_recomputed.csv")
    panels = [("Acc_20", "Acc_inf", "Accuracy"), ("Dm2_20", "Dm2_inf", r"$D_-^2$"),
              ("Dp2_20", "Dp2_inf", r"$D_+^2$")]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4), constrained_layout=True)
    dels = [0.3, 0.4, 0.5, 0.6, 0.7]
    for ax, (f20, finf, lbl) in zip(axes, panels):
        for D in dels:
            sub = [r for r in rows if abs(float(r["alpha"]) - 0.3) < 1e-9
                   and abs(float(r["Delta"]) - D) < 1e-9]
            if not sub:
                continue
            sub.sort(key=lambda r: float(r["dF"]))
            f = [float(r["dF"]) for r in sub]
            y20 = [float(r[f20]) for r in sub]
            yin = [float(r[finf]) for r in sub]
            ok = [i for i in range(len(f)) if np.isfinite(y20[i]) and np.isfinite(yin[i])]
            f = [f[i] for i in ok]; y20 = [y20[i] for i in ok]; yin = [yin[i] for i in ok]
            for k, (sx, sy) in enumerate(segments(f, y20)):
                ax.plot(sx, sy, "-", color=CMAP5[D], lw=1.6,
                        label=(r"$\Delta=%.1f$, $\beta=20$" % D if k == 0 else None))
            for sx, sy in segments(f, yin):
                ax.plot(sx, sy, ":", color=CMAP5[D], lw=1.6)
        ax.set_xlabel(r"$d_{\rm F}$")
        ax.set_ylabel(lbl)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=6.4, ncol=2, loc="lower right")
    fig.suptitle(r"Fig. 2(d)--(f) analogue: $\beta=20$ (solid) vs $\beta\to\infty$ (dotted),"
                 r" $\alpha=0.3$, $\tau=0.25$", fontsize=9)
    _save(fig, "fig2_zero_temperature_E2", "fig2_zero_temperature_E2")


def fig5(date):
    rows = load_csv("ladder_summary_%s.csv" % date)
    dels = sorted({float(r["Delta"]) for r in rows})
    dfs = sorted({float(r["dF"]) for r in rows})
    betas = sorted({float(r["beta"]) for r in rows})
    cols = [("M_mean", "M"), ("Q_mean", "Q"), ("q_mean", "q")]
    fig, axes = plt.subplots(len(dels), 3, figsize=(10.2, 2.6 * len(dels)),
                             constrained_layout=True, squeeze=False)
    for i, D in enumerate(dels):
        for j, (key, lbl) in enumerate(cols):
            ax = axes[i][j]
            for k, f in enumerate(dfs):
                sub = [r for r in rows if abs(float(r["Delta"]) - D) < 1e-9
                       and abs(float(r["dF"]) - f) < 1e-9]
                sub.sort(key=lambda r: float(r["beta"]))
                if not sub:
                    continue
                ax.plot([float(r["beta"]) for r in sub], [float(r[key]) for r in sub],
                        "-o", ms=3, lw=1.3, label=r"$d_{\rm F}=%.1f$" % f)
                inf = float(sub[0][{"M_mean": "M_inf", "Q_mean": "q_inf",
                                    "q_mean": "q_inf"}[key]])
                if np.isfinite(inf):
                    ax.axhline(inf, color="0.35", ls=":", lw=1.1)
            ax.axvline(20.0, color="0.5", ls="--", lw=1.0)
            ax.set_xlabel(r"$\beta$")
            ax.set_ylabel(lbl)
            if j == 0:
                ax.legend(fontsize=6.5, loc="best")
            ax.grid(alpha=0.25)
            ax.set_title(r"$\Delta=%.1f$" % D if j == 1 else "", fontsize=8)
    fig.suptitle(r"Fig. 5 analogue at small $d_{\rm F}$: dotted = $\beta\to\infty$,"
                 r" dashed = $\beta=20$", fontsize=9)
    _save(fig, "fig5_small_dF_temperature_E2", "fig5_small_dF_temperature_E2")


def fig7(date):
    zt = load_zt_merged(date)
    b20, _ = S.load_beta20()
    gauss = S.load_gaussian()
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.4), constrained_layout=True)
    alphas = [0.3, 1.2]
    panel = [("Acc", "Accuracy", "Acc"), ("Dm2", r"$D_-^2$", "Dm2"),
             ("Dp2", r"$D_+^2$", "Dp2")]
    for i, a in enumerate(alphas):
        for j, (name, lbl, _k) in enumerate(panel):
            ax = axes[i][j]
            for D, col in [(0.3, "#0072B2"), (0.6, "#D55E00")]:
                pts20 = sorted([(v["dF"], v[name]) for k, v in b20.items()
                                if k[0] == a and abs(k[1] - D) < 1e-9])
                if pts20:
                    ax.plot([p[0] for p in pts20], [p[1] for p in pts20], "-",
                            color=col, lw=1.4,
                            label=r"RS $\beta=20$, $\Delta=%.1f$" % D)
                ptsinf = sorted([(v["dF"], v["Acc" if name == "Acc" else
                                   ("Dm2" if name == "Dm2" else "Dp2")])
                                 for k, v in zt.items()
                                 if k[0] == a and abs(k[1] - D) < 1e-9])
                if ptsinf:
                    for sx, sy in segments([p[0] for p in ptsinf],
                                           [p[1] for p in ptsinf]):
                        ax.plot(sx, sy, ":", lw=1.6, color=col, zorder=4)
                    ax.plot([p[0] for p in ptsinf], [p[1] for p in ptsinf], "o",
                            ms=5.0, mfc="white", mew=1.3, color=col, zorder=5,
                            label=r"RS $\beta\to\infty$, $\Delta=%.1f$" % D)
                optp = sorted([(k[3], v[name if name == "Acc" else
                                  ("Dm2" if name == "Dm2" else "Dp2")])
                               for k, v in gauss.items()
                               if k[0] == a and abs(k[1] - D) < 1e-9 and k[2] == 500.0])
                if optp:
                    ax.plot([p[0] for p in optp], [p[1] for p in optp], "x",
                            ms=3.2, color=col, label="opt. $N=500$")
            ax.set_xlabel(r"$d_{\rm F}$")
            ax.set_ylabel(lbl)
            ax.grid(alpha=0.25)
            if i == 0 and j == 0:
                ax.legend(fontsize=5.6, ncol=3)
            if j == 1:
                ax.set_title(r"$\alpha=%.1f$" % a, fontsize=9)
    fig.suptitle(r"Fig. 7 three-way: optimized models (x) vs RS $\beta=20$ (solid)"
                 r" vs RS $\beta\to\infty$ (open circles); $\tau=0.25$, $m=1$, $\lambda=0.8$",
                 fontsize=8.6)
    _save(fig, "fig7_zero_temperature_E2", "fig7_zero_temperature_E2")


def fig8(date):
    sys.path.insert(0, IO.repo_path("fig", "continuous_attack_robustness_geometry", "scripts"))
    from gaussian_attack import analytic_layer, rs_R1_from_marginal   # noqa: E402
    zt = load_zt_merged(date)
    b20, _ = S.load_beta20()
    margins = [0.0, 1.5, 3.0, 4.5]
    eps = np.arange(0.0, 1.0001, 0.02)
    sig = np.arange(0.0, 6.0001, 0.05)
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.2), constrained_layout=True)
    cols = [("Acc", "Accuracy"), ("Dminus2", r"$D_-^2$"), ("Dplus2", r"$D_+^2$")]
    for j, (key, lbl) in enumerate(cols):
        ax = axes[0][j]
        for f in margins:
            z = zt.get((0.3, 0.6, round(f, 4)))
            b = b20.get((0.3, 0.6, round(f, 4)))
            if z is None or b is None:
                continue
            col = CREF[margins.index(f) % len(CREF)]
            lay20 = analytic_layer(b["M"], b["Q"], float(rs_R1_from_marginal(b["M"], b["Q"])),
                                   0.6, 1.0, eps, sig)
            layinf = analytic_layer(z["M"], z["q"], float(rs_R1_from_marginal(z["M"], z["q"])),
                                    0.6, 1.0, eps, sig)
            ax.plot(sig, lay20["gaussian"][key], "--", color=col, lw=1.2,
                    label=r"$d_{\rm F}=%.1f$, $\beta=20$" % f)
            ax.plot(sig, layinf["gaussian"][key], "-", color=col, lw=1.5,
                    label=r"$d_{\rm F}=%.1f$, $\beta\to\infty$" % f)
        ax.set_xlabel(r"$\sigma$")
        ax.set_ylabel(lbl)
        ax.grid(alpha=0.25)
        if j == 0:
            ax.legend(fontsize=6.0)
            ax.set_title("Gaussian noise", fontsize=9)
        ax2 = axes[1][j]
        for f in margins:
            z = zt.get((0.3, 0.6, round(f, 4)))
            b = b20.get((0.3, 0.6, round(f, 4)))
            if z is None or b is None:
                continue
            col = CREF[margins.index(f) % len(CREF)]
            lay20 = analytic_layer(b["M"], b["Q"], float(rs_R1_from_marginal(b["M"], b["Q"])),
                                   0.6, 1.0, eps, sig)
            layinf = analytic_layer(z["M"], z["q"], float(rs_R1_from_marginal(z["M"], z["q"])),
                                    0.6, 1.0, eps, sig)
            ax2.plot(eps, lay20["fgsm"][key], "--", color=col, lw=1.2)
            ax2.plot(eps, layinf["fgsm"][key], "-", color=col, lw=1.5)
        ax2.set_xlabel(r"$\epsilon$")
        ax2.set_ylabel(lbl)
        ax2.grid(alpha=0.25)
        if j == 0:
            ax2.set_title("FGSM", fontsize=9)
    fig.suptitle(r"Fig. 8 independent RS layers: $\beta=20$ (dashed) vs $\beta\to\infty$ (solid),"
                 r" $\alpha=0.3$, $\Delta=0.6$, $\tau=0.25$; $R_1$ from Eq. (48)", fontsize=9)
    _save(fig, "fig8_zero_temperature_E2", "fig8_zero_temperature_E2")


def fig_certify(date):
    p = IO.data_path("certify_summary_%s.csv" % date)
    if not os.path.exists(p):
        print("[fig] no certification table, skipped")
        return
    _, rows = IO.read_csv(p)
    obs = ["M", "q", "chi", "Acc", "Dm2", "Dp2"]
    pts = sorted({(float(r["Delta"]), float(r["dF"])) for r in rows})
    fig, ax = plt.subplots(figsize=(7.2, 3.4), constrained_layout=True)
    width = 0.8 / len(pts)
    for i, (D, f) in enumerate(pts):
        vals = []
        for o in obs:
            m = [r for r in rows if abs(float(r["Delta"]) - D) < 1e-9
                 and abs(float(r["dF"]) - f) < 1e-9 and r["observable"] == o]
            vals.append(float(m[0]["rng"]) if m else np.nan)
        ax.bar(np.arange(len(obs)) + i * width, [float(v) for v in vals], width,
               label=r"$\Delta=%.1f$, $d_{\rm F}=%.1f$" % (D, f))
    ax.set_xticks(np.arange(len(obs)) + 0.4 - width / 2)
    ax.set_xticklabels(obs)
    ax.set_ylabel("spread across independent node sets")
    ax.set_yscale("log")
    ax.legend(fontsize=6.5)
    ax.grid(alpha=0.25, axis="y")
    fig.suptitle("Quadrature certification: spread over 3 independent node sets", fontsize=9)
    _save(fig, "diagnostics_certify_E2", "diagnostics_certify_E2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    args = ap.parse_args()
    for fn in (fig2, fig5, fig7, fig8, fig_certify):
        try:
            fn(args.date)
        except SystemExit as exc:
            print("[fig] %s skipped: %s" % (fn.__name__, exc))
        except Exception as exc:
            print("[fig] %s FAILED: %s: %s" % (fn.__name__, type(exc).__name__, exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
