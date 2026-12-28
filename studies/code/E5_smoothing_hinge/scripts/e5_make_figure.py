"""e5_make_figure.py -- E5 (R2-Q8) figures from the summary tables.

Produces (figure/E5_smoothing_hinge/):
  fig_tau_sensitivity_E5.pdf   M, q, kappa, Acc, Dm2 vs tau (log x), one line
                               per (Delta, dF); tau=0.25 (manuscript value)
                               marked with a vertical line.
  fig_tau_zero_limit_E5.pdf    representative points: small-tau sequence plus
                               the tau=0 exact-hinge point; dF=0 rows carry the
                               zero-weight annotation (Acc=1/2 tie rule).
  fig_dF0_degeneracy_E5.pdf    dF=0: q vs tau against the Lemma-2 bound
                               2 alpha tau ln2 / lambda (dashed), and Acc vs
                               tau showing the non-uniform limit.

Usage:
  python scripts/e5_make_figure.py
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

import e5_io as IO
import response_style

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

SUM = IO.data_path("2026-11-19_summary")


def load(name):
    p = os.path.join(SUM, name)
    if not os.path.exists(p):
        return []
    with open(p) as fh:
        first = fh.readline()
        if first.startswith("# "):
            fh.seek(len(first))
        else:
            fh.seek(0)
        return list(csv.DictReader(fh))


def _f(x, nan=np.nan):
    try:
        v = float(x)
        return v if v == v else nan
    except Exception:
        return nan


TAUS = [0.5, 0.25, 0.1, 0.05, 0.02]
ALPHA, LAM, M, DELTA_REF = 0.3, 0.8, 1.0, 0.6


def fig_tau_sensitivity():
    rows = load("tau_sensitivity.csv")
    if not rows:
        return None
    obs = ["M", "q", "kappa", "Acc", "Dm2"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    axes = axes.ravel()
    cmap = plt.get_cmap("tab10")
    colors = {}
    for r in rows:
        D, f = r["Delta"], r["dF"]
        if (D, f) not in colors:
            colors[(D, f)] = cmap(len(colors) % 10)
    for ax, o in zip(axes, obs):
        for r in rows:
            xs, ys = [], []
            for t in TAUS:
                v = _f(r.get("%s_t%s" % (o, t)))
                if v == v:
                    xs.append(t)
                    ys.append(v)
            if len(xs) >= 2:
                ax.plot(xs, ys, "o-", ms=3, lw=1.0,
                        color=colors[(r["Delta"], r["dF"])],
                        label=r"$\Delta$=%s, $d_F$=%s" % (r["Delta"], r["dF"]))
        ax.set_xscale("log")
        ax.axvline(0.25, color="gray", ls=":", lw=1.0)
        ax.set_title(o)
        ax.grid(alpha=0.3)
        if o == "Dm2":
            ax.legend(fontsize=5, ncol=2)
    axes[-1].axis("off")
    fig.suptitle(r"E5 $\tau$-sensitivity at $\beta\to\infty$ "
                 r"($\alpha=0.3$, $m=1$, $\lambda=0.8$; dotted: manuscript $\tau=0.25$)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = IO.figure_dir("fig_tau_sensitivity_E5")
    fig.savefig(os.path.join(out, "fig_tau_sensitivity_E5.pdf"))
    fig.savefig(os.path.join(out, "fig_tau_sensitivity_E5.png"), dpi=150)
    plt.close(fig)
    return out


def fig_tau_zero_limit():
    ev = load("exact_vs_smalltau.csv")
    ts = load("tau_sensitivity.csv")
    if not ev:
        return None
    ts_by = {}
    for r in ts:
        ts_by[(r["Delta"], r["dF"])] = r
    rep = [r for r in ev if (r["Delta"], r["dF"])
           in {("0.6", "0.5"), ("0.6", "1.0"), ("0.6", "2.0"), ("0.6", "4.0"),
               ("0.3", "1.0"), ("0.3", "4.0")}]
    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, r in enumerate(rep):
        D, f = r["Delta"], r["dF"]
        trow = ts_by.get((D, f))
        c = cmap(i % 10)
        xs, ms, acs = [], [], []
        if trow:
            for t in TAUS:
                mv = _f(trow.get("M_t%s" % t))
                av = _f(trow.get("Acc_t%s" % t))
                if mv == mv:
                    xs.append(t)
                    ms.append(mv)
                    acs.append(av)
        if len(xs) >= 2:
            axes[0].plot(xs, ms, "o-", ms=3, lw=1.0, color=c)
            axes[1].plot(xs, acs, "o-", ms=3, lw=1.0, color=c)
        axes[0].plot([0.0], [_f(r["M"])], "s", ms=6, color=c,
                     label=r"$\Delta$=%s, $d_F$=%s" % (D, f))
        axes[1].plot([0.0], [_f(r["Acc"])], "s", ms=6, color=c)
    axes[0].set_xlabel(r"$\tau$")
    axes[0].set_ylabel(r"$M$")
    axes[0].set_title(r"small-$\tau$ sequence $\to$ exact hinge ($M$)")
    axes[1].set_xlabel(r"$\tau$")
    axes[1].set_ylabel(r"clean accuracy")
    axes[1].set_title(r"small-$\tau$ sequence $\to$ exact hinge (Acc)")
    axes[0].legend(fontsize=6)
    axes[0].grid(alpha=0.3)
    axes[1].grid(alpha=0.3)
    fig.suptitle(r"E5 exact-hinge ($\tau=0$) reference at representative points "
                 r"($\beta\to\infty$, $\alpha=0.3$)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = IO.figure_dir("fig_tau_zero_limit_E5")
    fig.savefig(os.path.join(out, "fig_tau_zero_limit_E5.pdf"))
    fig.savefig(os.path.join(out, "fig_tau_zero_limit_E5.png"), dpi=150)
    plt.close(fig)
    return out


def fig_dF0_degeneracy():
    d0 = load("dF0_report.csv")
    if not d0:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    taus = np.array([0.02, 0.05, 0.1, 0.25, 0.5])
    bound = 2.0 * ALPHA * taus * np.log(2.0) / LAM
    axes[0].plot(taus, bound, "k--", lw=1.2, label=r"Lemma 2 bound $2\alpha\tau\ln2/\lambda$")
    for D in ("0.3", "0.6"):
        xs, qs, ac = [], [], []
        for r in d0:
            if r["Delta"] != D:
                continue
            t = _f(r["tau"])
            if t == t:
                xs.append(t)
                qs.append(_f(r["q"]))
                ac.append(_f(r["Acc"]))
        if xs:
            order = np.argsort(xs)
            xs = np.array(xs)[order]
            qs = np.array(qs)[order]
            ac = np.array(ac)[order]
            axes[0].plot(xs, qs, "o-", ms=4, label=r"$\Delta$=%s (RS tracked branch)" % D)
            axes[1].plot(xs, ac, "o-", ms=4, label=r"$\Delta$=%s" % D)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"$\tau$")
    axes[0].set_ylabel(r"$q$ (self overlap)")
    axes[0].set_title(r"$d_F=0$: weight norm shrinks as $\tau\to0$")
    axes[0].legend(fontsize=7)
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"$\tau$")
    axes[1].set_ylabel("clean accuracy")
    axes[1].set_title(r"$d_F=0$: accuracy does NOT tend to the tie-rule value $1/2$")
    axes[1].axhline(0.5, color="gray", ls=":", lw=1.0)
    axes[1].annotate(r"exact hinge ($\tau=0$): $w=0$, Acc=1/2 (tie rule)",
                     xy=(0.55, 0.08), xycoords="axes fraction", fontsize=8)
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(r"E5 $d_F=0$ zero-weight degeneracy ($\beta\to\infty$, $\alpha=0.3$, $\lambda=0.8$)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = IO.figure_dir("fig_dF0_degeneracy_E5")
    fig.savefig(os.path.join(out, "fig_dF0_degeneracy_E5.pdf"))
    fig.savefig(os.path.join(out, "fig_dF0_degeneracy_E5.png"), dpi=150)
    plt.close(fig)
    return out


def fig_r2q8_response():
    """Two-panel figure for the R2-Q8 reply letter.

    (a) clean accuracy vs tau (beta->inf) at representative (Delta, dF);
    (b) tau->0 vs the exact hinge at representatives (squares at tau=0).
    Legends sit BELOW the axes (outside the plot area); titles use only
    standard mathtext symbols (Delta, tau, beta, to).
    """
    ts = load("tau_sensitivity.csv")
    ev = load("exact_vs_smalltau.csv")
    if not ts:
        return None
    ts_by = {(r["Delta"], r["dF"]): r for r in ts}
    ev_by = {(r["Delta"], r["dF"]): r for r in ev}

    cmap = plt.get_cmap("tab10")

    def darker(c, factor=0.82):
        """Return a deeper version of a colour (full opacity in the plot)."""
        r, g, b = matplotlib.colors.to_rgb(c)
        return (r * factor, g * factor, b * factor)

    labels = {
        ("0.3", "0.5"): r"$\Delta=0.3,\ d_F=0.5$",
        ("0.6", "0.0"): r"$\Delta=0.6,\ d_F=0$",
        ("0.6", "0.5"): r"$\Delta=0.6,\ d_F=0.5$",
        ("0.6", "1.0"): r"$\Delta=0.6,\ d_F=1$",
        ("0.6", "2.0"): r"$\Delta=0.6,\ d_F=2$",
        ("0.6", "4.0"): r"$\Delta=0.6,\ d_F=4$",
        ("0.3", "1.0"): r"$\Delta=0.3,\ d_F=1$",
        ("0.3", "2.0"): r"$\Delta=0.3,\ d_F=2$",
        ("0.3", "4.0"): r"$\Delta=0.3,\ d_F=4$",
        ("0.6", "0.1"): r"$\Delta=0.6,\ d_F=0.1$",
    }
    style = {
        ("0.3", "0.5"): (darker(cmap(0)), "o"),
        ("0.6", "0.0"): (darker(cmap(1)), "s"),
        ("0.6", "0.5"): (darker(cmap(3)), "^"),
        ("0.6", "1.0"): (darker(cmap(4)), "D"),
        ("0.6", "2.0"): (darker(cmap(5)), "v"),
        ("0.6", "4.0"): (darker(cmap(6)), "P"),
        ("0.3", "1.0"): (darker(cmap(2)), "s"),
        ("0.3", "2.0"): (darker(cmap(7)), "^"),
        ("0.3", "4.0"): (darker(cmap(9)), "P"),
        ("0.6", "0.1"): (darker(cmap(8)), "v"),
    }

    with plt.rc_context(response_style.STYLE):
        fig, (axa, axb) = plt.subplots(1, 2, figsize=(response_style.FIG_WIDTH, 5.8))

        def acc_series(k, ax, taus, alpha=1.0, zorder=3):
            r = ts_by.get(k)
            if r is None:
                return None
            xs, ys = [], []
            for t in taus:
                v = _f(r.get("Acc_t%s" % t))
                if v == v:
                    xs.append(t)
                    ys.append(v)
            if len(xs) < 2:
                return None
            c, m = style[k]
            ax.plot(xs, ys, "-", lw=1.3, color=c, alpha=alpha, zorder=zorder - 1)
            ax.plot(xs, ys, m, ms=4.5, color=c, alpha=alpha, zorder=zorder)
            return xs

        # ---- (a) tau sensitivity ------------------------------------------------
        for k in [("0.3", "0.5"), ("0.6", "0.0"), ("0.6", "0.5"), ("0.6", "1.0"),
                  ("0.6", "2.0"), ("0.6", "4.0")]:
            xs = acc_series(k, axa, TAUS)
            if xs is not None:
                c, m = style[k]
                axa.plot([], [], m + "-", color=c, ms=4.5, lw=1.3,
                         label=labels[k])
        axa.axvline(0.25, color="#333333", ls=":", lw=1.0, zorder=1)
        axa.set_xscale("log")
        axa.set_xlabel(r"$\tau$")
        axa.set_ylabel("clean accuracy")
        axa.set_title(r"(a)  $\tau$-dependence at $\beta\to\infty$")
        axa.set_ylim(0.858, 1.004)
        axa.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)

        # ---- (b) tau -> 0 vs exact hinge ----------------------------------------
        for k in [("0.3", "0.5"), ("0.3", "1.0"), ("0.3", "2.0"), ("0.3", "4.0"),
                  ("0.6", "0.1")]:
            xs = acc_series(k, axb, (0.5, 0.25, 0.1, 0.05, 0.02))
            e = ev_by.get(k)
            if e is None or _f(e["Acc"]) != _f(e["Acc"]):
                continue
            c, m = style[k]
            axb.plot([0.0], [_f(e["Acc"])], "s", ms=6, mec="white", mew=0.7,
                     color=c, zorder=4)
            axb.plot([], [], m + "-", color=c, ms=4.5, lw=1.3, label=labels[k])
        axb.plot([], [], "s", ms=6, mec="white", mew=0.7, color="#555555",
                 label=r"$\tau=0$ (exact hinge)")
        axb.annotate(r"$2.8$ pp", xy=(0.0, 0.8667), xytext=(0.008, 0.885),
                     fontsize=11.3, color=style[("0.6", "0.1")][0],
                     arrowprops=dict(arrowstyle="->", lw=0.7,
                                     color=style[("0.6", "0.1")][0]))
        axb.set_xlabel(r"$\tau$")
        axb.set_ylabel("clean accuracy")
        axb.set_title(r"(b)  $\tau\to0$ vs the exact hinge")
        axb.set_ylim(0.858, 1.004)
        axb.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)

        fig.subplots_adjust(left=0.075, right=0.99, top=0.93, bottom=0.40,
                            wspace=0.30)
        out = IO.figure_dir("fig_r2q8_response_E5")
        fig.savefig(os.path.join(out, "fig_r2q8_response_E5.pdf"))
        fig.savefig(os.path.join(out, "fig_r2q8_response_E5.png"), dpi=200)
        plt.close(fig)
        return out


def main():
    made = []
    for fn in (fig_tau_sensitivity, fig_tau_zero_limit, fig_dF0_degeneracy):
        try:
            out = fn()
            if out:
                made.append(IO.rel(out))
                print("[e5-fig] wrote", IO.rel(out))
        except Exception as exc:
            print("[e5-fig] SKIP %s: %s" % (fn.__name__, exc))
    if not made:
        print("[e5-fig] no summary tables found yet -- run e5_summarize.py first")
    return 0


if __name__ == "__main__":
    sys.exit(main())
