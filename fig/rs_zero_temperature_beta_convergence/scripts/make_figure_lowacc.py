"""Build the low-accuracy figure: three rows (M, Q, q) and one COLUMN PER
PARAMETER POINT (eight points whose beta = 20 clean accuracy is close to
0.8, 0.7, 0.6 and 0.5, two points per target).

Each panel shows the accepted independent restarts (small markers with a tiny
horizontal jitter), the same-branch mean with +-1 sample standard deviation,
the independently solved zero-temperature value (dotted line, with the
quadrature-order spread as a light band) and beta = 20 (dashed vertical line,
emphasised marker).

Column background and header report the integral-precision verdict of this
run: a light red column is a point whose quadrature ladder did NOT satisfy the
1e-3 order-stability criterion, i.e. a point for which the finite-beta values
are not resolved; its markers are drawn open and the drift is quoted in the
header.  Nothing is interpolated, smoothed or branch-merged.

Usage (from the task directory):
    python scripts/make_figure_lowacc.py
"""
from __future__ import annotations

import sys

import numpy as np

import zt_common as Z

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

ROWS = ("M", "Q", "q")
YLABEL = {"M": r"$M$", "Q": r"$Q$ (self-overlap)",
          "q": r"$q$ (inter-replica)"}
OK_FACE = "#eef7f0"
BAD_FACE = "#fdeeee"
COLOR = "#1f4e9c"
BAD_COLOR = "#b3261e"
ZERO_COLOR = "0.15"
BETA20_COLOR = "0.45"
JITTER = 0.012
DRIFT_TOL = 1e-3


def load():
    with np.load(Z.within(Z.DATA / "figure_data_lowacc.npz"), allow_pickle=True) as d:
        return {k: d[k] for k in d.files}


def fmt_rel(v):
    if not np.isfinite(v):
        return "n/a"
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    return rf"{v / 10.0 ** e:.1f}\times10^{{{e}}}"


def write_caption(data, betas, npts, ids, deltas, dfs, drift, resolved):
    """Caption for the low-accuracy figure, generated from the plotted numbers."""
    L = ["# Caption for output/rs_low_accuracy_beta_convergence.pdf", ""]
    L.append("**Figure.** Same protocol and same conventions as "
             "output/rs_zero_temperature_beta_convergence.pdf, applied to eight "
             "parameter points whose beta = 20 clean accuracy lies near 0.8, 0.7, "
             "0.6 and 0.5 (two points per target). The layout is three rows "
             "(M, Q, q) and ONE COLUMN PER POINT; panels are lettered column by "
             "column, so (a)-(c) are the first point, (d)-(f) the second, and so "
             "on up to (v)-(x). All points share alpha = 0.3, m = 1, "
             "lambda = 0.8, tau = 0.25 and d_F = 2.0; only Delta changes, from "
             "0.70 to 1.30. Twenty independent cold restarts were launched at "
             "every beta (5, 10, 20, 40, 80) from the same seed-recorded "
             "ensemble as the main figure, and the zero-temperature reference of "
             "each point was solved independently at the same tau = 0.25.")
    L.append("")
    L.append("| column | panels | point | Delta | d_F | Acc(beta=20) | "
             "worst quadrature drift | verdict |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for j in range(npts):
        letters = "(" + chr(ord("a") + 3 * j) + ")-(" + chr(ord("a") + 3 * j + 2) + ")"
        acc20 = float(np.asarray(data["acc20_" + str(j)]).ravel()[0])
        L.append("| {n} | {l} | {i} | {d:.2f} | {f:.1f} | {a:.3f} | {g:.2e} | {v} |".format(
            n=j + 1, l=letters, i=ids[j], d=deltas[j], f=dfs[j], a=acc20,
            g=drift[j], v=("resolved" if resolved[j] else "NOT RESOLVED")))
    L.append("")
    L.append("**Colour coding.** A light red column is a point whose quadrature "
             "ladder did not satisfy the PLAN section 5.1 order-stability "
             "criterion (worst relative change over M, Q, q, chi between the two "
             "highest ladder rungs below 1e-3). EVERY column of this figure fails "
             "that criterion: the worst drift is 3e-03 to 3e-02, i.e. one to two "
             "orders of magnitude above the threshold, so none of the finite-beta "
             "values shown here may be quoted as converged. This is the known "
             "limitation of tensor-product Gauss-Hermite quadrature in the "
             "low-accuracy region (fig/rs_alpha_0p3/logs/quadrature_convergence.md "
             "and logs/candidate_point_diagnostics.md), NOT a physical statement, "
             "and no smoothing, interpolation or branch merging is applied. "
             "Failed restarts are excluded from every mean, standard deviation and "
             "line and are counted in data/branch_stats_lowacc.csv.")
    L.append("")
    L.append("**Markers.** Every accepted state is one independent cold restart "
             "that passed the final-state acceptance test (normalised map "
             "residual not larger than 1e-10 recomputed at the returned state, "
             "plus Q >= q >= M^2 and chi > 0), with a horizontal jitter of at "
             "most 0.012 decades in log10(beta). Accepted states are clustered "
             "jointly over all beta values of a column (tolerance 1e-6 in "
             "M, Q, q, chi) because the per-beta cluster labels are not "
             "comparable; red open circles joined by a thin line are the largest "
             "such cluster (the tracked branch, with its per-beta mean and +-1 "
             "sample standard deviation), and grey open squares are all other "
             "accepted states. The decisive feature of this figure is that the "
             "accepted states do NOT form branches that continue across beta: at "
             "every beta the eight restarts of a column land on up to eight "
             "different saddles, and the tracked cluster usually contains points "
             "at only part of the beta range. The spread between markers "
             "therefore measures the sensitivity to the initialisation (many "
             "coexisting solutions of the discretised saddle equations), not a "
             "thermal fluctuation and not a confidence interval.")
    L.append("")
    L.append("**Zero-temperature reference.** Dotted horizontal lines: the "
             "beta -> infinity saddle of the same tau = 0.25 model, solved "
             "independently by the Moreau-envelope equations; the light band is "
             "the zero-temperature quadrature-order spread. At zero temperature "
             "Q -> q, so the Q and q panels of a column use the same q_inf.")
    L.append("")
    L.append("**Axes.** Logarithmic beta axis with the five ticks 5, 10, 20, 40, "
             "80; the dashed vertical line and the emphasised marker mark "
             "beta = 20. Vertical ranges differ between columns because the "
             "order parameters differ by more than an order of magnitude across "
             "the set; all ticks are printed. Annotated delta values are "
             "|O(beta=20) - O_inf| / |O_inf| from the representative accepted "
             "saddles listed in data/beta20_vs_zeroT_lowacc.csv.")
    L.append("")
    L.append("Generated by scripts/make_figure_lowacc.py from "
             "data/figure_data_lowacc.npz; per-run records, failure states and "
             "branch assignments are in data/finite_runs_lowacc.csv, "
             "data/zeroT_runs_lowacc.csv and data/branch_stats_lowacc.csv.")
    p = Z.within(Z.OUT / "caption_lowacc.md")
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p


def main():
    data = load()
    betas = np.asarray(data["betas"], dtype=float)
    npts = int(data["n_points"])
    deltas = np.asarray(data["point_delta"], dtype=float)
    dfs = np.asarray(data["point_dF"], dtype=float)
    ids = [str(s) for s in data["point_ids"]]
    drift = np.asarray(data["prec_point_worst"], dtype=float)
    resolved = drift <= DRIFT_TOL

    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "dejavuserif",
        "font.size": 7.0, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
        "legend.fontsize": 7.0, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "savefig.bbox": "tight", "axes.linewidth": 0.6,
    })
    fig, axes = plt.subplots(3, npts, figsize=(16.5, 6.2), sharex=True,
                             constrained_layout=True)
    xlo, xhi = betas.min() / 1.7, betas.max() * 1.7

    for j in range(npts):
        acc20 = float(np.asarray(data["acc20_" + str(j)]).ravel()[0])
        relkey = {"M": "relM20_" + str(j), "Q": "relQ20_" + str(j),
                  "q": "relq20_" + str(j)}
        face = OK_FACE if resolved[j] else BAD_FACE
        for row, obs in enumerate(ROWS):
            ax = axes[row, j]
            ax.set_facecolor(face)
            ax.set_xscale("log")
            ax.set_xlim(xlo, xhi)
            ax.set_xticks(list(betas))
            ax.set_xticklabels([f"{b:g}" for b in betas])
            ax.xaxis.set_minor_formatter(ticker.NullFormatter())
            ax.tick_params(labelbottom=(row == 2), length=2.0)

            # ---- all accepted states of this column, clustered JOINTLY across
            # beta: per-beta cluster labels are not comparable, so branch
            # identity is established once for the whole column and the tracked
            # branch (the most populated one) is the only one connected by a line.
            aM = np.asarray(data["all_M_" + str(j)], dtype=float)
            aQ = np.asarray(data["all_Q_" + str(j)], dtype=float)
            aq = np.asarray(data["all_q_" + str(j)], dtype=float)
            achi = np.asarray(data["all_chi_" + str(j)], dtype=float)
            ab = np.asarray(data["all_beta_" + str(j)], dtype=float).astype(int)
            ar = np.asarray(data["all_restart_" + str(j)], dtype=float)
            val = {"M": aM, "Q": aQ, "q": aq}[obs]
            n_all = aM.size
            parent = list(range(n_all))

            def _find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            for i2 in range(n_all):
                for k2 in range(i2 + 1, n_all):
                    v1 = np.array([aM[i2], aQ[i2], aq[i2], achi[i2]])
                    v2 = np.array([aM[k2], aQ[k2], aq[k2], achi[k2]])
                    if np.max(np.abs(v1 - v2) / (1.0 + np.maximum(v1, v2))) <= 1e-6:
                        r1, r2 = _find(i2), _find(k2)
                        if r1 != r2:
                            parent[r2] = r1
            labels, seen = np.zeros(n_all, dtype=int), {}
            for i2 in range(n_all):
                r = _find(i2)
                if r not in seen:
                    seen[r] = len(seen)
                labels[i2] = seen[r]
            counts = {}
            for l in labels:
                counts[l] = counts.get(l, 0) + 1
            tracked = max(counts, key=lambda l: (counts[l], -l)) if counts else -1
            sel = labels == tracked
            xall = np.array([betas[b] for b in ab], dtype=float) * \
                10.0 ** (JITTER * ((ar % 5.0) - 2.0) / 2.0)
            if sel.any():
                ax.plot(xall[sel], val[sel], "o", ms=2.2,
                        mfc="none" if not resolved[j] else COLOR, mec=BAD_COLOR,
                        mew=0.7, alpha=0.8, zorder=3,
                        label=("tracked branch (quadrature not converged)"
                               if not resolved[j] else "accepted restarts (tracked branch)"))
            if (~sel).any():
                ax.plot(xall[~sel], val[~sel], "s", ms=2.4, mfc="none", mec="0.35",
                        mew=0.6, zorder=4, label="other accepted branches")
            # ---- per-beta mean +- 1 s.d. of the tracked branch, connected only
            # within that branch
            mean = np.full(betas.size, np.nan)
            std = np.full(betas.size, np.nan)
            for bi in range(betas.size):
                m = sel & (ab == bi)
                if m.any():
                    mean[bi] = float(np.mean(val[m]))
                    if m.sum() > 1:
                        std[bi] = float(np.std(val[m], ddof=1))
            ok = np.isfinite(mean)
            if ok.sum() > 1:
                ax.plot(betas[ok], mean[ok], "-",
                        color=COLOR if resolved[j] else BAD_COLOR,
                        lw=0.8, alpha=0.7, zorder=2)
            ax.errorbar(betas[ok], mean[ok],
                        yerr=np.where(np.isfinite(std[ok]), std[ok], np.nan),
                        fmt="o", ms=3.2,
                        mfc=COLOR if resolved[j] else "white",
                        mec="white" if resolved[j] else BAD_COLOR, mew=0.8,
                        color=COLOR if resolved[j] else BAD_COLOR,
                        elinewidth=0.7, capsize=1.4, capthick=0.7, zorder=5,
                        label=r"tracked-branch mean $\pm$ 1 s.d.")

            # ---- zero-temperature reference: the branch closest to the tracked
            # branch at the largest beta that has one
            ztM = np.asarray(data["zt_M_" + str(j)], dtype=float)
            ztq = np.asarray(data["zt_q_" + str(j)], dtype=float)
            ztchi = np.asarray(data["zt_chi_" + str(j)], dtype=float)
            z0 = np.nan
            if sel.any() and ztM.size:
                bi_last = int(ab[sel].max())
                mlast = sel & (ab == bi_last)
                ref = np.array([aM[mlast].mean(), aq[mlast].mean(), achi[mlast].mean()])
                cand = np.stack([ztM, ztq, ztchi], axis=1)
                d = np.max(np.abs(cand - ref) / (1.0 + np.maximum(np.abs(cand),
                                                                  np.abs(ref))),
                           axis=1)
                kk = int(np.argmin(d))
                z0 = float({"M": ztM, "Q": ztq, "q": ztq}[obs][kk])
            opts = val[~sel] if (~sel).any() else np.array([])
            pts = val[sel] if sel.any() else np.array([])
            prec = np.asarray(data["prec_worst_" + str(j)], dtype=float)
            spread = prec[-1] if np.isfinite(prec[-1]) else np.nan
            band = abs(z0) * spread if np.isfinite(spread) else 0.0
            if np.isfinite(z0) and band > 0:
                ax.axhspan(z0 - band, z0 + band, color="0.55", alpha=0.35, lw=0,
                           zorder=1)
            if np.isfinite(z0):
                ax.axhline(z0, color=ZERO_COLOR, lw=0.9, ls=":", zorder=2,
                           label=r"$\beta\to\infty$ (zero $T$)")
            ax.axvline(20.0, color=BETA20_COLOR, lw=0.7, ls="--", zorder=1,
                       label=r"$\beta=20$")
            k = int(np.argmin(np.abs(betas - 20.0)))
            if np.isfinite(mean[k]):
                ax.plot([20.0], [mean[k]], "o", ms=5.0,
                        mfc=COLOR if resolved[j] else "white",
                        mec="white" if resolved[j] else BAD_COLOR, mew=1.0,
                        zorder=6)

            vals = [a[np.isfinite(a)] for a in
                    (np.asarray(pts, dtype=float).ravel(),
                     np.asarray(opts, dtype=float).ravel(),
                     np.asarray([z0], dtype=float))]
            finite = np.concatenate(vals) if any(v.size for v in vals) \
                else np.array([])
            if finite.size:
                lo, hi = float(np.min(finite)), float(np.max(finite))
                pad = 0.12 * (hi - lo) if hi > lo else max(1e-6, 0.05 * abs(hi))
                ax.set_ylim(lo - pad, hi + pad)
            else:
                ax.text(0.5, 0.5, "no accepted saddle", transform=ax.transAxes,
                        ha="center", va="center", fontsize=6.5, color=BAD_COLOR,
                        zorder=9)
            ax.set_ylabel(YLABEL[obs] if j == 0 else "")
            ax.set_xlabel(r"$\beta$" if row == 2 else "")

            letter = chr(ord("a") + 3 * j + row)
            ax.text(0.04, 0.955, "(" + letter + ")", transform=ax.transAxes,
                    ha="left", va="top", fontsize=7.5, fontweight="bold",
                    zorder=8, bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.9))
            rel = float(np.asarray(data[relkey[obs]]).ravel()[0])
            ylo, yhi = ax.get_ylim()
            yfrac = ((z0 - ylo) / (yhi - ylo)
                     if (np.isfinite(z0) and yhi > ylo) else 0.5)
            if not np.isfinite(z0):
                pass
            elif yfrac > 0.65:
                ax.text(0.05, yfrac - 0.03, obs + r"$_\infty$=" + f"{z0:.4f}",
                        transform=ax.transAxes, ha="left", va="top", fontsize=6.2,
                        color="0.25", zorder=8)
                ax.text(0.96, 0.06, r"$\delta$=" + fmt_rel(rel),
                        transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=6.2, color="0.25", zorder=8,
                        bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.8))
            else:
                ax.text(0.05, yfrac + 0.035, obs + r"$_\infty$=" + f"{z0:.4f}",
                        transform=ax.transAxes, ha="left", va="bottom",
                        fontsize=6.2, color="0.25", zorder=8)
                ax.text(0.96, 0.94, r"$\delta$=" + fmt_rel(rel),
                        transform=ax.transAxes, ha="right", va="top",
                        fontsize=6.2, color="0.25", zorder=8,
                        bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.8))
            if row == 0:
                status = "resolved" if resolved[j] else "NOT converged"
                ax.set_title("(" + letter + ")  " + ids[j] + "\n"
                             + rf"$\Delta={deltas[j]:.2f}$, $d_{{\rm F}}={dfs[j]:.1f}$"
                             + "\n" + rf"$\mathrm{{Acc}}_{{20}}={acc20:.3f}$"
                             + "  [" + status + "]",
                             loc="left",
                             color="black" if resolved[j] else BAD_COLOR)

    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=5, frameon=False,
               handlelength=1.6, columnspacing=1.4)
    cap = write_caption(data, betas, npts, ids, deltas, dfs, drift, resolved)
    print("wrote", cap)
    out = Z.within(Z.OUT / "rs_low_accuracy_beta_convergence")
    fig.savefig(str(out) + ".pdf")
    fig.savefig(str(out) + ".png", dpi=400)
    print("saved", out.with_suffix(".pdf"), "and", out.with_suffix(".png"))
    print("resolved columns:", [ids[j] for j in range(npts) if resolved[j]])
    print("unresolved columns:", [ids[j] for j in range(npts) if not resolved[j]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
