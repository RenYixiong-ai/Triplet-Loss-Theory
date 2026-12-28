"""Build the 2x3 RS order-parameter figure from saved data only.

Panels:  (a,d) M vs beta,  (b,e) Q (self-overlap) vs beta,  (c,f) q
(inter-replica overlap) vs beta.  Top row: the high-accuracy parameter point;
bottom row: the lower-accuracy point.  Every panel shows the accepted
independent restarts (light markers, tiny horizontal jitter), the same-branch
mean with +-1 sample standard deviation (initialisation spread, NOT a thermal
fluctuation or a confidence interval), the independently solved zero-T value
(dotted horizontal line, with a light band when the quadrature-order spread is
visible), and beta = 20 (dashed vertical line plus an emphasised marker).

Usage (from the task directory):
    python scripts/make_figure.py
"""
from __future__ import annotations

import sys

import numpy as np

import zt_common as Z

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

COLS = ("M", "Q", "q")
LABEL = {"M": r"$M$", "Q": r"$Q$ (self-overlap)", "q": r"$q$ (inter-replica)"}
ROW_COLOR = ("#1f4e9c", "#b3261e")
ZERO_COLOR = "0.15"
BETA20_COLOR = "0.45"
JITTER = 0.012           # decades of horizontal jitter (visual separation only)


def load():
    with np.load(Z.within(Z.DATA / "figure_data.npz"), allow_pickle=True) as d:
        return {k: d[k] for k in d.files}


def fmt_rel(v):
    if not np.isfinite(v):
        return "n/a"
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10.0 ** e
    return rf"{m:.1f}\times10^{{{e}}}"


def write_caption(data, betas, npts, ids, deltas, dfs):
    """Write output/caption.md from the same numbers that are plotted."""
    L = []
    L.append("# Caption for output/rs_zero_temperature_beta_convergence.pdf")
    L.append("")
    L.append("**Figure.** Replica-symmetric order parameters of the triplet-loss "
             "perceptron against the inverse temperature $\\beta$ (logarithmic "
             "axis) for two parameter points, together with the independently "
             "solved zero-temperature limit. Columns show the class-mean "
             "alignment $M$ (a, d), the self-overlap $Q$ (b, e) and the "
             "inter-replica overlap $q$ (c, f); rows correspond to the two "
             "points.")
    for r in range(npts):
        letters = [chr(ord('a') + r * 3 + j) for j in range(3)]
        acc20 = float(np.asarray(data['acc20_' + str(r)]).ravel()[0])
        acc0 = float(np.asarray(data['acc0_' + str(r)]).ravel()[0])
        k20 = float(np.asarray(data['kappa20_' + str(r)]).ravel()[0])
        k0 = float(np.asarray(data['kappa0_' + str(r)]).ravel()[0])
        rel = {k: float(np.asarray(data[k + '20_' + str(r)]).ravel()[0])
               for k in ('relM', 'relQ', 'relq', 'relchi')}
        dacc = float(np.asarray(data['dacc20_' + str(r)]).ravel()[0])
        dk = float(np.asarray(data['dkappa20_' + str(r)]).ravel()[0])
        natt = np.asarray(data['n_attempted_' + str(r)], dtype=float)
        nacc = np.asarray(data['n_accepted_' + str(r)], dtype=float)
        nfail = np.asarray(data['n_failed_' + str(r)], dtype=float)
        acc_txt = ', '.join(f'{int(a)}/{int(b)}' for a, b in zip(nacc, natt))
        beta_txt = ', '.join(f'{b:g}' for b in betas)
        L.append("")
        L.append(f"*Panels ({letters[0]})-({letters[2]})*: "
                 f"$\\Delta={deltas[r]:.2f}$, $d_{{\\rm F}}={dfs[r]:.1f}$, "
                 f"$\\alpha=0.3$, $m=1$, $\\lambda=0.8$, $\\tau=0.25$. "
                 f"At $\\beta=20$ this point has Acc $={acc20:.4f}$ "
                 f"($\\kappa={k20:.4f}$); the zero-temperature saddle has "
                 f"Acc $={acc0:.4f}$ ($\\kappa={k0:.4f}$), i.e. a change of "
                 f"{dacc:+.3f} percentage points and "
                 f"$\\Delta\\kappa={dk:+.2e}$. Restart acceptance at "
                 f"$\\beta$ = {beta_txt}: {acc_txt} "
                 f"({int(nfail.sum())} rejected runs in total, none of them "
                 f"entering any mean, standard deviation or line). "
                 f"$\\beta=20$ deviations from the zero-temperature values: "
                 f"$\\delta M={rel['relM']:.2e}$, $\\delta Q={rel['relQ']:.2e}$, "
                 f"$\\delta q={rel['relq']:.2e}$, $\\delta\\chi="
                 f"{rel['relchi']:.2e}$.")
    L.append("")
    L.append("**Markers.** Small filled circles: every independent cold restart "
             "that passed the final-state acceptance test (normalised map "
             "residual not larger than 1e-10 recomputed at the returned state, "
             "plus $Q\\ge q\\ge M^2$ and $\\chi>0$). Twenty restarts are "
             "launched at every $\\beta$ from one fixed, seed-recorded ensemble "
             "of initial states that is identical across $\\beta$ "
             "(config/config.json, restart_seed = 20260921); a horizontal "
             "jitter of at most 0.012 decades in $\\log_{10}\\beta$ (about 3 "
             "per cent) is added only so that "
             "coincident markers stay visible. Large circle with error bars: "
             "mean and $\\pm1$ sample standard deviation over the restarts of "
             "the branch that contains the previously reported $\\beta=20$ "
             "solution. This is the sensitivity to the initialisation, not a "
             "thermal fluctuation, an integration error or a confidence "
             "interval; because the fixed-point map is deterministic, restarts "
             "on one branch agree to solver precision (sample standard "
             "deviations of order 1e-12, hence invisible at the plotted scale; "
             "exact values in data/branch_stats.csv). A branch with a single "
             "accepted run would be reported with an unestimable standard "
             "deviation, and failed restarts are reported separately rather "
             "than interpolated.")
    L.append("")
    m0 = float(np.asarray(data['M0_0']).ravel()[0])
    q0a = float(np.asarray(data['q0_0']).ravel()[0])
    m1 = float(np.asarray(data['M0_1']).ravel()[0])
    q1 = float(np.asarray(data['q0_1']).ravel()[0])
    L.append("**Branches.** At zero temperature every one of the twenty restarts "
             "reaches the tracked saddle at the top-row point; at the bottom-row "
             "point nineteen do and one (the smallest-$M$ start) reaches a "
             "distinct $M=0$ saddle with a higher zero-temperature energy "
             "density ($e_0=0.495409$ against $0.337187$). The two are reported "
             "separately and are never averaged together, and the tracked branch "
             "is the one that contains the previously reported $\\beta=20$ "
             "solution. No finite-$\\beta$ free-energy comparison is made, so no "
             "thermodynamic preference is claimed there.")
    L.append("")
    L.append("**Zero-temperature reference.** Dotted horizontal lines: the "
             "$\\beta\\to\\infty$ saddle of the SAME $\\tau=0.25$ model, solved "
             "independently by the Moreau-envelope equations (not extrapolated "
             "from finite $\\beta$, and not the exact-ReLU $\\tau=0$ solution). "
             "At zero temperature $Q\\to q$, so both the $Q$ and the $q$ panel "
             "of a row use the same value "
             f"$q_\\infty={q0a:.5f}$ (top row) and $q_\\infty={q1:.5f}$ "
             "(bottom row); the corresponding $M_\\infty$ are "
             f"{m0:.5f} and {m1:.5f}. The grey band (where visible) is the "
             "zero-temperature quadrature-order spread, not an initialisation "
             "spread.")
    L.append("")
    L.append("**Axes.** Vertical dashed line and emphasised marker: "
             "$\\beta=20$, the value used by the manuscript. The vertical "
             "range is chosen per row because the two points have different "
             "scales; all ticks are printed, so the two rows can still be "
             "compared through the dotted zero-temperature lines and the "
             "annotated deviations. Connecting lines are drawn only as a "
             "visual guide between accepted means; no fit is implied.")
    L.append("")
    L.append("Generated by scripts/make_figure.py from data/figure_data.npz; "
             "the underlying per-run records, failure states and branch "
             "assignments are in data/finite_runs.csv, data/zeroT_runs.csv and "
             "data/branch_stats.csv.")
    p = Z.within(Z.OUT / "caption.md")
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p


def main():
    data = load()
    betas = np.asarray(data["betas"], dtype=float)
    npts = int(data["n_points"])
    ids = [str(s) for s in data["point_ids"]]
    deltas = np.asarray(data["point_delta"], dtype=float)
    dfs = np.asarray(data["point_dF"], dtype=float)

    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "dejavuserif",
        "font.size": 8.5, "axes.labelsize": 9.5, "axes.titlesize": 9.0,
        "legend.fontsize": 7.0, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "savefig.bbox": "tight", "axes.linewidth": 0.8,
    })
    fig, axes = plt.subplots(2, 3, figsize=(9.9, 5.6), constrained_layout=True,
                             sharex=True)

    xlo, xhi = betas.min() / 1.6, betas.max() * 1.6
    for row in range(npts):
        col = ROW_COLOR[row % len(ROW_COLOR)]
        acc20 = float(np.asarray(data["acc20_" + str(row)]).ravel()[0])
        natt_r = np.asarray(data["n_attempted_" + str(row)], dtype=float)
        nacc_r = np.asarray(data["n_accepted_" + str(row)], dtype=float)
        ntriv_r = np.asarray(data["n_trivial_" + str(row)], dtype=float)
        if np.all(nacc_r == natt_r) and not np.any(ntriv_r > 0):
            acc_txt = f"{int(natt_r[0])}/{int(natt_r[0])} restarts accepted"
        else:
            acc_txt = "accepted " + ", ".join(
                f"{int(a)}/{int(b)}" for a, b in zip(nacc_r, natt_r))
        relkey = {"M": "relM20_" + str(row), "Q": "relQ20_" + str(row),
                  "q": "relq20_" + str(row)}
        for j, obs in enumerate(COLS):
            ax = axes[row, j]
            ax.set_xscale("log")
            ax.set_xlim(xlo, xhi)
            ax.set_xticks(list(betas))
            ax.set_xticklabels([f"{b:g}" for b in betas])
            ax.xaxis.set_minor_formatter(ticker.NullFormatter())
            ax.tick_params(labelbottom=True)
            # ---- accepted independent restarts (tiny jitter, same branch)
            pts = np.asarray(data[f"{obs}_pts_{row}"], dtype=float)
            bidx = np.asarray(data[f"beta_idx_{row}"], dtype=float)
            ridx = np.asarray(data[f"restart_idx_{row}"], dtype=float)
            xj = np.array([betas[int(b)] for b in bidx], dtype=float) * \
                10.0 ** (JITTER * ((ridx % 5.0) - 2.0) / 2.0)
            ax.plot(xj, pts, "o", ms=2.6, mfc=col, mec=col, alpha=0.45,
                    mew=0.0, zorder=2, label="accepted restarts (same branch)")
            # ---- accepted restarts of OTHER branches (distinct marker)
            opts = np.asarray(data[f"{obs}_pts_other_{row}"], dtype=float)
            obidx = np.asarray(data[f"beta_idx_other_{row}"], dtype=float)
            if opts.size:
                oxj = np.array([betas[int(b)] for b in obidx], dtype=float)
                ax.plot(oxj, opts, "s", ms=3.4, mfc="none", mec="0.35", mew=0.7,
                        zorder=3, label="other branch")
            # ---- mean +- 1 sample s.d.
            mean = np.asarray(data[f"{obs}_mean_{row}"], dtype=float)
            std = np.asarray(data[f"{obs}_std_{row}"], dtype=float)
            ok = np.isfinite(mean)
            ax.plot(betas[ok], mean[ok], "-", color=col, lw=0.8, alpha=0.55,
                    zorder=3)
            ax.errorbar(betas[ok], mean[ok],
                        yerr=np.where(np.isfinite(std[ok]), std[ok], np.nan),
                        fmt="o", ms=4.2, color=col, mfc=col, mec="white", mew=0.6,
                        elinewidth=0.9, capsize=2.0, capthick=0.9, zorder=4,
                        label=r"mean $\pm$ 1 s.d. over restarts")
            # ---- zero-T reference (independently solved at the same tau)
            z0 = float(np.asarray(data[f"{obs}0_{row}"]).ravel()[0])
            prec = np.asarray(data[f"prec_worst_{row}"], dtype=float)
            spread = prec[-1] if np.isfinite(prec[-1]) else np.nan
            band = abs(z0) * spread if np.isfinite(spread) else 0.0
            if band > 0:
                ax.axhspan(z0 - band, z0 + band, color="0.55", alpha=0.30, lw=0,
                           zorder=1)
            ax.axhline(z0, color=ZERO_COLOR, lw=1.0, ls=":", zorder=3,
                       label=r"$\beta\to\infty$ (zero $T$)")
            # ---- beta = 20
            ax.axvline(20.0, color=BETA20_COLOR, lw=0.8, ls="--", zorder=1,
                       label=r"$\beta=20$")
            k = int(np.argmin(np.abs(betas - 20.0)))
            if np.isfinite(mean[k]):
                ax.plot([20.0], [mean[k]], "o", ms=7.2, mfc=col, mec="white",
                        mew=1.1, zorder=5)
                ax.annotate(r"$\beta=20$", xy=(20.0, mean[k]),
                            xytext=(6, 6), textcoords="offset points",
                            fontsize=7, color=BETA20_COLOR, zorder=6)
            # ---- y range is row specific (the two points have different
            #      scales); every tick is printed explicitly, see caption
            finite = np.concatenate([pts[np.isfinite(pts)],
                                     opts[np.isfinite(opts)], [z0]])
            lo, hi = float(np.min(finite)), float(np.max(finite))
            pad = 0.12 * (hi - lo) if hi > lo else max(1e-6, 0.02 * abs(hi))
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xlabel(r"$\beta$" if row == npts - 1 else "")
            ax.set_ylabel(LABEL[obs])
            ax.tick_params(length=2.6)
            # ---- panel label + row parameters, as a title (never occludes data)
            title = "(" + chr(ord("a") + row * 3 + j) + ") " + obs
            if j == 0:
                title += ("\n"
                          rf"$\Delta={deltas[row]:.2f}$, "
                          rf"$d_{{\rm F}}={dfs[row]:.1f}$, "
                          rf"$\mathrm{{Acc}}_{{\beta=20}}={acc20:.4f}$, "
                          + f"n={int(nacc_r[0])}/{int(natt_r[0])}")
            ax.set_title(title, loc="left")
            # ---- annotations placed on the far side of the zero-T line
            ylo, yhi = ax.get_ylim()
            yfrac = (z0 - ylo) / (yhi - ylo) if yhi > ylo else 0.5
            rel = float(np.asarray(data[relkey[obs]]).ravel()[0])
            if yfrac > 0.65:                       # line near the top
                ax.text(0.03, yfrac - 0.03,
                        rf"$\beta\to\infty$: {obs}$_\infty={z0:.5f}$",
                        transform=ax.transAxes, ha="left", va="top",
                        fontsize=7, color="0.25", zorder=7)
                ax.text(0.97, 0.055,
                        rf"$\beta=20$: $\delta_{{{obs}}}={fmt_rel(rel)}$",
                        transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=7, color="0.25", zorder=7,
                        bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.0))
            else:                                  # line near the bottom
                ax.text(0.03, yfrac + 0.035,
                        rf"$\beta\to\infty$: {obs}$_\infty={z0:.5f}$",
                        transform=ax.transAxes, ha="left", va="bottom",
                        fontsize=7, color="0.25", zorder=7)
                ax.text(0.97, 0.945,
                        rf"$\beta=20$: $\delta_{{{obs}}}={fmt_rel(rel)}$",
                        transform=ax.transAxes, ha="right", va="top",
                        fontsize=7, color="0.25", zorder=7,
                        bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.0))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False,
               handlelength=1.8, columnspacing=1.6)

    cap = write_caption(data, betas, npts, ids, deltas, dfs)
    print("wrote", cap)
    out = Z.within(Z.OUT / "rs_zero_temperature_beta_convergence")
    fig.savefig(str(out) + ".pdf")
    fig.savefig(str(out) + ".png", dpi=400)
    print("saved", out.with_suffix(".pdf"), "and", out.with_suffix(".png"))
    for row in range(npts):
        print(f"row {row}: {ids[row]} Delta={deltas[row]} dF={dfs[row]} "
              f"Acc20={float(np.asarray(data['acc20_' + str(row)]).ravel()[0]):.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
