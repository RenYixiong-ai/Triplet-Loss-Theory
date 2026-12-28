"""plot_at_boundary.py -- Fig. 2 with the AT boundary + AT phase diagrams (task 1).

Inputs : data/at_boundary_fig2_grid.csv, data/at_boundary_fig2_contour.csv,
         data/at_alpha_scan.csv, data/at_line_delta_at_vs_alpha.csv
         (read-only) data/datasets/theory_phase/*.json  -- the source data of the
         main-text Fig. 2 (alpha = 2, lambda = 0.05, beta = 20 legacy grid)
Outputs: figures/fig2_with_at_boundary.pdf
         figures/at_phase_alpha_grid.pdf
         figures/at_line_vs_alpha.pdf
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_style as ps  # noqa: E402

PROJ = os.path.dirname(ps.ROOT)
LEGACY_FIG2 = os.path.join(PROJ, "data", "datasets", "theory_phase")


def load_fig2_legacy():
    rows = []
    for f in sorted(glob.glob(os.path.join(LEGACY_FIG2, "*.json"))):
        try:
            j = json.load(open(f))
        except Exception:
            continue
        p, r = j.get("params", {}), j.get("results", {})
        if not p or not r:
            continue
        rows.append((p.get("dF"), p.get("delta"), r.get("acc"), r.get("D_inter"),
                     r.get("D_intra")))
    df = pd.DataFrame(rows, columns=["dF", "delta", "acc", "D_inter", "D_intra"])
    return df.groupby(["dF", "delta"]).mean().reset_index()


def contour_from(df, lam=None):
    sub = df if lam is None else df[np.isclose(df["lam"], lam)]
    dF = np.sort(sub["dF"].unique())
    dl = np.sort(sub["delta"].unique())
    grid = sub.pivot_table(index="delta", columns="dF", values="lamAT").reindex(
        index=dl, columns=dF).values
    return dF, dl, grid


def main():
    fig2_path = os.path.join(ps.DATA, "at_boundary_fig2_grid.csv")
    legacy = load_fig2_legacy() if os.path.isdir(LEGACY_FIG2) else None
    if os.path.exists(fig2_path):
        at = pd.read_csv(fig2_path)
        at = at[at["status"] == "converged"]
        lam_grid = sorted(at["lam"].unique())
        # --- Fig. 2 + AT overlay (use the lambda of the Fig. 2 source data) ---
        lam_use = lam_grid[0]
        dF, dl, z = contour_from(at, lam_use)
        fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5))
        if legacy is not None:
            ldf = legacy[(legacy["dF"] <= dF.max() + 0.01) &
                         (legacy["delta"] <= dl.max() + 0.01)]
            piv = {c: ldf.pivot(index="delta", columns="dF", values=c) for c in
                   ("acc", "D_inter", "D_intra")}
            for ax, (col, lab, vmin, vmax) in zip(axes, [
                    ("acc", "Accuracy", 0.5, 1.0), ("D_inter", r"$D_-$", 0.5, 2.0),
                    ("D_intra", r"$D_+$", 0.0, 1.0)]):
                p = piv[col]
                dv = p.columns.to_numpy(float)
                dlv = p.index.to_numpy(float)
                im = ax.imshow(p.values, origin="lower", aspect="auto",
                               extent=[dv.min(), dv.max(), dlv.min(), dlv.max()],
                               cmap="viridis", vmin=vmin, vmax=vmax,
                               interpolation="nearest")
                ax.contour(dF, dl, z, levels=[0.0], colors="w", linewidths=1.6)
                ax.contour(dF, dl, z, levels=[0.0], colors="k", linewidths=0.8)
                if np.any(z < 0):
                    ax.contourf(dF, dl, z, levels=[-1e9, 0.0], colors="none",
                                hatches=["////"], alpha=0.0)
                ax.set_xlabel(r"$d_{\rm F}$")
                ax.set_ylabel(r"$\Delta$")
                ax.set_title(lab, fontsize=10)
                fig.colorbar(im, ax=ax, shrink=0.9)
        else:
            for ax in axes:
                ax.contour(dF, dl, z, levels=[0.0], colors="k")
                ax.set_xlabel(r"$d_{\rm F}$")
                ax.set_ylabel(r"$\Delta$")
        fig.suptitle("Main-text Fig. 2 panels (legacy Monte-Carlo RS data, "
                     + ps.params_label(m=1, beta=20, lam=lam_use, tau=0.25, alpha=2)
                     + ") with the AT replicon boundary "
                     + r"$\lambda_{\rm AT}=0$ (white/black line; hatched = $\lambda_{\rm AT}<0$)",
                     fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, 0.9])
        ps.save(fig, "fig2_with_at_boundary.pdf")

        # --- AT phase diagrams for the alpha set ---
        al = os.path.join(ps.DATA, "at_alpha_scan.csv")
        if os.path.exists(al):
            aa = pd.read_csv(al)
            aa = aa[aa["status"] == "converged"]
            alphas = sorted(aa["alpha"].unique())
            n = len(alphas)
            fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.1), sharey=True)
            if n == 1:
                axes = [axes]
            norm = TwoSlopeNorm(vmin=-5, vcenter=0, vmax=5)
            for ax, a in zip(axes, alphas):
                dFa, dla, zz = contour_from(aa, None) if False else (None, None, None)
                sub = aa[np.isclose(aa["alpha"], a)]
                dFa = np.sort(sub["dF"].unique())
                dla = np.sort(sub["delta"].unique())
                zz = sub.pivot_table(index="delta", columns="dF", values="lamAT") \
                    .reindex(index=dla, columns=dFa).values
                im = ax.imshow(np.clip(zz, -5, 5), origin="lower", aspect="auto",
                               extent=[dFa.min(), dFa.max(), dla.min(), dla.max()],
                               cmap="coolwarm", norm=norm)
                if np.nanmin(zz) <= 0 <= np.nanmax(zz):
                    ax.contour(dFa, dla, zz, levels=[0.0], colors="k", linewidths=1.1)
                ax.set_title(rf"$\alpha={a:g}$", fontsize=10)
                ax.set_xlabel(r"$d_{\rm F}$")
            axes[0].set_ylabel(r"$\Delta$")
            fig.colorbar(im, ax=axes.tolist(), shrink=0.9).set_label(r"$\lambda_{\rm AT}$")
            fig.suptitle("AT replicon eigenvalue on the " + r"$(d_{\rm F},\Delta)$"
                         + " plane, " + ps.params_label(m=1, beta=20, lam=0.8, tau=0.25)
                         + "; black line: " + r"$\lambda_{\rm AT}=0$", fontsize=8)
            fig.tight_layout(rect=[0, 0, 1, 0.9])
            ps.save(fig, "at_phase_alpha_grid.pdf")

            # --- AT line vs alpha ---
            cf = os.path.join(ps.DATA, "at_line_delta_at_vs_alpha.csv")
            if os.path.exists(cf):
                cc = pd.read_csv(cf).dropna(subset=["Delta_AT"])
                fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
                for a, s in cc.groupby("alpha"):
                    s = s.sort_values("dF")
                    axes[0].plot(s["dF"], s["Delta_AT"], "-o", ms=3, label=rf"$\alpha={a:g}$")
                axes[0].set_xlabel(r"$d_{\rm F}$")
                axes[0].set_ylabel(r"$\Delta_{\rm AT}(d_{\rm F})$")
                axes[0].legend(fontsize=7)
                fr = []
                for a, s in aa.groupby("alpha"):
                    fr.append((a, float((s["lamAT"] < 0).mean())))
                axes[1].plot([f[0] for f in fr], [f[1] for f in fr], "-o", color="crimson")
                axes[1].set_xlabel(r"$\alpha$")
                axes[1].set_ylabel("RS-unstable area fraction")
                for ax in axes:
                    ax.grid(alpha=0.25)
                fig.suptitle("AT boundary evolution with " + r"$\alpha$" + ": "
                             + ps.params_label(m=1, beta=20, lam=0.8, tau=0.25)
                             + r"; left: $\Delta_{\rm AT}(d_{\rm F})$ contour, "
                             "right: fraction of the grid with " + r"$\lambda_{\rm AT}<0$",
                             fontsize=8)
                fig.tight_layout(rect=[0, 0, 1, 0.88])
                ps.save(fig, "at_line_vs_alpha.pdf")
    else:
        print("at_boundary_fig2_grid.csv not available yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
