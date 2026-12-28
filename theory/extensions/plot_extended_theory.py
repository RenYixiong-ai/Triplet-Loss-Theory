import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "fig"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 11, "mathtext.fontset": "cm"})


def read_csv(path: str) -> list[dict[str, str]]:
    with (DATA_DIR / path).open() as f:
        return list(csv.DictReader(f))


def plot_small_alpha_at() -> None:
    rows = read_csv("extended_at_grid.csv")
    line_path = DATA_DIR / "at_line_points.csv"
    line_rows = read_csv("at_line_points.csv") if line_path.exists() else []
    d_vals = sorted({float(r["dF"]) for r in rows})
    a_vals = sorted({float(r["alpha"]) for r in rows})
    z = np.full((len(a_vals), len(d_vals)), np.nan)
    for r in rows:
        i = a_vals.index(float(r["alpha"]))
        j = d_vals.index(float(r["dF"]))
        z[i, j] = float(r["lambdaAT"])

    fig, ax = plt.subplots(figsize=(6.2, 3.8), constrained_layout=True)
    im = ax.imshow(
        z,
        origin="lower",
        aspect="auto",
        extent=[min(d_vals), max(d_vals), min(a_vals), max(a_vals)],
        cmap="viridis",
    )
    ax.contour(d_vals, a_vals, z, levels=[0.0], colors="white", linewidths=1.5)
    if line_rows:
        line_rows = sorted(line_rows, key=lambda r: float(r["dF"]))
        ax.plot(
            [float(r["dF"]) for r in line_rows],
            [float(r["alphaAT"]) for r in line_rows],
            color="red",
            lw=2.0,
            marker="o",
            ms=3.0,
            label=r"AT line $\lambda_{\rm AT}=0$",
        )
        ax.legend(frameon=True, loc="upper right")
    ax.set_xlabel(r"$d_{\rm F}$")
    ax.set_ylabel(r"$\alpha$")
    ax.set_title(r"AT stability: $\lambda_{\rm AT}(d_{\rm F},\alpha)$")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"$\lambda_{\rm AT}$")
    fig.savefig(FIG_DIR / "extended_at_small_alpha.pdf")
    fig.savefig(FIG_DIR / "at_line_expanded_phase_diagram.pdf")
    plt.close(fig)


def plot_theory_large_df() -> None:
    rows = [r for r in read_csv("extended_rs_scan.csv") if abs(float(r["alpha"]) - 1.0) < 1e-12]
    rows.sort(key=lambda r: float(r["dF"]))
    d = np.array([float(r["dF"]) for r in rows])
    acc = np.array([float(r["accuracy"]) for r in rows])
    dplus = np.sqrt(np.maximum(0.0, [float(r["Dplus2"]) for r in rows]))
    dminus = np.sqrt(np.maximum(0.0, [float(r["Dminus2"]) for r in rows]))
    gap = dminus**2 - dplus**2

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), constrained_layout=True)
    axes[0].plot(d, acc, "o-", color="#2ca02c", label="RS accuracy")
    axes[0].axvline(4.0, color="0.35", ls="--", lw=1.2, label=r"$d_{\rm F}=4$")
    axes[0].set_xlabel(r"$d_{\rm F}$")
    axes[0].set_ylabel("accuracy")
    axes[0].set_ylim(0.45, 1.02)
    axes[0].legend(frameon=False)

    axes[1].plot(d, dplus, "o-", color="#1f77b4", label=r"$D_+$")
    axes[1].plot(d, dminus, "s-", color="#d62728", label=r"$D_-$")
    axes[1].plot(d, gap, "^-", color="#9467bd", label=r"$D_-^2-D_+^2$")
    axes[1].axhline(4.0, color="0.5", ls=":", lw=1.0, label=r"distance bound $4$")
    axes[1].axvline(4.0, color="0.35", ls="--", lw=1.2)
    axes[1].set_xlabel(r"$d_{\rm F}$")
    axes[1].set_ylabel("distance or squared gap")
    axes[1].legend(frameon=False)
    fig.savefig(FIG_DIR / "theory_large_dF_saturation.pdf")
    plt.close(fig)


def plot_rfot_scan() -> None:
    rows = read_csv("extended_1rsb_scan.csv")
    d = np.array([float(r["dF"]) for r in rows])
    delta = np.array([float(r["bestDeltaPsiE"]) for r in rows])
    fig, ax = plt.subplots(figsize=(5.4, 3.3), constrained_layout=True)
    ax.plot(d, delta, "o-", color="#9467bd")
    ax.axhline(0.0, color="0.35", ls="--", lw=1.2)
    ax.set_xlabel(r"$d_{\rm F}$")
    ax.set_ylabel(r"best $\Delta\Psi_E$")
    ax.set_title(r"restricted 1RSB scan")
    fig.savefig(FIG_DIR / "extended_1rsb_scan.pdf")
    plt.close(fig)


def main() -> None:
    plot_small_alpha_at()
    plot_theory_large_df()
    plot_rfot_scan()
    print("wrote fig/extended_at_small_alpha.pdf")
    print("wrote fig/theory_large_dF_saturation.pdf")
    print("wrote fig/extended_1rsb_scan.pdf")


if __name__ == "__main__":
    main()
