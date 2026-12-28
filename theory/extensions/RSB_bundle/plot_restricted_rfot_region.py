from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

import plot_rsb_stability_phase as rs


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIG = ROOT / "fig"
DATA.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

ALPHA = 0.6
D_F = 2.0
DELTA = 0.55
X_VALUES = np.linspace(0.2, 0.95, 26)
RHO_VALUES = np.linspace(0.02, 0.90, 30)
OUT_CSV = DATA / "restricted_rfot_region_grid.csv"
OUT_FIG = FIG / "restricted_rfot_region.pdf"
SCORE_DEFINITION = "split_x1_reference"


def one_rsb_restricted_energy(
    M: float,
    q: float,
    Q: float,
    d_f: float,
    delta: float,
    alpha: float,
    x: float,
    rho: float,
) -> float:
    r_jump = rho * (q - Q)
    q0 = Q
    q1 = Q + r_jump
    if not (0.0 < x <= 1.0 and 0.0 <= q0 <= q1 <= q):
        return np.nan

    sqrt_q0 = np.sqrt(max(q0, 1.0e-12))
    sqrt_q10 = np.sqrt(max(q1 - q0, 1.0e-12))
    sqrt_private = np.sqrt(max(q - q1, 1.0e-12))
    value = 0.0
    for y1 in (1, -1):
        y = np.array([y1, -y1, y1], dtype=float)
        mean = rs.M0 * y * M
        for v, wv_raw in zip(rs.GRID3, rs.WEIGHT3):
            wv = 0.5 * float(wv_raw)
            block_sum = 0.0
            for r_vec, wr_raw in zip(rs.GRID3, rs.WEIGHT3):
                z = mean + delta * (
                    sqrt_q0 * v[None, :]
                    + sqrt_q10 * r_vec[None, :]
                    + sqrt_private * rs.GRID3
                )
                h = rs.local_quantities(z, d_f)[0]
                inner = float(np.sum(rs.WEIGHT3 * np.exp(np.clip(-rs.BETA * h, -700.0, 700.0))))
                block_sum += float(wr_raw) * inner**x
            value += wv * np.log(max(block_sum, 1.0e-300))
    return alpha * value / x


def compute_scan(force: bool = False) -> pd.DataFrame:
    if OUT_CSV.exists() and not force:
        df = pd.read_csv(OUT_CSV)
        if (
            set(["x", "rho", "deltaPsiE"]).issubset(df.columns)
            and len(df) == len(X_VALUES) * len(RHO_VALUES)
            and "scoreDefinition" in df.columns
            and set(df["scoreDefinition"].dropna()) == {SCORE_DEFINITION}
        ):
            return df

    init = np.array([0.35, 1.0, 0.08, 0.25, 0.7, -0.05], dtype=float)
    sol = rs.solve_rs(D_F, DELTA, ALPHA, init)
    if sol["status"] == "failed":
        raise RuntimeError("representative RS saddle did not converge")

    M, q, Q = float(sol["M"]), float(sol["q"]), float(sol["Q"])
    split_references = {
        float(rho): one_rsb_restricted_energy(M, q, Q, D_F, DELTA, ALPHA, 1.0, float(rho))
        for rho in RHO_VALUES
    }

    rows = []
    for x in X_VALUES:
        for rho in RHO_VALUES:
            energy = one_rsb_restricted_energy(M, q, Q, D_F, DELTA, ALPHA, float(x), float(rho))
            split_reference = split_references[float(rho)]
            delta_psi = float(energy - split_reference)
            if 0.0 < delta_psi < 1.0e-12:
                delta_psi = 0.0
            rows.append(
                {
                    "alpha": ALPHA,
                    "dF": D_F,
                    "Delta": DELTA,
                    "M": M,
                    "q": q,
                    "Q": Q,
                    "lambdaAT": sol["lambdaAT"],
                    "x": float(x),
                    "rho": float(rho),
                    "r": float(rho * (q - Q)),
                    "deltaPsiE": delta_psi,
                    "scoreDefinition": SCORE_DEFINITION,
                }
            )
            print(f"x={x:.3f} rho={rho:.3f} deltaPsiE={delta_psi:.6g}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    return df


def plot_scan(df: pd.DataFrame) -> None:
    pivot = (
        df.pivot_table(index="rho", columns="x", values="deltaPsiE", aggfunc="mean")
        .sort_index()
        .sort_index(axis=1)
    )
    x_vals = pivot.columns.to_numpy(float)
    rho_vals = pivot.index.to_numpy(float)
    z = pivot.to_numpy(float)

    vmin = min(-1.0e-4, float(np.nanmin(z)))
    fig, ax = plt.subplots(figsize=(5.2, 4.0), constrained_layout=True)
    im = ax.imshow(
        z,
        origin="lower",
        aspect="auto",
        extent=[x_vals.min(), x_vals.max(), rho_vals.min(), rho_vals.max()],
        cmap="viridis",
        norm=Normalize(vmin=vmin, vmax=0.0),
    )
    if np.nanmin(z) <= 0.0 <= np.nanmax(z):
        ax.contour(x_vals, rho_vals, z, levels=[0.0], colors="k", linewidths=1.2)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$\rho=r/(q-Q)$")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"$\Delta\Psi_E$")
    fig.savefig(OUT_FIG)
    print(f"wrote {OUT_CSV}")
    print(f"wrote {OUT_FIG}")


if __name__ == "__main__":
    scan = compute_scan(force=False)
    plot_scan(scan)
