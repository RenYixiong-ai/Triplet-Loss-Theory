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

DELTA = 0.55
ALPHAS = np.linspace(0.0, 1.0, 20)
DF_VALUES = np.linspace(1.0, 4.0, 50)
X_VALUES = (0.35, 0.55, 0.75, 0.95)
RHO_VALUES = (0.05, 0.25, 0.45, 0.65, 0.85)
OUT_CSV = DATA / "rfot_model_scan.csv"
OUT_FIG = FIG / "rfot_model_scan.pdf"
RFOT_TOL = 1.0e-3
SCORE_DEFINITION = "split_x1_reference"


def alpha_label(alpha: float) -> str:
    return "0" if abs(alpha) < 1.0e-12 else f"{alpha:.2f}".rstrip("0").rstrip(".")


def solve_main_line(alpha: float) -> list[dict]:
    if abs(alpha) < 1.0e-12:
        q = 1.0 / (rs.BETA * rs.LAMBDA)
        return [
            {
                "status": "alpha_zero",
                "dF": float(d_f),
                "alpha": 0.0,
                "M": 0.0,
                "q": q,
                "Q": 1.0e-12,
                "Mh": 0.0,
                "qh": 0.0,
                "Qh": 0.0,
                "lambdaAT": (rs.BETA * rs.LAMBDA) ** 2,
            }
            for d_f in DF_VALUES
        ]

    init = np.array([0.35, 1.0, 0.08, 0.25, 0.7, -0.05], dtype=float)
    rows = []
    for d_f in DF_VALUES:
        sol = rs.solve_rs(float(d_f), DELTA, float(alpha), init)
        if sol["status"] == "failed":
            rows.append({"alpha": alpha, "dF": d_f, "status": "failed"})
            continue
        init = np.array([sol["M"], sol["q"], sol["Q"], sol["Mh"], sol["qh"], sol["Qh"]], dtype=float)
        rows.append(sol)
    return rows


def restricted_inner_matrix(
    M: float,
    q: float,
    Q: float,
    d_f: float,
    delta: float,
    rho: float,
    y1: int,
) -> np.ndarray:
    r_jump = rho * (q - Q)
    q0 = Q
    q1 = Q + r_jump
    if not (0.0 <= q0 <= q1 <= q):
        return np.full((len(rs.GRID3), len(rs.GRID3)), np.nan)

    sqrt_q0 = np.sqrt(max(q0, 1.0e-12))
    sqrt_q10 = np.sqrt(max(q1 - q0, 1.0e-12))
    sqrt_private = np.sqrt(max(q - q1, 1.0e-12))
    y = np.array([y1, -y1, y1], dtype=float)
    mean = rs.M0 * y * M
    z = mean + delta * (
        sqrt_q0 * rs.GRID3[:, None, None, :]
        + sqrt_q10 * rs.GRID3[None, :, None, :]
        + sqrt_private * rs.GRID3[None, None, :, :]
    )
    h = rs.local_quantities(z.reshape(-1, 3), d_f)[0].reshape(
        len(rs.GRID3), len(rs.GRID3), len(rs.GRID3)
    )
    boltz = np.exp(np.clip(-rs.BETA * h, -700.0, 700.0))
    return np.tensordot(boltz, rs.WEIGHT3, axes=([2], [0]))


def restricted_energy_from_inner(alpha: float, inner_by_y: list[np.ndarray], x: float) -> float:
    if abs(alpha) < 1.0e-12:
        return 0.0
    value = 0.0
    for inner in inner_by_y:
        block_sum = np.maximum(inner**x @ rs.WEIGHT3, 1.0e-300)
        value += 0.5 * float(np.dot(rs.WEIGHT3, np.log(block_sum)))
    return alpha * value / x


def best_restricted_score(
    M: float,
    q: float,
    Q: float,
    d_f: float,
    alpha: float,
    delta: float = DELTA,
) -> dict:
    if abs(alpha) < 1.0e-12:
        return {
            "deltaPsiE": 0.0,
            "x": X_VALUES[-1],
            "rho": RHO_VALUES[0],
            "r": RHO_VALUES[0] * (q - Q),
            "scoreDefinition": SCORE_DEFINITION,
        }

    best = {"deltaPsiE": -np.inf, "x": np.nan, "rho": np.nan, "r": np.nan}
    for rho in RHO_VALUES:
        inner_by_y = [
            restricted_inner_matrix(M, q, Q, d_f, delta, float(rho), y1)
            for y1 in (1, -1)
        ]
        split_reference = restricted_energy_from_inner(alpha, inner_by_y, 1.0)
        for x in X_VALUES:
            energy = restricted_energy_from_inner(alpha, inner_by_y, float(x))
            delta_psi = float(energy - split_reference)
            if 0.0 < delta_psi < 1.0e-12:
                delta_psi = 0.0
            if delta_psi > best["deltaPsiE"]:
                best = {
                    "deltaPsiE": delta_psi,
                    "x": float(x),
                    "rho": float(rho),
                    "r": float(rho * (q - Q)),
                }
    best["scoreDefinition"] = SCORE_DEFINITION
    return best


def has_current_cache(df: pd.DataFrame) -> bool:
    if len(df) != len(ALPHAS) * len(DF_VALUES):
        return False
    if not (
        np.isclose(df["alpha"].min(), ALPHAS.min())
        and np.isclose(df["alpha"].max(), ALPHAS.max())
        and np.isclose(df["dF"].min(), DF_VALUES.min())
        and np.isclose(df["dF"].max(), DF_VALUES.max())
    ):
        return False
    return "scoreDefinition" in df.columns and set(df["scoreDefinition"].dropna()) == {SCORE_DEFINITION}


def compute_scan(force: bool = False) -> pd.DataFrame:
    if OUT_CSV.exists() and not force:
        df = pd.read_csv(OUT_CSV)
        if has_current_cache(df):
            return df

    rows = []
    for alpha in ALPHAS:
        for sol in solve_main_line(alpha):
            d_f = float(sol["dF"])
            if sol["status"] == "failed":
                rows.append({"alpha": alpha, "dF": d_f, "status": "failed"})
                continue

            M, q, Q = float(sol["M"]), float(sol["q"]), float(sol["Q"])
            best = best_restricted_score(M, q, Q, d_f, float(alpha), DELTA)
            rows.append(
                {
                    "alpha": float(alpha),
                    "dF": d_f,
                    "Delta": DELTA,
                    "status": sol["status"],
                    "M": M,
                    "q": q,
                    "Q": Q,
                    "lambdaAT": sol["lambdaAT"],
                    "bestDeltaPsiE": best["deltaPsiE"],
                    "bestX": best["x"],
                    "bestRho": best["rho"],
                    "bestR": best["r"],
                    "RFOTCandidate": best["deltaPsiE"] > RFOT_TOL and sol["lambdaAT"] > 0.0,
                    "scoreDefinition": SCORE_DEFINITION,
                }
            )
            print(
                f"alpha={alpha_label(float(alpha))} dF={d_f:.3f} bestDeltaPsiE={best['deltaPsiE']:.6g} "
                f"x={best['x']:.2f} rho={best['rho']:.2f}",
                flush=True,
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    return df


def plot_scan(df: pd.DataFrame) -> None:
    pivot = (
        df.pivot_table(index="alpha", columns="dF", values="bestDeltaPsiE", aggfunc="mean")
        .sort_index()
        .sort_index(axis=1)
    )
    d_vals = pivot.columns.to_numpy(float)
    alpha_vals = pivot.index.to_numpy(float)
    z = pivot.to_numpy(float)
    vmin = min(-1.0e-4, float(np.nanmin(z)))

    fig, ax = plt.subplots(figsize=(6.1, 3.4), constrained_layout=True)
    im = ax.imshow(
        z,
        origin="lower",
        aspect="auto",
        extent=[d_vals.min(), d_vals.max(), alpha_vals.min(), alpha_vals.max()],
        cmap="viridis",
        norm=Normalize(vmin=vmin, vmax=0.0),
    )
    if np.nanmin(z) <= 0.0 <= np.nanmax(z):
        ax.contour(d_vals, alpha_vals, z, levels=[0.0], colors="k", linewidths=1.2)
    ax.set_xlabel(r"$d_{\rm F}$")
    ax.set_ylabel(r"$\alpha$")
    ax.set_xlim(1.0, 4.0)
    ax.set_ylim(0.0, 1.0)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"$\max_{x,\rho}\Delta\Psi_E$")
    fig.savefig(OUT_FIG)
    print(f"wrote {OUT_CSV}")
    print(f"wrote {OUT_FIG}")


if __name__ == "__main__":
    scan = compute_scan(force=False)
    plot_scan(scan)
