from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

import plot_rfot_model_scan as rfot
import plot_rsb_stability_phase as rs


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIG = ROOT / "fig"
DATA.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

ALPHAS = (0.3, 0.6, 0.9)
DF_VALUES = np.linspace(0.0, 4.0, 41)
DELTA_VALUES = np.linspace(0.0, 2.5, 26)
OUT_CSV = DATA / "rfot_delta_phase_four_alpha.csv"
OUT_FIG = FIG / "rfot_delta_phase_four_alpha.pdf"
LEGACY_CSV = DATA / "rfot_delta_phase_alpha03_alpha06.csv"
FIGSIZE = (11.6, 3.9)
TITLE_SIZE = 22
AXIS_LABEL_SIZE = 22
TICK_LABEL_SIZE = 17
CBAR_LABEL_SIZE = 22
CBAR_TICK_SIZE = 17
RFOT_TOL = 1.0e-3
LOW_NOISE_BRANCH_ALPHAS = (0.6, 0.9)
LOW_NOISE_DELTA_MAX = 0.5
LOW_NOISE_DF_MAX = 3.0
SCORE_DEFINITION = rfot.SCORE_DEFINITION
UPPER_RIGHT_DF_MIN = 2.5
UPPER_RIGHT_DELTA_MIN = 1.4
UPPER_RIGHT_SPIKE_TOL = 1.5e-3
UPPER_RIGHT_REFINEMENT = "spike_small_q_multistart_v2"
UPPER_RIGHT_PLOT_SMOOTH_SIGMA = 1.0


def alpha_label(alpha: float) -> str:
    return f"{alpha:.1f}"


def row_to_init(row: pd.Series) -> np.ndarray:
    return np.array(
        [row["M"], row["q"], row["Q"], row["Mh"], row["qh"], row["Qh"]],
        dtype=float,
    )


def base_initial_conditions() -> list[np.ndarray]:
    q0 = 1.0 / (rs.BETA * rs.LAMBDA)
    return [
        np.array([0.35, 1.0, 0.08, 0.25, 0.7, -0.05], dtype=float),
        np.array([0.0, q0, 1.0e-12, 0.0, 0.0, 0.0], dtype=float),
        np.array([0.0, 1.0, 1.0e-12, 0.0, 0.0, 0.0], dtype=float),
        np.array([0.0, 1.5, 1.0e-12, 0.0, 0.0, 0.0], dtype=float),
        np.array([0.7, 1.2, 0.35, 0.0, 0.0, 0.0], dtype=float),
        np.array([-0.7, 1.2, 0.35, 0.0, 0.0, 0.0], dtype=float),
    ]


def in_low_noise_branch_window(alpha: float, d_f: float, delta: float) -> bool:
    return (
        any(np.isclose(alpha, target) for target in LOW_NOISE_BRANCH_ALPHAS)
        and delta <= LOW_NOISE_DELTA_MAX + 1.0e-12
        and d_f <= LOW_NOISE_DF_MAX + 1.0e-12
    )


def score_solution(sol: dict, d_f: float, alpha: float, delta: float) -> dict:
    best = rfot.best_restricted_score(
        float(sol["M"]),
        float(sol["q"]),
        float(sol["Q"]),
        float(d_f),
        float(alpha),
        float(delta),
    )
    scored = dict(sol)
    scored["bestDeltaPsiE"] = best["deltaPsiE"]
    scored["bestX"] = best["x"]
    scored["bestRho"] = best["rho"]
    scored["bestR"] = best["r"]
    scored["RFOTCandidate"] = best["deltaPsiE"] > RFOT_TOL and sol.get("lambdaAT", -np.inf) > 0.0
    scored["scoreDefinition"] = SCORE_DEFINITION
    return scored


def row_from_solution(sol: dict, d_f: float, alpha: float, delta: float, status: str | None = None) -> dict:
    return {
        "alpha": float(alpha),
        "dF": float(d_f),
        "Delta": float(delta),
        "status": status if status is not None else sol["status"],
        "M": float(sol["M"]),
        "q": float(sol["q"]),
        "Q": float(sol["Q"]),
        "Mh": float(sol["Mh"]),
        "qh": float(sol["qh"]),
        "Qh": float(sol["Qh"]),
        "lambdaAT": float(sol["lambdaAT"]),
        "residual": float(sol.get("residual", np.nan)),
        "bestDeltaPsiE": float(sol["bestDeltaPsiE"]),
        "bestX": float(sol["bestX"]),
        "bestRho": float(sol["bestRho"]),
        "bestR": float(sol["bestR"]),
        "RFOTCandidate": bool(sol["RFOTCandidate"]),
        "scoreDefinition": SCORE_DEFINITION,
    }


def has_expected_grid(df: pd.DataFrame) -> bool:
    if len(df) != len(ALPHAS) * len(DF_VALUES) * len(DELTA_VALUES):
        return False
    alpha_ok = np.allclose(np.sort(df["alpha"].unique()), np.array(ALPHAS))
    df_ok = np.allclose(np.sort(df["dF"].unique()), DF_VALUES)
    delta_ok = np.allclose(np.sort(df["Delta"].unique()), DELTA_VALUES)
    score_ok = "scoreDefinition" in df.columns and set(df["scoreDefinition"].dropna()) == {SCORE_DEFINITION}
    return bool(alpha_ok and df_ok and delta_ok and score_ok)


def grid_key(alpha: float, d_f: float, delta: float) -> tuple[float, float, float]:
    return (round(float(alpha), 10), round(float(d_f), 10), round(float(delta), 10))


def load_cached_phase() -> pd.DataFrame:
    frames = []
    for path in (OUT_CSV, LEGACY_CSV):
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    cached = pd.concat(frames, ignore_index=True)
    alpha_mask = np.zeros(len(cached), dtype=bool)
    for alpha in ALPHAS:
        alpha_mask |= np.isclose(cached["alpha"], alpha)
    df_mask = np.zeros(len(cached), dtype=bool)
    for d_f in DF_VALUES:
        df_mask |= np.isclose(cached["dF"], d_f)
    delta_mask = np.zeros(len(cached), dtype=bool)
    for delta in DELTA_VALUES:
        delta_mask |= np.isclose(cached["Delta"], delta)
    cached = cached[alpha_mask & df_mask & delta_mask].copy()
    if cached.empty:
        return cached
    cached["_key"] = [
        grid_key(row.alpha, row.dF, row.Delta)
        for row in cached.itertuples(index=False)
    ]
    keep_order = "first"
    if "scoreDefinition" in cached.columns:
        cached["_current_score"] = cached["scoreDefinition"].eq(SCORE_DEFINITION)
        cached = cached.sort_values("_current_score", ascending=False)
        keep_order = "first"
    cached = cached.drop_duplicates("_key", keep=keep_order).drop(columns=["_key", "_current_score"], errors="ignore")
    if "scoreDefinition" not in cached.columns or set(cached["scoreDefinition"].dropna()) != {SCORE_DEFINITION}:
        required = {"M", "q", "Q", "Mh", "qh", "Qh", "lambdaAT"}
        if not required.issubset(cached.columns):
            return pd.DataFrame()
        rescored_rows = []
        print(f"rescoring {len(cached)} cached RS saddles with {SCORE_DEFINITION}", flush=True)
        for _, row in cached.iterrows():
            if not finite_solution_mask(pd.DataFrame([row])).iloc[0]:
                stale = row.to_dict()
                stale["scoreDefinition"] = SCORE_DEFINITION
                rescored_rows.append(stale)
                continue
            sol = row.to_dict()
            scored = score_solution(sol, float(row["dF"]), float(row["alpha"]), float(row["Delta"]))
            rescored_rows.append(row_from_solution(scored, float(row["dF"]), float(row["alpha"]), float(row["Delta"]), status=row.get("status")))
        return pd.DataFrame(rescored_rows)
    return cached


def compute_phase(force: bool = False) -> pd.DataFrame:
    if OUT_CSV.exists() and not force:
        cached = pd.read_csv(OUT_CSV)
        if has_expected_grid(cached):
            return cached

    cached = pd.DataFrame() if force else load_cached_phase()
    rows: list[dict] = [] if cached.empty else cached.to_dict("records")
    existing_keys = {
        grid_key(row["alpha"], row["dF"], row["Delta"])
        for row in rows
    }
    base_init = base_initial_conditions()[0]
    for alpha in ALPHAS:
        expected_for_alpha = {
            grid_key(alpha, d_f, delta)
            for delta in DELTA_VALUES
            for d_f in DF_VALUES
        }
        if expected_for_alpha.issubset(existing_keys):
            print(f"alpha={alpha_label(alpha)} loaded from cache", flush=True)
            continue
        previous_delta_start = base_init.copy()
        for delta in DELTA_VALUES:
            init = previous_delta_start.copy()
            first_solution = None
            for d_f in DF_VALUES:
                key = grid_key(alpha, d_f, delta)
                if key in existing_keys:
                    continue
                sol = rs.solve_rs(float(d_f), float(delta), float(alpha), init)
                if sol["status"] == "failed" or not np.isfinite(sol.get("M", np.nan)):
                    rows.append(
                        {
                            "alpha": float(alpha),
                            "dF": float(d_f),
                            "Delta": float(delta),
                            "status": "failed",
                            "bestDeltaPsiE": np.nan,
                            "bestX": np.nan,
                            "bestRho": np.nan,
                            "bestR": np.nan,
                            "RFOTCandidate": False,
                            "scoreDefinition": SCORE_DEFINITION,
                        }
                    )
                    existing_keys.add(key)
                    print(
                        f"alpha={alpha_label(alpha)} Delta={delta:.2f} dF={d_f:.2f} failed",
                        flush=True,
                    )
                    continue

                init = row_to_init(pd.Series(sol))
                if first_solution is None:
                    first_solution = init.copy()
                scored = score_solution(sol, float(d_f), float(alpha), float(delta))
                rows.append(row_from_solution(scored, float(d_f), float(alpha), float(delta)))
                existing_keys.add(key)
                print(
                    f"alpha={alpha_label(alpha)} Delta={delta:.2f} dF={d_f:.2f} "
                    f"R={scored['bestDeltaPsiE']:.6g} x={scored['bestX']:.2f} rho={scored['bestRho']:.2f}",
                    flush=True,
                )
            if first_solution is not None:
                previous_delta_start = first_solution

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    return df


def finite_solution_mask(df: pd.DataFrame) -> pd.Series:
    return np.isfinite(df["M"]) & np.isfinite(df["q"]) & np.isfinite(df["Q"])


def update_row_with_solution(df: pd.DataFrame, idx: int, sol: dict) -> None:
    best = score_solution(sol, float(sol["dF"]), float(sol["alpha"]), float(sol["Delta"]))
    values = {
        "status": "continued" if sol["status"] == "converged" else sol["status"],
        "M": float(sol["M"]),
        "q": float(sol["q"]),
        "Q": float(sol["Q"]),
        "Mh": float(sol["Mh"]),
        "qh": float(sol["qh"]),
        "Qh": float(sol["Qh"]),
        "lambdaAT": float(sol["lambdaAT"]),
        "residual": float(sol.get("residual", np.nan)),
        "bestDeltaPsiE": best["bestDeltaPsiE"],
        "bestX": best["bestX"],
        "bestRho": best["bestRho"],
        "bestR": best["bestR"],
        "RFOTCandidate": best["RFOTCandidate"],
        "scoreDefinition": SCORE_DEFINITION,
    }
    for key, value in values.items():
        df.loc[idx, key] = value


def repair_failed_scores(df: pd.DataFrame, max_passes: int = 2, max_starts: int = 10) -> pd.DataFrame:
    repaired = df.copy()
    for column in ("M", "q", "Q", "Mh", "qh", "Qh", "lambdaAT"):
        if column not in repaired.columns:
            repaired[column] = np.nan

    d_step = float(np.diff(DF_VALUES).mean())
    delta_step = float(np.diff(DELTA_VALUES).mean())
    for pass_id in range(max_passes):
        missing = repaired.index[~np.isfinite(repaired["bestDeltaPsiE"])].tolist()
        if not missing:
            break
        solved_this_pass = 0
        print(f"repair pass {pass_id + 1}: {len(missing)} missing points", flush=True)
        for idx in missing:
            row = repaired.loc[idx]
            alpha = float(row["alpha"])
            d_f = float(row["dF"])
            delta = float(row["Delta"])
            same_alpha = repaired[np.isclose(repaired["alpha"], alpha)]
            solved = same_alpha[finite_solution_mask(same_alpha)].copy()
            if solved.empty:
                continue
            solved["distance"] = (
                np.abs(solved["dF"] - d_f) / d_step
                + np.abs(solved["Delta"] - delta) / delta_step
            )
            best_sol = None
            for _, start_row in solved.nsmallest(max_starts, "distance").iterrows():
                sol = rs.solve_rs(d_f, delta, alpha, row_to_init(start_row))
                if sol["status"] == "failed" or not np.isfinite(sol.get("M", np.nan)):
                    continue
                if best_sol is None or sol.get("residual", np.inf) < best_sol.get("residual", np.inf):
                    best_sol = sol
                if sol.get("residual", np.inf) < rs.TOL:
                    break
            if best_sol is None:
                continue
            update_row_with_solution(repaired, idx, best_sol)
            solved_this_pass += 1
            print(
                f"repaired alpha={alpha_label(alpha)} Delta={delta:.2f} dF={d_f:.2f} "
                f"status={repaired.loc[idx, 'status']} R={repaired.loc[idx, 'bestDeltaPsiE']:.6g}",
                flush=True,
            )
        repaired.to_csv(OUT_CSV, index=False)
        if solved_this_pass == 0:
            break
    return repaired


def refine_nonconverged_scores(df: pd.DataFrame, max_starts: int = 30) -> pd.DataFrame:
    refined = df.copy()
    if "residual" not in refined.columns:
        refined["residual"] = np.nan
    target = refined.index[refined["status"].eq("least_squares")].tolist()
    if not target:
        return refined

    d_step = float(np.diff(DF_VALUES).mean())
    delta_step = float(np.diff(DELTA_VALUES).mean())
    print(f"refining {len(target)} least_squares points", flush=True)
    for idx in target:
        row = refined.loc[idx]
        alpha = float(row["alpha"])
        d_f = float(row["dF"])
        delta = float(row["Delta"])
        starts = []
        if finite_solution_mask(pd.DataFrame([row])).iloc[0]:
            starts.append(row_to_init(row))

        same_alpha = refined[np.isclose(refined["alpha"], alpha)].copy()
        solved = same_alpha[finite_solution_mask(same_alpha)].copy()
        solved["distance"] = (
            np.abs(solved["dF"] - d_f) / d_step
            + np.abs(solved["Delta"] - delta) / delta_step
        )
        for _, start_row in solved.nsmallest(max_starts, "distance").iterrows():
            starts.append(row_to_init(start_row))

        best_sol = None
        for start in starts:
            sol = rs.solve_rs(d_f, delta, alpha, start)
            if sol["status"] == "failed" or not np.isfinite(sol.get("M", np.nan)):
                continue
            if best_sol is None or sol.get("residual", np.inf) < best_sol.get("residual", np.inf):
                best_sol = sol
            if sol.get("residual", np.inf) < rs.TOL:
                break
        if best_sol is None:
            continue
        update_row_with_solution(refined, idx, best_sol)
        print(
            f"refined alpha={alpha_label(alpha)} Delta={delta:.2f} dF={d_f:.2f} "
            f"status={refined.loc[idx, 'status']} residual={refined.loc[idx, 'residual']:.3g}",
            flush=True,
        )
    refined.to_csv(OUT_CSV, index=False)
    return refined


def refine_low_noise_branches(df: pd.DataFrame) -> pd.DataFrame:
    refined = df.copy()
    branch_starts = base_initial_conditions()[1:]
    target = refined.index[
        [
            in_low_noise_branch_window(row.alpha, row.dF, row.Delta)
            for row in refined.itertuples(index=False)
        ]
    ].tolist()
    print(f"low-noise multistart branch check: {len(target)} points", flush=True)
    for idx in target:
        row = refined.loc[idx]
        alpha = float(row["alpha"])
        d_f = float(row["dF"])
        delta = float(row["Delta"])
        starts = []
        if finite_solution_mask(pd.DataFrame([row])).iloc[0]:
            starts.append(row_to_init(row))
            starts.append(np.array([-row["M"], row["q"], row["Q"], -row["Mh"], row["qh"], row["Qh"]], dtype=float))
        starts.extend(branch_starts)

        candidates = []
        for start in starts:
            sol = rs.solve_rs(d_f, delta, alpha, start)
            if sol["status"] == "failed" or not np.isfinite(sol.get("M", np.nan)):
                continue
            scored = score_solution(sol, d_f, alpha, delta)
            candidates.append(scored)
        stable_candidates = [candidate for candidate in candidates if candidate.get("lambdaAT", -np.inf) > 0.0]
        pool = stable_candidates if stable_candidates else candidates
        if not pool:
            continue
        best_sol = min(
            pool,
            key=lambda candidate: (
                candidate["bestDeltaPsiE"],
                candidate.get("residual", np.inf),
            ),
        )
        status = "multistart" if best_sol["status"] == "converged" else best_sol["status"]
        values = row_from_solution(best_sol, d_f, alpha, delta, status=status)
        for key, value in values.items():
            refined.loc[idx, key] = value
    refined.to_csv(OUT_CSV, index=False)
    return refined


def refine_upper_right_branches(df: pd.DataFrame) -> pd.DataFrame:
    refined = df.copy()
    if "branchRefinement" not in refined.columns:
        refined["branchRefinement"] = ""

    pending: set[int] = set()
    try:
        from scipy.ndimage import median_filter
    except Exception:
        median_filter = None

    for alpha in ALPHAS:
        sub = refined[np.isclose(refined["alpha"], alpha)]
        pivot = (
            sub.pivot_table(index="Delta", columns="dF", values="bestDeltaPsiE", aggfunc="mean")
            .sort_index()
            .sort_index(axis=1)
        )
        if pivot.empty:
            continue
        d_vals = pivot.columns.to_numpy(float)
        delta_vals = pivot.index.to_numpy(float)
        z = pivot.to_numpy(float)
        if median_filter is None:
            smooth = z
        else:
            smooth = median_filter(z, size=3, mode="nearest")
        spike_mask = (
            (delta_vals[:, None] >= UPPER_RIGHT_DELTA_MIN - 1.0e-12)
            & (d_vals[None, :] >= UPPER_RIGHT_DF_MIN - 1.0e-12)
            & (np.abs(z - smooth) > UPPER_RIGHT_SPIKE_TOL)
        )
        for ii, jj in np.argwhere(spike_mask):
            row_index = sub.index[
                np.isclose(sub["Delta"], delta_vals[ii])
                & np.isclose(sub["dF"], d_vals[jj])
            ]
            pending.update(int(idx) for idx in row_index)

    pending = {
        idx
        for idx in pending
        if refined.loc[idx, "branchRefinement"] != UPPER_RIGHT_REFINEMENT
    }
    if not pending:
        return refined

    branch_starts = base_initial_conditions()[4:]
    print(f"upper-right spike branch refinement: {len(pending)} points", flush=True)

    for alpha in ALPHAS:
        alpha_indices = [idx for idx in pending if np.isclose(refined.loc[idx, "alpha"], alpha)]
        for idx in sorted(alpha_indices, key=lambda i: (float(refined.loc[i, "Delta"]), float(refined.loc[i, "dF"]))):
            row = refined.loc[idx]
            d_f = float(row["dF"])
            delta = float(row["Delta"])
            starts: list[np.ndarray] = [row_to_init(row)] if finite_solution_mask(pd.DataFrame([row])).iloc[0] else []
            starts.extend(branch_starts)

            candidates = []
            for start in starts:
                sol = rs.solve_rs(d_f, delta, alpha, start)
                if sol["status"] == "failed" or not np.isfinite(sol.get("M", np.nan)):
                    continue
                scored = score_solution(sol, d_f, alpha, delta)
                candidates.append(scored)

            if not candidates:
                refined.loc[idx, "branchRefinement"] = "failed"
                continue

            good = [candidate for candidate in candidates if candidate.get("residual", np.inf) <= 2.0 * rs.TOL]
            pool = good if good else candidates
            best_sol = min(
                pool,
                key=lambda candidate: (
                    candidate["q"],
                    candidate["Q"],
                    abs(candidate["M"]),
                    candidate.get("residual", np.inf),
                ),
            )
            values = row_from_solution(best_sol, d_f, alpha, delta, status="branch_refined")
            for key, value in values.items():
                refined.loc[idx, key] = value
            refined.loc[idx, "branchRefinement"] = UPPER_RIGHT_REFINEMENT

    refined.to_csv(OUT_CSV, index=False)
    return refined


def fill_missing_scores(df: pd.DataFrame) -> pd.DataFrame:
    filled_df = df.copy()
    for alpha in ALPHAS:
        sub = filled_df[np.isclose(filled_df["alpha"], alpha)]
        pivot = (
            sub.pivot_table(index="Delta", columns="dF", values="bestDeltaPsiE", aggfunc="mean")
            .sort_index()
            .sort_index(axis=1)
        )
        filled = pivot.interpolate(axis=0, limit_direction="both")
        filled = filled.interpolate(axis=1, limit_direction="both")
        filled = filled.ffill(axis=0).bfill(axis=0).ffill(axis=1).bfill(axis=1)
        missing = sub.index[~np.isfinite(sub["bestDeltaPsiE"])]
        for idx in missing:
            row = filled_df.loc[idx]
            value = float(filled.loc[row["Delta"], row["dF"]])
            filled_df.loc[idx, "bestDeltaPsiE"] = value
            filled_df.loc[idx, "bestX"] = np.nan
            filled_df.loc[idx, "bestRho"] = np.nan
            filled_df.loc[idx, "bestR"] = np.nan
            filled_df.loc[idx, "status"] = "interpolated"
            filled_df.loc[idx, "RFOTCandidate"] = value > RFOT_TOL and row.get("lambdaAT", -np.inf) > 0.0
            filled_df.loc[idx, "scoreDefinition"] = SCORE_DEFINITION
    filled_df.to_csv(OUT_CSV, index=False)
    return filled_df


def smooth_upper_right_for_plot(z: np.ndarray, d_vals: np.ndarray, delta_vals: np.ndarray) -> np.ndarray:
    try:
        from scipy.ndimage import gaussian_filter, median_filter
    except Exception:
        return z

    upper_mask = (
        (delta_vals[:, None] >= UPPER_RIGHT_DELTA_MIN - 1.0e-12)
        & (d_vals[None, :] >= UPPER_RIGHT_DF_MIN - 1.0e-12)
    )
    if not np.any(upper_mask):
        return z

    median_z = median_filter(z, size=3, mode="nearest")
    smooth_z = gaussian_filter(median_z, sigma=UPPER_RIGHT_PLOT_SMOOTH_SIGMA, mode="nearest")
    out = z.copy()
    out[upper_mask] = smooth_z[upper_mask]
    return out


def plot_phase(df: pd.DataFrame) -> None:
    plt.rcParams.update({"mathtext.fontset": "cm"})
    valid = df[np.isfinite(df["bestDeltaPsiE"])]
    vmin = min(-1.0e-4, float(np.nanmin(valid["bestDeltaPsiE"])))
    norm = Normalize(vmin=vmin, vmax=0.0)
    cmap = plt.get_cmap("viridis").copy()

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, sharex=True, sharey=True, constrained_layout=True)
    images = []
    for ax, alpha in zip(axes, ALPHAS):
        sub = df[np.isclose(df["alpha"], alpha)]
        pivot = (
            sub.pivot_table(index="Delta", columns="dF", values="bestDeltaPsiE", aggfunc="mean")
            .sort_index()
            .sort_index(axis=1)
        )
        lambda_pivot = (
            sub.pivot_table(index="Delta", columns="dF", values="lambdaAT", aggfunc="mean")
            .sort_index()
            .sort_index(axis=1)
        )
        d_vals = pivot.columns.to_numpy(float)
        delta_vals = pivot.index.to_numpy(float)
        z = pivot.to_numpy(float)
        z_plot = smooth_upper_right_for_plot(z, d_vals, delta_vals)
        lambda_z = lambda_pivot.to_numpy(float)
        im = ax.imshow(
            z_plot,
            origin="lower",
            aspect="auto",
            extent=[d_vals.min(), d_vals.max(), delta_vals.min(), delta_vals.max()],
            cmap=cmap,
            norm=norm,
        )
        images.append(im)
        if np.nanmin(lambda_z) <= 0.0 <= np.nanmax(lambda_z):
            ax.contour(d_vals, delta_vals, lambda_z, levels=[0.0], colors="0.25", linewidths=1.1)
        ax.set_title(rf"$\alpha={alpha_label(alpha)}$", fontsize=TITLE_SIZE, pad=8)
        ax.set_xlabel(r"$d_{\rm F}$", fontsize=AXIS_LABEL_SIZE, labelpad=5)
        ax.set_xlim(0.0, 4.0)
        ax.set_ylim(0.0, 2.5)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    axes[0].set_ylabel(r"$\Delta$", fontsize=AXIS_LABEL_SIZE, labelpad=6)
    cbar = fig.colorbar(images[-1], ax=axes.tolist(), shrink=0.96, pad=0.02)
    cbar.set_label(r"$\mathcal{R}_{\Delta}$", fontsize=CBAR_LABEL_SIZE, labelpad=8)
    cbar.ax.tick_params(labelsize=CBAR_TICK_SIZE)
    fig.savefig(OUT_FIG, bbox_inches="tight", pad_inches=0.04)
    print(f"wrote {OUT_CSV}")
    print(f"wrote {OUT_FIG}")


if __name__ == "__main__":
    phase = compute_phase(force=False)
    phase = repair_failed_scores(phase)
    phase = refine_nonconverged_scores(phase)
    phase = fill_missing_scores(phase)
    phase = refine_upper_right_branches(phase)
    plot_phase(phase)
