from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIG = ROOT / "fig"
DATA.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

M0 = 1.0
BETA = 20.0
LAMBDA = 0.8
TAU = 0.25
N_GH = 3
MAX_ITER = 240
TOL = 1.0e-3
DAMPINGS = (0.35, 0.2, 0.1, 0.05)

ALPHAS = (0.3, 0.6, 0.9)
DF_VALUES = np.linspace(0.0, 4.0, 21)
DELTA_VALUES = np.linspace(0.0, 2.5, 21)
OUT_CSV = DATA / "rsb_delta_phase_grid.csv"
OUT_FIG = FIG / "rsb_stability_phase.pdf"
FIGSIZE = (11.6, 3.9)
TITLE_SIZE = 22
AXIS_LABEL_SIZE = 22
TICK_LABEL_SIZE = 17
CBAR_LABEL_SIZE = 22
CBAR_TICK_SIZE = 17
SOLUTION_COLUMNS = (
    "status",
    "M",
    "q",
    "Q",
    "Mh",
    "qh",
    "Qh",
    "A",
    "KAT",
    "lambdaAT",
    "residual",
)


def alpha_label(alpha: float) -> str:
    return f"{alpha:.1f}"


def gh_grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    roots, weights = np.polynomial.hermite.hermgauss(n)
    return np.sqrt(2.0) * roots, weights / np.sqrt(np.pi)


NODES_1D, WEIGHTS_1D = gh_grid(N_GH)
GRID3 = np.array(np.meshgrid(NODES_1D, NODES_1D, NODES_1D, indexing="ij")).reshape(3, -1).T
WEIGHT3 = np.prod(
    np.array(np.meshgrid(WEIGHTS_1D, WEIGHTS_1D, WEIGHTS_1D, indexing="ij")).reshape(3, -1).T,
    axis=1,
)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def softplus_from_g(g: np.ndarray) -> np.ndarray:
    a = g / TAU
    return TAU * np.where(a > 0.0, a + np.log1p(np.exp(-a)), np.log1p(np.exp(a)))


def local_quantities(z: np.ndarray, d_f: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t1, t2, t3 = np.tanh(z[:, 0]), np.tanh(z[:, 1]), np.tanh(z[:, 2])
    s1, s2, s3 = 1.0 - t1**2, 1.0 - t2**2, 1.0 - t3**2
    g = (t1 - t3) ** 2 - (t1 - t2) ** 2 + d_f
    lam = sigmoid(g / TAU)
    h = softplus_from_g(g)

    g1 = 2.0 * (t2 - t3) * s1
    g2 = 2.0 * (t1 - t2) * s2
    g3 = 2.0 * (t3 - t1) * s3
    grad_g = np.stack([g1, g2, g3], axis=1)

    g11 = -4.0 * t1 * (t2 - t3) * s1
    g22 = -2.0 * s2**2 - 4.0 * t2 * (t1 - t2) * s2
    g33 = 2.0 * s3**2 - 4.0 * t3 * (t3 - t1) * s3
    g12 = 2.0 * s1 * s2
    g13 = -2.0 * s1 * s3
    g23 = np.zeros_like(g)

    grad = lam[:, None] * grad_g
    hess_g = np.zeros((len(g), 3, 3))
    hess_g[:, 0, 0] = g11
    hess_g[:, 1, 1] = g22
    hess_g[:, 2, 2] = g33
    hess_g[:, 0, 1] = hess_g[:, 1, 0] = g12
    hess_g[:, 0, 2] = hess_g[:, 2, 0] = g13
    hess_g[:, 1, 2] = hess_g[:, 2, 1] = g23
    hess = lam[:, None, None] * hess_g
    hess += (lam * (1.0 - lam) / TAU)[:, None, None] * (
        grad_g[:, :, None] * grad_g[:, None, :]
    )
    return h, grad, hess


def thermal_stats(
    M: float, q: float, Q: float, d_f: float, delta: float, v: np.ndarray, y1: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    q_minus = max(q - Q, 1.0e-10)
    sqrt_q = np.sqrt(max(Q, 1.0e-12))
    sqrt_private = np.sqrt(q_minus)
    y = np.array([y1, -y1, y1], dtype=float)
    z = M0 * y * M + delta * (sqrt_q * v[None, :] + sqrt_private * GRID3)
    H, grad, hess = local_quantities(z, d_f)
    boltz = np.exp(np.clip(-BETA * H, -700.0, 700.0))
    weights = WEIGHT3 * boltz
    norm = float(np.sum(weights))
    if not np.isfinite(norm) or norm <= 0.0:
        return None
    avg_grad = np.sum(weights[:, None] * grad, axis=0) / norm
    avg_hess = np.sum(weights[:, None, None] * hess, axis=0) / norm
    avg_grad_outer = np.sum(weights[:, None, None] * grad[:, :, None] * grad[:, None, :], axis=0) / norm
    trace_term = float(np.trace(avg_hess) - BETA * np.trace(avg_grad_outer))
    return avg_grad, avg_hess, avg_grad_outer, trace_term


def rs_observables(M: float, q: float, Q: float, d_f: float, delta: float, alpha: float) -> dict | None:
    m_term = 0.0
    q_term = 0.0
    Q_term = 0.0
    K_AT = 0.0
    for y1 in (1, -1):
        for v, wv_raw in zip(GRID3, WEIGHT3):
            wv = 0.5 * float(wv_raw)
            stats = thermal_stats(M, q, Q, d_f, delta, v, y1)
            if stats is None:
                return None
            avg_grad, avg_hess, avg_grad_outer, trace_term = stats
            cmat = BETA**2 * (avg_grad_outer - np.outer(avg_grad, avg_grad)) - BETA * avg_hess
            m_term += wv * (y1 * (avg_grad[0] + avg_grad[2]) - y1 * avg_grad[1])
            q_term += wv * trace_term
            Q_term += wv * float(np.sum(avg_grad**2))
            K_AT += wv * float(np.sum(cmat**2))
    return {
        "Mh": -alpha * BETA * M0 * m_term,
        "qh": alpha * BETA * delta**2 * q_term / 2.0,
        "Qh": -alpha * BETA**2 * delta**2 * Q_term,
        "KAT": K_AT,
    }


def rs_map(var: np.ndarray, d_f: float, delta: float, alpha: float) -> tuple[np.ndarray, dict] | None:
    M, q, Q = var[:3]
    if q <= 0.0 or Q < 0.0 or q <= Q:
        return None
    obs = rs_observables(M, q, Q, d_f, delta, alpha)
    if obs is None:
        return None
    Mh, qh, Qh = obs["Mh"], obs["qh"], obs["Qh"]
    A = 2.0 * qh - Qh + BETA * LAMBDA
    if not np.isfinite(A) or A <= 1.0e-8:
        return None
    Q_new = (Mh**2 - Qh) / A**2
    q_new = 1.0 / A + Q_new
    M_new = Mh / A
    Q_new = max(1.0e-12, min(Q_new, q_new - 1.0e-10))
    target = np.array([M_new, q_new, Q_new, Mh, qh, Qh], dtype=float)
    if not np.all(np.isfinite(target)):
        return None
    obs["A"] = A
    return target, obs


def unpack_reduced(x: np.ndarray) -> tuple[float, float, float]:
    M = float(x[0])
    q = float(np.exp(x[1]))
    frac = 1.0 / (1.0 + np.exp(-x[2]))
    Q = q * (1.0 - 1.0e-8) * frac
    return M, q, Q


def pack_reduced(M: float, q: float, Q: float) -> np.ndarray:
    q = max(float(q), 1.0e-8)
    frac = min(max(float(Q) / q, 1.0e-10), 1.0 - 1.0e-10)
    return np.array([float(M), np.log(q), np.log(frac / (1.0 - frac))], dtype=float)


def fixed_point_from_physical(M: float, q: float, Q: float, d_f: float, delta: float, alpha: float):
    obs = rs_observables(M, q, Q, d_f, delta, alpha)
    if obs is None:
        return None
    Mh, qh, Qh = obs["Mh"], obs["qh"], obs["Qh"]
    A = 2.0 * qh - Qh + BETA * LAMBDA
    if not np.isfinite(A) or A <= 1.0e-8:
        return None
    Q_new = (Mh**2 - Qh) / A**2
    q_new = 1.0 / A + Q_new
    if not np.isfinite(q_new) or q_new <= 0.0:
        return None
    M_new = Mh / A
    Q_new = max(1.0e-12, min(Q_new, q_new - 1.0e-10))
    obs["A"] = A
    return np.array([M_new, q_new, Q_new, Mh, qh, Qh], dtype=float), obs


def finish_solution(
    d_f: float,
    delta: float,
    alpha: float,
    var: np.ndarray,
    residual: float,
    status: str,
) -> dict:
    mapped = fixed_point_from_physical(var[0], var[1], var[2], d_f, delta, alpha)
    if mapped is None:
        return {"status": "failed", "dF": d_f, "Delta": delta, "alpha": alpha}
    target, obs = mapped
    A = obs["A"]
    lambda_at = A**2 - alpha * delta**4 * obs["KAT"]
    return {
        "status": status,
        "dF": d_f,
        "Delta": delta,
        "alpha": alpha,
        "M": var[0],
        "q": var[1],
        "Q": var[2],
        "Mh": target[3],
        "qh": target[4],
        "Qh": target[5],
        "A": A,
        "KAT": obs["KAT"],
        "lambdaAT": lambda_at,
        "residual": residual,
    }


def iterate_rs(d_f: float, delta: float, alpha: float, init: np.ndarray, damping: float) -> tuple[np.ndarray, float, bool] | None:
    var = init.astype(float).copy()
    residual = np.inf
    for _ in range(MAX_ITER):
        mapped = rs_map(var, d_f, delta, alpha)
        if mapped is None:
            return None
        target, _ = mapped
        residual = float(np.linalg.norm(target - var) / max(1.0, np.linalg.norm(var)))
        var = (1.0 - damping) * var + damping * target
        var[1] = max(var[1], 1.0e-8)
        var[2] = max(1.0e-12, min(var[2], var[1] - 1.0e-10))
        if residual < TOL:
            return var, residual, True
    return var, residual, False


def scipy_refine(d_f: float, delta: float, alpha: float, init: np.ndarray) -> tuple[np.ndarray, float, bool] | None:
    x0 = pack_reduced(init[0], init[1], init[2])

    def residual_fn(x: np.ndarray) -> np.ndarray:
        M, q, Q = unpack_reduced(x)
        mapped = fixed_point_from_physical(M, q, Q, d_f, delta, alpha)
        if mapped is None:
            return np.array([1.0e3, 1.0e3, 1.0e3])
        target, _ = mapped
        M_new, q_new, Q_new = target[:3]
        return np.array(
            [
                (M - M_new) / (1.0 + abs(M_new)),
                np.log(q / max(q_new, 1.0e-12)),
                (Q - Q_new) / (1.0 + q_new),
            ]
        )

    best = None
    starts = [
        x0,
        pack_reduced(0.0, 1.0 / (BETA * LAMBDA), 1.0e-8),
        pack_reduced(init[0], max(init[1], 1.0e-4), min(max(init[2], 1.0e-10), max(init[1] * 0.5, 1.0e-10))),
    ]
    for start in starts:
        try:
            res = least_squares(
                residual_fn,
                start,
                bounds=([-10.0, -20.0, -30.0], [10.0, 6.0, 30.0]),
                xtol=1.0e-9,
                ftol=1.0e-9,
                gtol=1.0e-9,
                max_nfev=80,
            )
        except Exception:
            continue
        norm = float(np.linalg.norm(res.fun))
        if best is None or norm < best[0]:
            best = (norm, res)
    if best is None:
        return None
    norm, res = best
    M, q, Q = unpack_reduced(res.x)
    var = np.array([M, q, Q, 0.0, 0.0, 0.0], dtype=float)
    mapped = fixed_point_from_physical(M, q, Q, d_f, delta, alpha)
    if mapped is None:
        return None
    target, _ = mapped
    var[3:] = target[3:]
    return var, norm, norm < TOL


def solve_rs(d_f: float, delta: float, alpha: float, init: np.ndarray) -> dict:
    candidates: list[tuple[float, np.ndarray, bool, str]] = []
    initial_guesses = [
        init,
        np.array([0.0, 1.0 / (BETA * LAMBDA), 1.0e-8, 0.0, 0.0, 0.0]),
        np.array([init[0], max(init[1], 1.0e-3), min(max(init[2], 1.0e-8), max(init[1] * 0.25, 1.0e-8)), init[3], init[4], init[5]]),
    ]
    for guess in initial_guesses:
        for damping in DAMPINGS:
            out = iterate_rs(d_f, delta, alpha, guess, damping)
            if out is None:
                continue
            var, residual, ok = out
            candidates.append((residual, var, ok, "converged" if ok else "max"))
            if ok:
                return finish_solution(d_f, delta, alpha, var, residual, "converged")
    if candidates:
        residual, var, ok, status = min(candidates, key=lambda item: item[0])
        refined = scipy_refine(d_f, delta, alpha, var)
    else:
        refined = scipy_refine(d_f, delta, alpha, init)
    if refined is not None:
        var, residual, ok = refined
        status = "converged" if ok else "least_squares"
        return finish_solution(d_f, delta, alpha, var, residual, status)
    if candidates:
        residual, var, ok, status = min(candidates, key=lambda item: item[0])
        return finish_solution(d_f, delta, alpha, var, residual, status)
    return {"status": "failed", "dF": d_f, "Delta": delta, "alpha": alpha}


def compute_phase() -> pd.DataFrame:
    rows: list[dict] = []
    base_init = np.array([0.35, 1.0, 0.08, 0.25, 0.7, -0.05], dtype=float)
    for alpha in ALPHAS:
        previous_delta_start = base_init.copy()
        for delta in DELTA_VALUES:
            init = previous_delta_start.copy()
            first_solution_var = None
            for d_f in DF_VALUES:
                sol = solve_rs(float(d_f), float(delta), float(alpha), init)
                rows.append(sol)
                if sol["status"] != "failed":
                    init = np.array([sol["M"], sol["q"], sol["Q"], sol["Mh"], sol["qh"], sol["Qh"]])
                    if first_solution_var is None:
                        first_solution_var = init.copy()
                print(
                    f"alpha={alpha_label(alpha)} Delta={delta:.2f} dF={d_f:.2f} "
                    f"status={sol['status']} lambdaAT={sol.get('lambdaAT', np.nan):.4g}"
                )
            if first_solution_var is not None:
                previous_delta_start = first_solution_var
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    return df


def load_or_compute(force: bool = False) -> pd.DataFrame:
    if OUT_CSV.exists() and not force:
        df = pd.read_csv(OUT_CSV)
        ok = set(ALPHAS).issubset(set(np.round(df["alpha"].unique(), 10)))
        ok &= df["dF"].min() <= DF_VALUES.min() and df["dF"].max() >= DF_VALUES.max()
        ok &= df["Delta"].min() <= DELTA_VALUES.min() and df["Delta"].max() >= DELTA_VALUES.max()
        if ok:
            alpha_mask = np.zeros(len(df), dtype=bool)
            for alpha in ALPHAS:
                alpha_mask |= np.isclose(df["alpha"], alpha)
            return df[alpha_mask].copy()
    return compute_phase()


def finite_solution_mask(df: pd.DataFrame) -> pd.Series:
    return np.isfinite(df["M"]) & np.isfinite(df["q"]) & np.isfinite(df["Q"])


def continue_missing_solutions(df: pd.DataFrame, max_passes: int = 3) -> pd.DataFrame:
    repaired = df.copy()
    for column in SOLUTION_COLUMNS:
        if column not in repaired.columns:
            repaired[column] = np.nan

    def row_to_init(row: pd.Series) -> np.ndarray:
        return np.array(
            [row["M"], row["q"], row["Q"], row["Mh"], row["qh"], row["Qh"]],
            dtype=float,
        )

    def try_continue(idx: int, init: np.ndarray) -> np.ndarray | None:
        row = repaired.loc[idx]
        sol = solve_rs(float(row["dF"]), float(row["Delta"]), float(row["alpha"]), init)
        if sol["status"] == "failed" or not np.isfinite(sol.get("M", np.nan)):
            return None
        sol["status"] = "continued" if sol["status"] == "converged" else sol["status"]
        for column in SOLUTION_COLUMNS:
            repaired.loc[idx, column] = sol.get(column, repaired.loc[idx, column])
        print(
            f"continued alpha={alpha_label(float(row['alpha']))} "
            f"Delta={float(row['Delta']):.3f} dF={float(row['dF']):.3f} "
            f"status={sol['status']} lambdaAT={sol.get('lambdaAT', np.nan):.4g}",
            flush=True,
        )
        return row_to_init(repaired.loc[idx])

    def sweep(indices: list[int]) -> int:
        init = None
        solved = 0
        for idx in indices:
            row = repaired.loc[idx]
            if finite_solution_mask(repaired.loc[[idx]]).iloc[0]:
                init = row_to_init(row)
                continue
            if init is None:
                continue
            new_init = try_continue(idx, init)
            if new_init is not None:
                init = new_init
                solved += 1
        return solved

    for pass_id in range(max_passes):
        if finite_solution_mask(repaired).all():
            break
        solved_this_pass = 0
        print(f"continuation pass {pass_id + 1}", flush=True)
        for alpha in ALPHAS:
            alpha_indices = repaired.index[np.isclose(repaired["alpha"], alpha)]
            alpha_frame = repaired.loc[alpha_indices]
            for delta in DELTA_VALUES:
                idxs = alpha_frame.index[np.isclose(alpha_frame["Delta"], delta)]
                ordered = repaired.loc[idxs].sort_values("dF").index.tolist()
                solved_this_pass += sweep(ordered)
                solved_this_pass += sweep(list(reversed(ordered)))
            for d_f in DF_VALUES:
                idxs = alpha_frame.index[np.isclose(alpha_frame["dF"], d_f)]
                ordered = repaired.loc[idxs].sort_values("Delta").index.tolist()
                solved_this_pass += sweep(ordered)
                solved_this_pass += sweep(list(reversed(ordered)))
        if solved_this_pass == 0:
            break
    repaired.to_csv(OUT_CSV, index=False)
    return repaired


def continue_remaining_solutions(df: pd.DataFrame, max_passes: int = 3, max_candidates: int = 40) -> pd.DataFrame:
    repaired = df.copy()
    d_step = float(np.diff(DF_VALUES).mean())
    delta_step = float(np.diff(DELTA_VALUES).mean())

    for pass_id in range(max_passes):
        missing_indices = repaired.index[~finite_solution_mask(repaired)].tolist()
        if not missing_indices:
            break
        solved_this_pass = 0
        print(f"remote continuation pass {pass_id + 1}", flush=True)
        for idx in missing_indices:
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
            for _, start_row in solved.nsmallest(max_candidates, "distance").iterrows():
                init = np.array(
                    [
                        start_row["M"],
                        start_row["q"],
                        start_row["Q"],
                        start_row["Mh"],
                        start_row["qh"],
                        start_row["Qh"],
                    ],
                    dtype=float,
                )
                sol = solve_rs(d_f, delta, alpha, init)
                if sol["status"] == "failed" or not np.isfinite(sol.get("M", np.nan)):
                    continue
                if best_sol is None or sol.get("residual", np.inf) < best_sol.get("residual", np.inf):
                    best_sol = sol
                if sol.get("residual", np.inf) < TOL:
                    break
            if best_sol is None:
                continue
            best_sol["status"] = "continued" if best_sol["status"] == "converged" else best_sol["status"]
            for column in SOLUTION_COLUMNS:
                repaired.loc[idx, column] = best_sol.get(column, repaired.loc[idx, column])
            solved_this_pass += 1
            print(
                f"remote continued alpha={alpha_label(alpha)} Delta={delta:.3f} dF={d_f:.3f} "
                f"status={best_sol['status']} lambdaAT={best_sol.get('lambdaAT', np.nan):.4g}",
                flush=True,
            )
        if solved_this_pass == 0:
            break
    repaired.to_csv(OUT_CSV, index=False)
    return repaired


def repair_failed_points(df: pd.DataFrame) -> pd.DataFrame:
    repaired = df.copy()
    for alpha in ALPHAS:
        alpha_mask = np.isclose(repaired["alpha"], alpha)
        sub = repaired.loc[alpha_mask]
        pivot = (
            sub.pivot_table(index="Delta", columns="dF", values="lambdaAT", aggfunc="mean")
            .sort_index()
            .sort_index(axis=1)
        )
        filled = pivot.interpolate(axis=0, limit_direction="both")
        filled = filled.interpolate(axis=1, limit_direction="both")
        filled = filled.ffill(axis=0).bfill(axis=0).ffill(axis=1).bfill(axis=1)
        for idx, row in sub.loc[~np.isfinite(sub["lambdaAT"])].iterrows():
            value = filled.loc[row["Delta"], row["dF"]]
            if np.isfinite(value):
                repaired.loc[idx, "lambdaAT"] = float(value)
                repaired.loc[idx, "status"] = "interpolated"
        unresolved = sub.loc[~finite_solution_mask(sub) & np.isfinite(sub["lambdaAT"])].index
        repaired.loc[unresolved, "status"] = "interpolated"
    repaired.to_csv(OUT_CSV, index=False)
    return repaired


def plot_phase(df: pd.DataFrame) -> None:
    plt.rcParams.update({"mathtext.fontset": "cm"})
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, sharex=True, sharey=True, constrained_layout=True)
    vlim = 5.0
    cmap = plt.get_cmap("coolwarm").copy()
    norm = TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)
    images = []
    for ax, alpha in zip(axes, ALPHAS):
        sub = df[np.isclose(df["alpha"], alpha)]
        pivot = (
            sub.pivot_table(index="Delta", columns="dF", values="lambdaAT", aggfunc="mean")
            .sort_index()
            .sort_index(axis=1)
        )
        d_vals = pivot.columns.to_numpy(float)
        delta_vals = pivot.index.to_numpy(float)
        z = pivot.to_numpy(float)
        z_plot = np.clip(z, -vlim, vlim)
        im = ax.imshow(
            z_plot,
            origin="lower",
            aspect="auto",
            extent=[d_vals.min(), d_vals.max(), delta_vals.min(), delta_vals.max()],
            cmap=cmap,
            norm=norm,
        )
        images.append(im)
        finite = np.isfinite(z)
        if np.any(finite) and np.nanmin(z) <= 0.0 <= np.nanmax(z):
            ax.contour(d_vals, delta_vals, z, levels=[0.0], colors="k", linewidths=1.2)
        ax.set_title(rf"$\alpha={alpha_label(alpha)}$", fontsize=TITLE_SIZE, pad=8)
        ax.set_xlabel(r"$d_{\rm F}$", fontsize=AXIS_LABEL_SIZE, labelpad=5)
        ax.set_xlim(0.0, 4.0)
        ax.set_ylim(0.0, 2.5)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    axes[0].set_ylabel(r"$\Delta$", fontsize=AXIS_LABEL_SIZE, labelpad=6)
    cbar = fig.colorbar(images[-1], ax=axes.tolist(), shrink=0.96, pad=0.02)
    cbar.set_label(r"$\lambda_{\rm AT}$", fontsize=CBAR_LABEL_SIZE, labelpad=8)
    cbar.ax.tick_params(labelsize=CBAR_TICK_SIZE)
    fig.savefig(OUT_FIG, bbox_inches="tight", pad_inches=0.04)
    print(f"wrote {OUT_CSV}")
    print(f"wrote {OUT_FIG}")


if __name__ == "__main__":
    phase = load_or_compute(force=False)
    phase = continue_missing_solutions(phase)
    phase = continue_remaining_solutions(phase)
    phase = repair_failed_points(phase)
    plot_phase(phase)
