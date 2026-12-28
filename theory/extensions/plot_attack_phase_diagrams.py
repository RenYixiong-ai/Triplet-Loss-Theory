import csv
import math
from pathlib import Path

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import gaussian_filter


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "fig"
DATA_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

PARAMS = {
    "m": 1.0,
    "beta": 1.5,
    "lambda": 0.8,
    "tau": 0.25,
    "alpha": 1.0,
    "n_gh": 3,
    "damping": 0.35,
    "max_iter": 140,
    "tol": 1e-3,
    "d_f_min": 0.0,
    "d_f_max": 5.0,
    "d_f_points": 45,
    "delta_min": 0.25,
    "delta_max": 1.00,
    "delta_points": 25,
    "sigma_attack": 0.50,
    "epsilon_attack": 0.50,
    "accuracy_threshold": 0.65,
    "print_points": False,
}

CONTOUR_LEVELS = [0.5, 0.6, 0.75, 0.9]
CONTOUR_DENSITY = 12
CONTOUR_SMOOTHING_SIGMA = 0.55
CONTOUR_LABEL_FONT_SIZE = 12

CSV_FIELDS = [
    "Delta",
    "dF",
    "status",
    "residual",
    "M",
    "q",
    "Q",
    "Mh",
    "qh",
    "Qh",
    "A",
    "kappa",
    "R1",
    "gamma1",
    "accuracy",
    "highAccuracy",
    "accuracyThreshold",
    "muA",
    "nuA",
    "Dplus2",
    "Dminus2",
    "Dplus",
    "Dminus",
    "sigmaAttack",
    "gaussianAccuracy",
    "epsilonAttack",
    "fgsmAccuracy",
]


def normal_cdf(x: np.ndarray | float) -> np.ndarray | float:
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x) / math.sqrt(2.0)))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def softplus_from_g(g: np.ndarray, tau: float) -> np.ndarray:
    a = g / tau
    return tau * np.where(a > 0, a + np.log1p(np.exp(-a)), np.log1p(np.exp(a)))


def gh_nodes(n: int) -> tuple[np.ndarray, np.ndarray]:
    roots, weights = np.polynomial.hermite.hermgauss(n)
    return math.sqrt(2.0) * roots, weights / math.sqrt(math.pi)


def abs_normal_mean(mu: float, second_moment: float) -> float:
    """Return E|X| for X with mean mu and E[X^2]=second_moment."""
    variance = max(second_moment - mu**2, 1e-14)
    s = math.sqrt(variance)
    return (
        s * math.sqrt(2.0 / math.pi) * math.exp(-(mu**2) / (2.0 * variance))
        + mu * math.erf(mu / (math.sqrt(2.0) * s))
    )


NODES_1D, WEIGHTS_1D = gh_nodes(PARAMS["n_gh"])
GRID = np.array(np.meshgrid(NODES_1D, NODES_1D, NODES_1D, indexing="ij")).reshape(3, -1).T
GRID_W = np.prod(
    np.array(np.meshgrid(WEIGHTS_1D, WEIGHTS_1D, WEIGHTS_1D, indexing="ij")).reshape(3, -1).T,
    axis=1,
)


def one_dim_gaussian_expectation(func, mean: float, std: float) -> float:
    vals = func(mean + std * NODES_1D)
    return float(np.sum(WEIGHTS_1D * vals))


def local_quantities(z: np.ndarray, d_f: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tau = PARAMS["tau"]
    t1, t2, t3 = np.tanh(z[:, 0]), np.tanh(z[:, 1]), np.tanh(z[:, 2])
    s1, s2, s3 = 1.0 - t1**2, 1.0 - t2**2, 1.0 - t3**2
    g = (t1 - t3) ** 2 - (t1 - t2) ** 2 + d_f
    lam = sigmoid(g / tau)
    h = softplus_from_g(g, tau)

    g1 = 2.0 * (t2 - t3) * s1
    g2 = 2.0 * (t1 - t2) * s2
    g3 = 2.0 * (t3 - t1) * s3
    grad_g = np.stack([g1, g2, g3], axis=1)

    g11 = -4.0 * t1 * (t2 - t3) * s1
    g22 = -2.0 * s2**2 - 4.0 * t2 * (t1 - t2) * s2
    g33 = 2.0 * s3**2 - 4.0 * t3 * (t3 - t1) * s3
    g12 = 2.0 * s1 * s2
    g13 = -2.0 * s1 * s3
    g23 = np.zeros_like(g12)

    hess_g = np.zeros((z.shape[0], 3, 3))
    hess_g[:, 0, 0] = g11
    hess_g[:, 1, 1] = g22
    hess_g[:, 2, 2] = g33
    hess_g[:, 0, 1] = hess_g[:, 1, 0] = g12
    hess_g[:, 0, 2] = hess_g[:, 2, 0] = g13
    hess_g[:, 1, 2] = hess_g[:, 2, 1] = g23

    grad_h = lam[:, None] * grad_g
    hess_h = lam[:, None, None] * hess_g + (
        lam * (1.0 - lam) / tau
    )[:, None, None] * grad_g[:, :, None] * grad_g[:, None, :]
    return h, grad_h, hess_h


def thermal_stats(M: float, q: float, Q: float, d_f: float, delta: float, v: np.ndarray, y1: int):
    beta = PARAMS["beta"]
    m = PARAMS["m"]
    y = np.array([y1, -y1, y1], dtype=float)
    sqrt_Q = math.sqrt(max(Q, 1e-10))
    sqrt_qmQ = math.sqrt(max(q - Q, 1e-10))
    z = m * y[None, :] * M + delta * sqrt_Q * v[None, :] + delta * sqrt_qmQ * GRID
    h, grad, hess = local_quantities(z, d_f)
    boltz = np.exp(-beta * h)
    weights = GRID_W * boltz
    norm = weights.sum()
    if not np.isfinite(norm) or norm <= 0:
        return None
    avg_grad = (weights[:, None] * grad).sum(axis=0) / norm
    avg_hess = (weights[:, None, None] * hess).sum(axis=0) / norm
    avg_grad_outer = (
        weights[:, None, None] * grad[:, :, None] * grad[:, None, :]
    ).sum(axis=0) / norm
    avg_trace_term = np.trace(avg_hess) - beta * np.trace(avg_grad_outer)
    return avg_grad, avg_trace_term


def rs_observables(M: float, q: float, Q: float, d_f: float, delta: float, alpha: float):
    beta = PARAMS["beta"]
    m = PARAMS["m"]
    m_term = 0.0
    q_term = 0.0
    qterm_sq = 0.0
    for y1 in (1, -1):
        for v, wv0 in zip(GRID, GRID_W):
            wv = 0.5 * wv0
            stats = thermal_stats(M, q, Q, d_f, delta, v, y1)
            if stats is None:
                continue
            grad, trace_term = stats
            m_term += wv * (y1 * (grad[0] + grad[2]) - y1 * grad[1])
            q_term += wv * trace_term
            qterm_sq += wv * np.sum(grad**2)
    return {
        "Mh": -alpha * beta * m * m_term,
        "qh": alpha * beta * delta**2 * q_term / 2.0,
        "Qh": -alpha * beta**2 * delta**2 * qterm_sq,
    }


def rs_map(var: np.ndarray, d_f: float, delta: float, alpha: float):
    M, q, Q = var[:3]
    if q <= 0 or Q < 0 or q <= Q:
        return None
    obs = rs_observables(M, q, Q, d_f, delta, alpha)
    Mh, qh, Qh = obs["Mh"], obs["qh"], obs["Qh"]
    A = 2.0 * qh - Qh + PARAMS["beta"] * PARAMS["lambda"]
    if A <= 1e-7 or not np.isfinite(A):
        return None
    Q_new = (Mh**2 - Qh) / A**2
    q_new = 1.0 / A + Q_new
    M_new = Mh / A
    target = np.array([M_new, q_new, max(1e-10, min(Q_new, q_new - 1e-8)), Mh, qh, Qh])
    if not np.all(np.isfinite(target)):
        return None
    return target, A


def solve_rs(d_f: float, delta: float, alpha: float, init: np.ndarray):
    var = init.copy()
    residual = np.inf
    status = "max"
    for _ in range(PARAMS["max_iter"]):
        mapped = rs_map(var, d_f, delta, alpha)
        if mapped is None:
            return None
        target, A = mapped
        residual = float(np.linalg.norm(target - var) / max(1.0, np.linalg.norm(var)))
        var = (1.0 - PARAMS["damping"]) * var + PARAMS["damping"] * target
        var[1] = max(var[1], 1e-5)
        var[2] = max(1e-10, min(var[2], var[1] - 1e-8))
        if residual < PARAMS["tol"]:
            status = "converged"
            break
    mapped = rs_map(var, d_f, delta, alpha)
    if mapped is None:
        return None
    _, A = mapped
    return {
        "status": status,
        "dF": d_f,
        "Delta": delta,
        "alpha": alpha,
        "M": var[0],
        "q": var[1],
        "Q": var[2],
        "Mh": var[3],
        "qh": var[4],
        "Qh": var[5],
        "A": A,
        "residual": residual,
    }


def add_observables(row: dict[str, float]) -> dict[str, float]:
    M, q, delta = row["M"], row["q"], row["Delta"]
    kappa = PARAMS["m"] * M / math.sqrt(max(q, 1e-14))
    sigma = PARAMS["sigma_attack"]
    eps = PARAMS["epsilon_attack"]
    r1 = abs_normal_mean(M, q)
    gamma = r1 / math.sqrt(max(q, 1e-14))
    mu_a = one_dim_gaussian_expectation(
        np.tanh, PARAMS["m"] * M, delta * math.sqrt(max(q, 1e-14))
    )
    nu_a = one_dim_gaussian_expectation(
        lambda x: np.tanh(x) ** 2,
        PARAMS["m"] * M,
        delta * math.sqrt(max(q, 1e-14)),
    )
    dplus2 = max(0.0, 2.0 * (nu_a - mu_a**2))
    dminus2 = max(0.0, 2.0 * (nu_a + mu_a**2))
    row["kappa"] = kappa
    row["R1"] = r1
    row["gamma1"] = gamma
    row["accuracy"] = float(normal_cdf(kappa / delta))
    row["highAccuracy"] = int(row["accuracy"] >= PARAMS["accuracy_threshold"])
    row["accuracyThreshold"] = PARAMS["accuracy_threshold"]
    row["muA"] = mu_a
    row["nuA"] = nu_a
    row["Dplus2"] = dplus2
    row["Dminus2"] = dminus2
    row["Dplus"] = math.sqrt(dplus2)
    row["Dminus"] = math.sqrt(dminus2)
    row["sigmaAttack"] = sigma
    row["gaussianAccuracy"] = float(normal_cdf(kappa / math.sqrt(delta**2 + sigma**2)))
    row["epsilonAttack"] = eps
    row["fgsmAccuracy"] = float(normal_cdf((kappa - eps * gamma) / delta))
    return row


def write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in CSV_FIELDS})


def phase_matrix(rows: list[dict[str, float]], key: str) -> tuple[list[float], list[float], np.ndarray]:
    d_vals = sorted({r["dF"] for r in rows})
    delta_vals = sorted({r["Delta"] for r in rows})
    z = np.full((len(delta_vals), len(d_vals)), np.nan)
    for r in rows:
        i = delta_vals.index(r["Delta"])
        j = d_vals.index(r["dF"])
        z[i, j] = r[key]
    return d_vals, delta_vals, z


def smooth_contour_grid(
    d_vals: list[float],
    delta_vals: list[float],
    z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d_arr = np.asarray(d_vals, dtype=float)
    delta_arr = np.asarray(delta_vals, dtype=float)
    z_arr = np.asarray(z, dtype=float)

    z_for_fit = gaussian_filter(z_arr, sigma=CONTOUR_SMOOTHING_SIGMA, mode="nearest")
    spline = RectBivariateSpline(
        delta_arr,
        d_arr,
        z_for_fit,
        kx=min(3, len(delta_arr) - 1),
        ky=min(3, len(d_arr) - 1),
        s=0.0,
    )

    d_dense = np.linspace(d_arr.min(), d_arr.max(), len(d_arr) * CONTOUR_DENSITY)
    delta_dense = np.linspace(delta_arr.min(), delta_arr.max(), len(delta_arr) * CONTOUR_DENSITY)
    z_dense = spline(delta_dense, d_dense)
    return d_dense, delta_dense, np.clip(z_dense, np.nanmin(z_arr), np.nanmax(z_arr))


def draw_smooth_contours(
    ax: plt.Axes,
    d_vals: list[float],
    delta_vals: list[float],
    z: np.ndarray,
) -> None:
    levels = [
        level for level in CONTOUR_LEVELS if np.nanmin(z) <= level <= np.nanmax(z)
    ]
    if not levels:
        return

    d_dense, delta_dense, z_dense = smooth_contour_grid(d_vals, delta_vals, z)
    contours = ax.contour(
        d_dense,
        delta_dense,
        z_dense,
        levels=levels,
        colors="white",
        linewidths=0.95,
    )
    label_locations = []
    for segments in contours.allsegs:
        candidates = [segment for segment in segments if len(segment) >= 2]
        if not candidates:
            continue
        segment = max(
            candidates,
            key=lambda path: float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))),
        )
        distances = np.linalg.norm(np.diff(segment, axis=0), axis=1)
        arclength = np.concatenate(([0.0], np.cumsum(distances)))
        midpoint = 0.5 * arclength[-1]
        idx = int(np.searchsorted(arclength, midpoint))
        if idx <= 0 or idx >= len(segment):
            label_point = segment[min(max(idx, 0), len(segment) - 1)]
        else:
            span = max(arclength[idx] - arclength[idx - 1], 1e-12)
            weight = (midpoint - arclength[idx - 1]) / span
            label_point = (1.0 - weight) * segment[idx - 1] + weight * segment[idx]
        label_locations.append(tuple(label_point))

    labels = ax.clabel(
        contours,
        inline=True,
        inline_spacing=5,
        fontsize=CONTOUR_LABEL_FONT_SIZE,
        fmt="%.2f",
        manual=label_locations,
    )
    for label in labels:
        label.set_path_effects(
            [path_effects.withStroke(linewidth=1.7, foreground="black", alpha=0.45)]
        )


def plot_phase(rows: list[dict[str, float]], key: str, path: Path, title: str, label: str) -> None:
    d_vals, delta_vals, z = phase_matrix(rows, key)

    fig, ax = plt.subplots(figsize=(5.7, 4.3))
    im = ax.imshow(
        z,
        origin="lower",
        extent=[min(d_vals), max(d_vals), min(delta_vals), max(delta_vals)],
        aspect="auto",
        cmap="viridis",
        vmin=0.5,
        vmax=1.0,
        interpolation="bicubic",
    )
    draw_smooth_contours(ax, d_vals, delta_vals, z)
    ax.set_xlabel(r"triplet margin $d_{\rm F}$")
    ax.set_ylabel(r"input noise scale $\Delta$")
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, extend="min")
    cbar.set_label(label)
    cbar.set_ticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_combined_attack_phase(rows: list[dict[str, float]], path: Path) -> None:
    panels = [
        ("gaussianAccuracy", r"Gaussian attack, $\sigma=0.5$", "(a)"),
        ("fgsmAccuracy", r"FGSM-like attack, $\epsilon=0.5$", "(b)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharex=True, sharey=True)
    last_im = None

    for ax, (key, title, panel_label) in zip(axes, panels):
        d_vals, delta_vals, z = phase_matrix(rows, key)
        last_im = ax.imshow(
            z,
            origin="lower",
            extent=[min(d_vals), max(d_vals), min(delta_vals), max(delta_vals)],
            aspect="auto",
            cmap="viridis",
            vmin=0.5,
            vmax=1.0,
            interpolation="bicubic",
        )
        draw_smooth_contours(ax, d_vals, delta_vals, z)
        ax.text(
            0.0,
            1.08,
            panel_label,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color="black",
            clip_on=False,
        )
        ax.set_title(title)
        ax.set_xlabel(r"$d_{\rm F}$")

    axes[0].set_ylabel(r"$\Delta$")
    cbar = fig.colorbar(last_im, ax=axes.ravel().tolist(), extend="min", pad=0.02)
    cbar.set_label("accuracy")
    cbar.set_ticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    alpha = PARAMS["alpha"]
    d_f_values = np.round(
        np.linspace(PARAMS["d_f_min"], PARAMS["d_f_max"], PARAMS["d_f_points"]),
        10,
    )
    delta_values = np.round(
        np.linspace(PARAMS["delta_min"], PARAMS["delta_max"], PARAMS["delta_points"]),
        10,
    )
    initial = np.array([0.35, 1.0, 0.08, 0.25, 0.7, -0.05], dtype=float)

    rows: list[dict[str, float]] = []
    for delta in delta_values:
        init = initial.copy()
        for d_f in d_f_values:
            sol = solve_rs(float(d_f), float(delta), alpha, init)
            if sol is None:
                print(f"failed Delta={delta:.2f} dF={d_f:.2f}")
                continue
            sol = add_observables(sol)
            rows.append(sol)
            init = np.array([sol["M"], sol["q"], sol["Q"], sol["Mh"], sol["qh"], sol["Qh"]], dtype=float)
            if PARAMS["print_points"]:
                print(
                    f"Delta={delta:.2f} dF={d_f:.2f} status={sol['status']} "
                    f"clean={sol['accuracy']:.3f} G={sol['gaussianAccuracy']:.3f} F={sol['fgsmAccuracy']:.3f}"
                )

    write_csv(DATA_DIR / "attack_phase_grid.csv", rows)
    plot_phase(
        rows,
        "gaussianAccuracy",
        FIG_DIR / "gaussian_attack_accuracy_phase.pdf",
        rf"Gaussian attack accuracy, $\sigma={PARAMS['sigma_attack']}$",
        "accuracy",
    )
    plot_phase(
        rows,
        "fgsmAccuracy",
        FIG_DIR / "fgsm_attack_accuracy_phase.pdf",
        rf"FGSM-like accuracy, $\epsilon={PARAMS['epsilon_attack']}$",
        "accuracy",
    )
    plot_combined_attack_phase(rows, FIG_DIR / "attack_accuracy_phase_combined.pdf")
    print("wrote data/attack_phase_grid.csv")
    print("wrote fig/gaussian_attack_accuracy_phase.pdf")
    print("wrote fig/fgsm_attack_accuracy_phase.pdf")
    print("wrote fig/attack_accuracy_phase_combined.pdf")


if __name__ == "__main__":
    main()
