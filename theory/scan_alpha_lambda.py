import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import replica


DEFAULT_ALPHA_VALUES = [0.10, 0.20, 0.40, 0.80, 1.20, 2.00, 3.00, 4.00]
DEFAULT_LAMBDA_VALUES = [0.01, 0.03, 0.05, 0.10, 0.20]


def solve_fixed_point(
    *,
    m,
    delta,
    alpha,
    beta,
    dF,
    lambda_w,
    sample_num,
    seed,
    max_iter,
    max_restart,
    lr,
    tol,
):
    rng = np.random.default_rng(seed)
    best = None

    for _ in range(max_restart):
        v1 = rng.standard_normal(sample_num)
        u1 = rng.standard_normal(sample_num)
        v2 = rng.standard_normal(sample_num)
        u2 = rng.standard_normal(sample_num)
        v3 = rng.standard_normal(sample_num)
        u3 = rng.standard_normal(sample_num)

        M = 1.5 + 0.1 * rng.random()
        Q = 2.0 + rng.random()
        q = Q + 0.5 + 0.01 * rng.random()
        opt = replica.AdamOptimizer(lr=lr)

        for iteration in range(1, max_iter + 1):
            try:
                q = max(q, Q + 1e-8)
                q_hat, Q_hat, M_hat = replica.update_qQM_hat(
                    m, delta, alpha, beta, M, Q, q, dF, v1, u1, v2, u2, v3, u3
                )
                q_target, Q_target, M_target = replica.update_qQM(
                    q_hat, Q_hat, M_hat, beta, lambda_w
                )

                values = np.array([q_target, Q_target, M_target], dtype=float)
                if not np.all(np.isfinite(values)) or q_target <= 0:
                    raise FloatingPointError("invalid fixed-point update")

                params = opt.update(
                    {"Q": Q, "q": q, "M": M},
                    {"Q": Q_target - Q, "q": q_target - q, "M": M_target - M},
                )
                Q_new = float(params["Q"])
                q_new = float(params["q"])
                M_new = float(params["M"])

                if not np.all(np.isfinite([Q_new, q_new, M_new])) or q_new <= 0:
                    raise FloatingPointError("invalid optimizer update")

                residual = max(abs(Q_new - Q), abs(q_new - q), abs(M_new - M))
                Q, q, M = Q_new, max(q_new, Q_new + 1e-8), M_new

                if best is None or residual < best["residual"]:
                    best = {
                        "Q": Q,
                        "q": q,
                        "M": M,
                        "residual": residual,
                        "iterations": iteration,
                        "converged": residual < tol,
                    }

                if residual < tol:
                    return best
            except FloatingPointError:
                break

    if best is None:
        raise RuntimeError(
            f"no valid fixed-point estimate for alpha={alpha}, lambda={lambda_w}"
        )

    best["converged"] = best["residual"] < tol
    return best


def distance_observables(*, m, delta, q, M, seed, sample_num):
    rng = np.random.default_rng(seed)
    u1 = rng.standard_normal(sample_num)
    u2 = rng.standard_normal(sample_num)
    scale = delta * math.sqrt(max(q, 1e-12))

    a1 = np.tanh(m * M + scale * u1)
    a1_prime = np.tanh(m * M + scale * u2)
    a2 = np.tanh(-m * M + scale * u2)

    d_plus = math.sqrt(float(np.mean((a1 - a1_prime) ** 2)))
    d_minus = math.sqrt(float(np.mean((a1 - a2) ** 2)))
    return d_plus, d_minus


def accuracy_observable(*, m, delta, q, M):
    eps_g = 0.5 * (1.0 - math.erf(M * m / (delta * math.sqrt(2.0 * q))))
    return 1.0 - eps_g


def run_scan(args):
    records = []
    for lambda_idx, lambda_w in enumerate(args.lambda_values):
        for alpha_idx, alpha in enumerate(args.alpha_values):
            seed = args.seed + 1000 * lambda_idx + alpha_idx
            fixed = solve_fixed_point(
                m=args.m,
                delta=args.delta,
                alpha=alpha,
                beta=args.beta,
                dF=args.dF,
                lambda_w=lambda_w,
                sample_num=args.sample_num,
                seed=seed,
                max_iter=args.max_iter,
                max_restart=args.max_restart,
                lr=args.lr,
                tol=args.tol,
            )
            d_plus, d_minus = distance_observables(
                m=args.m,
                delta=args.delta,
                q=fixed["q"],
                M=fixed["M"],
                seed=seed + 1_000_000,
                sample_num=args.distance_sample_num,
            )
            accuracy = accuracy_observable(
                m=args.m, delta=args.delta, q=fixed["q"], M=fixed["M"]
            )
            records.append(
                {
                    "alpha": alpha,
                    "lambda_w": lambda_w,
                    "accuracy": accuracy,
                    "D_plus": d_plus,
                    "D_minus": d_minus,
                    "Q": fixed["Q"],
                    "q": fixed["q"],
                    "M": fixed["M"],
                    "residual": fixed["residual"],
                    "iterations": fixed["iterations"],
                    "converged": fixed["converged"],
                }
            )
            print(
                f"alpha={alpha:.3g} lambda={lambda_w:.3g} "
                f"acc={accuracy:.4f} D-={d_minus:.4f} D+={d_plus:.4f} "
                f"res={fixed['residual']:.2e}"
            )
    return records


def write_csv(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dF",
        "delta",
        "beta",
        "alpha",
        "lambda_w",
        "accuracy",
        "D_minus",
        "D_plus",
        "Q",
        "q",
        "M",
        "residual",
        "iterations",
        "converged",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def plot_scan(records, output_path):
    alphas = np.array(sorted({r["alpha"] for r in records}))
    lambdas = np.array(sorted({r["lambda_w"] for r in records}))

    grids = {}
    for key in ["accuracy", "D_minus", "D_plus"]:
        grid = np.full((len(lambdas), len(alphas)), np.nan)
        for r in records:
            i = int(np.where(lambdas == r["lambda_w"])[0][0])
            j = int(np.where(alphas == r["alpha"])[0][0])
            grid[i, j] = r[key]
        grids[key] = grid

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
        }
    )

    cm = 1 / 2.54
    fig, axes = plt.subplots(1, 3, figsize=(18 * cm, 5.2 * cm))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.23, top=0.87, wspace=0.34)

    configs = [
        ("accuracy", "Accuracy", (0.5, 1.0), [0.6, 0.8, 1.0]),
        ("D_minus", r"$D_-$", None, None),
        ("D_plus", r"$D_+$", None, None),
    ]

    for ax, (key, title, limits, ticks) in zip(axes, configs):
        image = ax.imshow(
            grids[key],
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="viridis",
            vmin=None if limits is None else limits[0],
            vmax=None if limits is None else limits[1],
        )
        ax.set_xlabel(r"$\alpha=P/N$")
        ax.set_ylabel(r"$\lambda$")
        ax.set_xticks(np.arange(len(alphas)))
        ax.set_xticklabels([f"{x:g}" for x in alphas], rotation=45)
        ax.set_yticks(np.arange(len(lambdas)))
        ax.set_yticklabels([f"{x:g}" for x in lambdas])
        ax.tick_params(axis="both", direction="in")
        cbar = fig.colorbar(image, ax=ax, ticks=ticks)
        cbar.ax.tick_params(axis="both", direction="in")
        cbar.ax.set_title(title, fontsize=8)

    for i, ax in enumerate(axes):
        ax.text(
            -0.25,
            1.16,
            f"({chr(ord('a') + i)})",
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            va="top",
            clip_on=False,
        )

    fig.suptitle(
        rf"$d_F={records[0]['dF']:g}$, $\Delta={records[0]['delta']:g}$, "
        rf"$\beta={records[0]['beta']:g}$",
        y=0.99,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Scan alpha and lambda dependence in the RS equations."
    )
    parser.add_argument("--output", type=Path, default=Path("data/theory_results/alpha_lambda_dependence.pdf"))
    parser.add_argument("--csv", type=Path, default=Path("data/theory_results/alpha_lambda_dependence.csv"))
    parser.add_argument("--m", type=float, default=1.0)
    parser.add_argument("--delta", type=float, default=0.5)
    parser.add_argument("--dF", type=float, default=2.0)
    parser.add_argument("--beta", type=float, default=20.0)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--sample-num", type=int, default=80)
    parser.add_argument("--distance-sample-num", type=int, default=20_000)
    parser.add_argument("--max-iter", type=int, default=1200)
    parser.add_argument("--max-restart", type=int, default=3)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20260413)
    parser.add_argument(
        "--alpha-values",
        type=float,
        nargs="+",
        default=DEFAULT_ALPHA_VALUES,
    )
    parser.add_argument(
        "--lambda-values",
        type=float,
        nargs="+",
        default=DEFAULT_LAMBDA_VALUES,
    )
    return parser.parse_args()


def main():
    args = parse_args()
    records = run_scan(args)
    for record in records:
        record["dF"] = args.dF
        record["delta"] = args.delta
        record["beta"] = args.beta
    write_csv(records, args.csv)
    plot_scan(records, args.output)
    print(f"wrote {args.csv}")
    print(f"wrote {args.output}")
    print(f"wrote {args.output.with_suffix('.png')}")


if __name__ == "__main__":
    main()
