import csv
import math
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "fig"
DATA_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)


PARAMS = {
    "N": 100,
    "m": 1.0,
    "Delta": 0.55,
    "lambda_reg": 0.8,
    "tau": 0.25,
    "epochs": 1400,
    "lr": 0.055,
    "test_per_class": 2500,
}

D_F_VALUES = np.arange(0.0, 6.0 + 1e-9, 0.5)
ALPHA_VALUES = [0.2, 1.0]
SEEDS = [0, 1, 2]
GAUSSIAN_SIGMAS = [0.25, 0.50]
FGSM_EPSILONS = [0.50, 1.00]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_gaussian(labels: torch.Tensor, n_dim: int, m: float, delta: float) -> torch.Tensor:
    labels = labels.to(torch.float32).view(-1, 1)
    mean = m * labels / n_dim
    noise = delta * torch.randn(labels.shape[0], n_dim) / math.sqrt(n_dim)
    return mean + noise


def make_triplets(alpha: float, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    set_seed(10_000 + seed)
    n_dim = PARAMS["N"]
    p_triplets = max(2, int(round(alpha * n_dim)))
    ya = torch.where(torch.rand(p_triplets) > 0.5, torch.ones(p_triplets), -torch.ones(p_triplets))
    yp = ya.clone()
    yn = -ya
    xa = sample_gaussian(ya, n_dim, PARAMS["m"], PARAMS["Delta"])
    xp = sample_gaussian(yp, n_dim, PARAMS["m"], PARAMS["Delta"])
    xn = sample_gaussian(yn, n_dim, PARAMS["m"], PARAMS["Delta"])
    return xa, xp, xn


def make_test(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    set_seed(20_000 + seed)
    n = PARAMS["test_per_class"]
    y = torch.cat([torch.ones(n), -torch.ones(n)])
    x = sample_gaussian(y, PARAMS["N"], PARAMS["m"], PARAMS["Delta"])
    return x, y


def softplus_triplet_loss(g: torch.Tensor, tau: float) -> torch.Tensor:
    return tau * torch.nn.functional.softplus(g / tau)


def orient_weight(w: torch.Tensor, x_test: torch.Tensor, y_test: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        if torch.mean(y_test * torch.tanh(x_test @ w)) < 0:
            return -w
    return w


def evaluate(w: torch.Tensor, x_test: torch.Tensor, y_test: torch.Tensor) -> dict[str, float]:
    with torch.no_grad():
        emb = torch.tanh(x_test @ w)
        acc = torch.mean((y_test * emb > 0).to(torch.float32)).item()
        field = x_test @ w
        signed_field = y_test * field
        plus = emb[y_test > 0].cpu().numpy()
        minus = emb[y_test < 0].cpu().numpy()
        dplus2 = float(np.var(plus, ddof=0) + np.var(minus, ddof=0))
        dminus2 = float(np.var(plus, ddof=0) + np.var(minus, ddof=0) + (plus.mean() - minus.mean()) ** 2)
        mean_margin = float(dminus2 - dplus2)
        mean_abs = float(np.mean(np.abs(emb.cpu().numpy())))
        signed_field_mean = float(torch.mean(signed_field).item())
        signed_field_var = float(torch.var(signed_field, unbiased=False).item())
    return {
        "accuracy": acc,
        "Dplus2": dplus2,
        "Dminus2": dminus2,
        "margin_gap": mean_margin,
        "mean_abs_embedding": mean_abs,
        "signed_field_mean": signed_field_mean,
        "signed_field_var": signed_field_var,
    }


def evaluate_gaussian_noise(
    w: torch.Tensor, x_test: torch.Tensor, y_test: torch.Tensor, sigma: float, seed: int
) -> float:
    set_seed(30_000 + seed + int(round(1000 * sigma)))
    noise = sigma * torch.randn_like(x_test) / math.sqrt(PARAMS["N"])
    with torch.no_grad():
        emb = torch.tanh((x_test + noise) @ w)
        return torch.mean((y_test * emb > 0).to(torch.float32)).item()


def evaluate_fgsm(w: torch.Tensor, x_test: torch.Tensor, y_test: torch.Tensor, epsilon: float) -> float:
    with torch.no_grad():
        delta = -y_test.view(-1, 1) * epsilon * torch.sign(w).view(1, -1) / PARAMS["N"]
        emb = torch.tanh((x_test + delta) @ w)
        return torch.mean((y_test * emb > 0).to(torch.float32)).item()


def train_one(alpha: float, d_f: float, seed: int) -> dict[str, float]:
    set_seed(seed)
    xa, xp, xn = make_triplets(alpha, seed)
    x_test, y_test = make_test(seed)
    n_dim = PARAMS["N"]
    p_triplets = xa.shape[0]

    w = torch.nn.Parameter(torch.randn(n_dim) * 0.8)
    opt = torch.optim.Adam([w], lr=PARAMS["lr"])
    tau = PARAMS["tau"]
    lambda_reg = PARAMS["lambda_reg"]

    best_loss = float("inf")
    best_w = None
    for epoch in range(PARAMS["epochs"]):
        opt.zero_grad(set_to_none=True)
        fa = torch.tanh(xa @ w)
        fp = torch.tanh(xp @ w)
        fn = torch.tanh(xn @ w)
        d_pos = (fa - fp) ** 2
        d_neg = (fa - fn) ** 2
        g = d_pos - d_neg + d_f
        empirical = softplus_triplet_loss(g, tau).mean()
        reg = 0.5 * lambda_reg * torch.sum(w * w) / p_triplets
        loss = empirical + reg
        loss.backward()
        opt.step()
        value = float(loss.detach())
        if value < best_loss:
            best_loss = value
            best_w = w.detach().clone()

    assert best_w is not None
    best_w = orient_weight(best_w, x_test, y_test)
    metrics = evaluate(best_w, x_test, y_test)
    with torch.no_grad():
        fa = torch.tanh(xa @ best_w)
        fp = torch.tanh(xp @ best_w)
        fn = torch.tanh(xn @ best_w)
        train_g = (fa - fp) ** 2 - (fa - fn) ** 2 + d_f
        hinge_violation = torch.mean((train_g > 0).to(torch.float32)).item()
        train_softplus = softplus_triplet_loss(train_g, tau).mean().item()
        norm2 = torch.sum(best_w * best_w).item()
        m_order = torch.mean(best_w).item()
        q_order = norm2 / n_dim
        r1_order = torch.mean(torch.abs(best_w)).item()
        gamma1 = r1_order / math.sqrt(max(q_order, 1e-12))
        kappa = PARAMS["m"] * m_order / math.sqrt(max(q_order, 1e-12))
        train_g_mean = torch.mean(train_g).item()
        train_g_std = torch.std(train_g, unbiased=False).item()

    robust_metrics: dict[str, float] = {}
    for sigma in GAUSSIAN_SIGMAS:
        key = f"gaussian_acc_sigma_{str(sigma).replace('.', 'p')}"
        robust_metrics[key] = evaluate_gaussian_noise(best_w, x_test, y_test, sigma, seed)
    for eps in FGSM_EPSILONS:
        key = f"fgsm_acc_eps_{str(eps).replace('.', 'p')}"
        robust_metrics[key] = evaluate_fgsm(best_w, x_test, y_test, eps)

    return {
        "alpha": alpha,
        "dF": d_f,
        "seed": seed,
        "P": p_triplets,
        "N": n_dim,
        "loss": best_loss,
        "train_softplus": train_softplus,
        "hinge_violation": hinge_violation,
        "norm2": norm2,
        "M": m_order,
        "q": q_order,
        "R1": r1_order,
        "gamma1": gamma1,
        "kappa": kappa,
        "train_g_mean": train_g_mean,
        "train_g_std": train_g_std,
        "weight_vector": best_w.cpu().numpy(),
        **robust_metrics,
        **metrics,
    }


def write_rows(path: Path, rows: list[dict[str, float]]) -> None:
    keys = [k for k in rows[0].keys() if k != "weight_vector"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in keys})


def aggregate(rows: list[dict[str, float]]) -> list[dict[str, float]]:
    grouped: dict[tuple[float, float], list[dict[str, float]]] = {}
    for row in rows:
        grouped.setdefault((row["alpha"], row["dF"]), []).append(row)
    out = []
    metrics = [
        "accuracy",
        "Dplus2",
        "Dminus2",
        "margin_gap",
        "hinge_violation",
        "norm2",
        "M",
        "q",
        "R1",
        "gamma1",
        "kappa",
        "signed_field_mean",
        "signed_field_var",
        "train_softplus",
        "train_g_mean",
        "train_g_std",
        "loss",
    ]
    metrics += [f"gaussian_acc_sigma_{str(s).replace('.', 'p')}" for s in GAUSSIAN_SIGMAS]
    metrics += [f"fgsm_acc_eps_{str(e).replace('.', 'p')}" for e in FGSM_EPSILONS]
    for (alpha, d_f), vals in sorted(grouped.items()):
        item = {"alpha": alpha, "dF": d_f, "count": len(vals)}
        for key in metrics:
            arr = np.array([v[key] for v in vals], dtype=float)
            item[f"{key}_mean"] = float(arr.mean())
            item[f"{key}_std"] = float(arr.std(ddof=0))
        weights = [np.asarray(v["weight_vector"], dtype=float) for v in vals]
        if len(weights) >= 2:
            pair_q = []
            for i in range(len(weights)):
                for j in range(i + 1, len(weights)):
                    pair_q.append(float(np.dot(weights[i], weights[j]) / PARAMS["N"]))
            pair_q_arr = np.array(pair_q, dtype=float)
            item["Q_pair_mean"] = float(pair_q_arr.mean())
            item["Q_pair_std"] = float(pair_q_arr.std(ddof=0))
        else:
            item["Q_pair_mean"] = float("nan")
            item["Q_pair_std"] = float("nan")
        out.append(item)
    return out


def read_theory_rows(alpha: float) -> list[dict[str, str]]:
    path = DATA_DIR / "extended_rs_scan.csv"
    if not path.exists():
        path = DATA_DIR / "rs_solutions.csv"
    rows = []
    with path.open() as f:
        for row in csv.DictReader(f):
            if abs(float(row["alpha"]) - alpha) < 1e-9:
                rows.append(row)
    rows.sort(key=lambda r: float(r["dF"]))
    return rows


def read_theory(alpha: float) -> dict[str, np.ndarray]:
    rows = read_theory_rows(alpha)
    return {
        "dF": np.array([float(r["dF"]) for r in rows]),
        "accuracy": np.array([float(r["accuracy"]) for r in rows]),
        "M": np.array([float(r["M"]) for r in rows]),
        "q": np.array([float(r["q"]) for r in rows]),
        "Q": np.array([float(r["Q"]) for r in rows]),
        "KAT": np.array([float(r["KAT"]) for r in rows]),
        "lambdaAT": np.array([float(r["lambdaAT"]) for r in rows]),
        "Dplus2": np.array([float(r["Dplus2"]) for r in rows]),
        "Dminus2": np.array([float(r["Dminus2"]) for r in rows]),
        "Dplus": np.sqrt(np.maximum(0.0, [float(r["Dplus2"]) for r in rows])),
        "Dminus": np.sqrt(np.maximum(0.0, [float(r["Dminus2"]) for r in rows])),
    }


def write_theory_experiment_comparison(agg_rows: list[dict[str, float]]) -> None:
    theory_by_key: dict[tuple[float, float], dict[str, str]] = {}
    for alpha in ALPHA_VALUES:
        for r in read_theory_rows(alpha):
            theory_by_key[(round(float(r["alpha"]), 10), round(float(r["dF"]), 10))] = r

    out: list[dict[str, float | str]] = []
    for row in agg_rows:
        key = (round(float(row["alpha"]), 10), round(float(row["dF"]), 10))
        th = theory_by_key.get(key)
        if th is None:
            continue
        item: dict[str, float | str] = {"alpha": row["alpha"], "dF": row["dF"]}
        for name in ["M", "q", "Q", "accuracy", "Dplus2", "Dminus2", "marginGap2", "kappa", "KAT", "lambdaAT"]:
            item[f"theory_{name}"] = float(th[name])
        exp_map = {
            "M": "M_mean",
            "q": "q_mean",
            "Q": "Q_pair_mean",
            "accuracy": "accuracy_mean",
            "Dplus2": "Dplus2_mean",
            "Dminus2": "Dminus2_mean",
            "marginGap2": "margin_gap_mean",
            "kappa": "kappa_mean",
        }
        for name, key_name in exp_map.items():
            item[f"experiment_{name}"] = row[key_name]
            item[f"delta_{name}"] = row[key_name] - float(th[name])
        for sigma in GAUSSIAN_SIGMAS:
            label = str(sigma).replace(".", "p")
            theory_acc = 0.5 * (1.0 + math.erf(float(th["kappa"]) / math.sqrt(2.0 * (PARAMS["Delta"] ** 2 + sigma**2))))
            item[f"theory_gaussian_acc_sigma_{label}"] = theory_acc
            item[f"experiment_gaussian_acc_sigma_{label}"] = row[f"gaussian_acc_sigma_{label}_mean"]
        for eps in FGSM_EPSILONS:
            label = str(eps).replace(".", "p")
            gamma = max(row["gamma1_mean"], 1e-12)
            # Use the measured gamma1 because gamma1 is an l1-shape parameter not fixed by the RS order parameters alone.
            theory_acc = 0.5 * (1.0 + math.erf((float(th["kappa"]) - eps * gamma) / (math.sqrt(2.0) * PARAMS["Delta"])))
            item[f"theory_fgsm_acc_eps_{label}"] = theory_acc
            item[f"experiment_fgsm_acc_eps_{label}"] = row[f"fgsm_acc_eps_{label}_mean"]
        out.append(item)

    path = DATA_DIR / "nn_theory_observable_comparison.csv"
    if out:
        keys = list(out[0].keys())
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(out)


def plot_comparison(agg_rows: list[dict[str, float]]) -> None:
    alpha = 1.0
    exp = [r for r in agg_rows if abs(r["alpha"] - alpha) < 1e-12]
    exp.sort(key=lambda r: r["dF"])
    d_f = np.array([r["dF"] for r in exp])
    dplus = np.sqrt(np.maximum(0.0, [r["Dplus2_mean"] for r in exp]))
    dminus = np.sqrt(np.maximum(0.0, [r["Dminus2_mean"] for r in exp]))
    dplus_err = np.array([r["Dplus2_std"] for r in exp]) / (2 * np.maximum(dplus, 1e-9))
    dminus_err = np.array([r["Dminus2_std"] for r in exp]) / (2 * np.maximum(dminus, 1e-9))
    acc = np.array([r["accuracy_mean"] for r in exp])
    acc_err = np.array([r["accuracy_std"] for r in exp])
    violation = np.array([r["hinge_violation_mean"] for r in exp])

    theory = read_theory(alpha)
    plt.rcParams.update({"font.size": 11, "mathtext.fontset": "cm"})

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), constrained_layout=True)
    axes[0].plot(theory["dF"], theory["Dplus"], color="#1f77b4", label=r"theory $D_+$")
    axes[0].errorbar(d_f, dplus, yerr=dplus_err, fmt="o", color="#1f77b4", mfc="white", label=r"experiment $D_+$")
    axes[0].axvline(4.0, color="0.35", ls="--", lw=1.2, label=r"$d_{\rm F}=4$")
    axes[0].set_xlabel(r"$d_{\rm F}$")
    axes[0].set_ylabel(r"$D_+$")
    axes[0].legend(frameon=False)

    axes[1].plot(theory["dF"], theory["Dminus"], color="#d62728", label=r"theory $D_-$")
    axes[1].errorbar(d_f, dminus, yerr=dminus_err, fmt="s", color="#d62728", mfc="white", label=r"experiment $D_-$")
    axes[1].axvline(4.0, color="0.35", ls="--", lw=1.2, label=r"$d_{\rm F}=4$")
    axes[1].set_xlabel(r"$d_{\rm F}$")
    axes[1].set_ylabel(r"$D_-$")
    axes[1].legend(frameon=False)
    fig.savefig(FIG_DIR / "theory_experiment_Dpm_vs_dF.pdf")
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(5.4, 3.4), constrained_layout=True)
    ax1.plot(theory["dF"], theory["accuracy"], color="#2ca02c", label="theory accuracy")
    ax1.errorbar(d_f, acc, yerr=acc_err, fmt="o", color="#2ca02c", mfc="white", label="experiment accuracy")
    ax1.set_xlabel(r"$d_{\rm F}$")
    ax1.set_ylabel("accuracy")
    ax1.set_ylim(0.45, 1.02)
    ax1.axvline(4.0, color="0.35", ls="--", lw=1.2, label=r"$d_{\rm F}=4$")
    ax2 = ax1.twinx()
    ax2.plot(d_f, violation, color="#9467bd", ls=":", marker="^", label="triplet violation")
    ax2.set_ylabel("training violation fraction")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, frameon=False, loc="lower right")
    fig.savefig(FIG_DIR / "theory_experiment_accuracy_vs_dF.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), constrained_layout=True)
    axes[0].plot(theory["dF"], theory["M"], color="#1f77b4", label="theory")
    axes[0].errorbar(d_f, [r["M_mean"] for r in exp], yerr=[r["M_std"] for r in exp], fmt="o", color="#1f77b4", mfc="white", label="experiment")
    axes[0].set_ylabel(r"$M$")
    axes[1].plot(theory["dF"], theory["q"], color="#d62728", label="theory")
    axes[1].errorbar(d_f, [r["q_mean"] for r in exp], yerr=[r["q_std"] for r in exp], fmt="s", color="#d62728", mfc="white", label="experiment")
    axes[1].set_ylabel(r"$q$")
    axes[2].plot(theory["dF"], theory["Q"], color="#9467bd", label="theory")
    axes[2].errorbar(d_f, [r["Q_pair_mean"] for r in exp], yerr=[r["Q_pair_std"] for r in exp], fmt="^", color="#9467bd", mfc="white", label="experiment")
    axes[2].set_ylabel(r"$Q$")
    for ax in axes:
        ax.set_xlabel(r"$d_{\rm F}$")
        ax.legend(frameon=False)
    fig.savefig(FIG_DIR / "theory_experiment_order_params_vs_dF.pdf")
    plt.close(fig)

    sigma_label = str(GAUSSIAN_SIGMAS[-1]).replace(".", "p")
    eps_label = str(FGSM_EPSILONS[-1]).replace(".", "p")
    comparison_path = DATA_DIR / "nn_theory_observable_comparison.csv"
    if comparison_path.exists():
        comp = []
        with comparison_path.open() as f:
            for r in csv.DictReader(f):
                if abs(float(r["alpha"]) - alpha) < 1e-12:
                    comp.append(r)
        comp.sort(key=lambda r: float(r["dF"]))
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), constrained_layout=True)
        x = np.array([float(r["dF"]) for r in comp])
        axes[0].plot(x, [float(r[f"theory_gaussian_acc_sigma_{sigma_label}"]) for r in comp], "-", color="#2ca02c", label="theory")
        axes[0].plot(x, [float(r[f"experiment_gaussian_acc_sigma_{sigma_label}"]) for r in comp], "o", color="#2ca02c", mfc="white", label="experiment")
        axes[0].set_title(rf"Gaussian noise $\sigma={GAUSSIAN_SIGMAS[-1]}$")
        axes[0].set_xlabel(r"$d_{\rm F}$")
        axes[0].set_ylabel("robust accuracy")
        axes[0].set_ylim(0.45, 1.02)
        axes[0].legend(frameon=False)
        axes[1].plot(x, [float(r[f"theory_fgsm_acc_eps_{eps_label}"]) for r in comp], "-", color="#d62728", label="theory")
        axes[1].plot(x, [float(r[f"experiment_fgsm_acc_eps_{eps_label}"]) for r in comp], "s", color="#d62728", mfc="white", label="experiment")
        axes[1].set_title(rf"FGSM-like attack $\epsilon={FGSM_EPSILONS[-1]}$")
        axes[1].set_xlabel(r"$d_{\rm F}$")
        axes[1].set_ylim(0.45, 1.02)
        axes[1].legend(frameon=False)
        fig.savefig(FIG_DIR / "theory_experiment_robust_accuracy_vs_dF.pdf")
        plt.close(fig)

    small = [r for r in agg_rows if abs(r["alpha"] - 0.2) < 1e-12]
    if small:
        small.sort(key=lambda r: r["dF"])
        fig, ax = plt.subplots(figsize=(5.4, 3.4), constrained_layout=True)
        ax.plot([r["dF"] for r in exp], [r["accuracy_mean"] for r in exp], "o-", label=r"$\alpha=1.0$")
        ax.plot([r["dF"] for r in small], [r["accuracy_mean"] for r in small], "s-", label=r"$\alpha=0.2$")
        ax.axvline(4.0, color="0.35", ls="--", lw=1.2)
        ax.set_xlabel(r"$d_{\rm F}$")
        ax.set_ylabel("experimental accuracy")
        ax.set_ylim(0.45, 1.02)
        ax.legend(frameon=False)
        fig.savefig(FIG_DIR / "experiment_alpha_comparison_vs_dF.pdf")
        plt.close(fig)


def main() -> None:
    rows = []
    for alpha in ALPHA_VALUES:
        for d_f in D_F_VALUES:
            for seed in SEEDS:
                row = train_one(alpha, float(d_f), seed)
                rows.append(row)
                print(
                    f"alpha={alpha:.1f} dF={d_f:.1f} seed={seed} "
                    f"acc={row['accuracy']:.4f} Dp={math.sqrt(row['Dplus2']):.4f} "
                    f"Dm={math.sqrt(row['Dminus2']):.4f} viol={row['hinge_violation']:.3f}"
                )

    raw_path = DATA_DIR / "nn_triplet_gaussian_raw.csv"
    agg_path = DATA_DIR / "nn_triplet_gaussian_summary.csv"
    write_rows(raw_path, rows)
    agg_rows = aggregate(rows)
    write_rows(agg_path, agg_rows)
    write_theory_experiment_comparison(agg_rows)
    plot_comparison(agg_rows)
    print(f"wrote {raw_path}")
    print(f"wrote {agg_path}")
    print("wrote fig/theory_experiment_Dpm_vs_dF.pdf")
    print("wrote fig/theory_experiment_accuracy_vs_dF.pdf")
    print("wrote fig/theory_experiment_order_params_vs_dF.pdf")
    print("wrote fig/theory_experiment_robust_accuracy_vs_dF.pdf")
    print("wrote fig/experiment_alpha_comparison_vs_dF.pdf")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    main()
