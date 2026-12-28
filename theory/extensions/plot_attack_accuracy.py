import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def normal_cdf(x: np.ndarray) -> np.ndarray:
    erfc_vec = np.vectorize(math.erfc)
    return 0.5 * erfc_vec(-x / math.sqrt(2.0))


def fgsm_accuracy(epsilon: np.ndarray, kappa: float, delta: float, gamma: float) -> np.ndarray:
    """Accuracy Phi((kappa - gamma epsilon)/delta)."""
    return normal_cdf((kappa - gamma * epsilon) / delta)


def gaussian_accuracy(sigma: np.ndarray, kappa: float, delta: float) -> np.ndarray:
    """Accuracy Phi(kappa/sqrt(delta^2 + sigma^2))."""
    return normal_cdf(kappa / np.sqrt(delta**2 + sigma**2))


def main() -> None:
    out_dir = Path("fig")
    out_dir.mkdir(exist_ok=True)

    delta = 0.6
    gamma = 0.8
    eps_grid = np.linspace(0.0, 2.5, 400)
    kappas = [0.6, 1.0, 1.5]

    plt.figure(figsize=(5.2, 3.7))
    for kappa in kappas:
        plt.plot(
            eps_grid,
            fgsm_accuracy(eps_grid, kappa=kappa, delta=delta, gamma=gamma),
            lw=2,
            label=fr"$\kappa={kappa}$",
        )
    plt.axhline(0.5, color="0.35", ls="--", lw=1.2)
    plt.xlabel(r"FGSM attack strength $\epsilon$")
    plt.ylabel("classification accuracy")
    plt.title(rf"FGSM-like attack, $\Delta={delta}$, $\gamma_1={gamma}$")
    plt.ylim(0.0, 1.02)
    plt.xlim(eps_grid.min(), eps_grid.max())
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_dir / "fgsm_accuracy_attack_strength.pdf")
    plt.close()

    sigma_grid = np.linspace(0.0, 2.5, 400)
    plt.figure(figsize=(5.2, 3.7))
    kappa = 1.0
    plt.plot(
        eps_grid,
        fgsm_accuracy(eps_grid, kappa=kappa, delta=delta, gamma=gamma),
        lw=2,
        label="FGSM-like",
    )
    plt.plot(
        sigma_grid,
        gaussian_accuracy(sigma_grid, kappa=kappa, delta=delta),
        lw=2,
        label="Gaussian noise",
    )
    plt.axhline(0.5, color="0.35", ls="--", lw=1.2)
    plt.xlabel("attack/noise strength")
    plt.ylabel("classification accuracy")
    plt.title(rf"Two perturbation models, $\kappa={kappa}$, $\Delta={delta}$")
    plt.ylim(0.0, 1.02)
    plt.xlim(0.0, 2.5)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_dir / "fgsm_vs_gaussian_accuracy.pdf")
    plt.close()

    print("Exported figures:")
    print(out_dir / "fgsm_accuracy_attack_strength.pdf")
    print(out_dir / "fgsm_vs_gaussian_accuracy.pdf")


if __name__ == "__main__":
    main()
