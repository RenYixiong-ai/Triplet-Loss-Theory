import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 8,
    'axes.titlesize': 8,
    'axes.labelsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
})

csv_path = "data/theory_results/alpha_lambda_phase_dF3_d08.csv"
df = pd.read_csv(csv_path)
df_mean = df.groupby(["alpha", "lambda_w"]).mean(numeric_only=True).reset_index()

alpha_vals = np.sort(df_mean["alpha"].unique())
lambda_vals = np.sort(df_mean["lambda_w"].unique())

dx = np.median(np.diff(alpha_vals)) if len(alpha_vals) > 1 else 1.0
dy = np.median(np.diff(lambda_vals)) if len(lambda_vals) > 1 else 1.0
extent = [
    alpha_vals[0] - dx / 2,
    alpha_vals[-1] + dx / 2,
    lambda_vals[0] - dy / 2,
    lambda_vals[-1] + dy / 2,
]


def grid_from(value_col):
    grid = (
        df_mean.pivot(index="lambda_w", columns="alpha", values=value_col)
        .reindex(index=lambda_vals, columns=alpha_vals)
    )
    return grid.values


cm = 1 / 2.54

fig, axes = plt.subplots(
    1, 3,
    figsize=(18 * cm, 5 * cm),
    constrained_layout=False,
)
fig.subplots_adjust(left=0.08, right=1.0, bottom=0.2, top=0.89, wspace=0.2)

axA, axB, axC = axes

x_ticks = [0.3, 0.9, 1.5]
y_ticks = [0.1, 0.3, 0.5]

# ============================================================
# (a) Accuracy
# ============================================================
sc = axA.imshow(
    grid_from("accuracy"),
    origin="lower",
    aspect="auto",
    extent=extent,
    cmap="viridis",
    vmin=0.5,
    vmax=0.95,
    interpolation="nearest",
)
axA.set_xticks(x_ticks)
axA.set_yticks(y_ticks)
axA.tick_params(axis="both", direction="in")
cbar = fig.colorbar(sc, ax=axA, ticks=[0.55, 0.75, 0.95])
cbar.ax.tick_params(axis="both", direction="in")
title = cbar.ax.set_title("Accuracy", fontsize=8)
title.set_clip_on(False)
axA.set_xlabel(r"$\alpha$")
axA.set_ylabel(r"$\lambda$")

# ============================================================
# (b) D_minus
# ============================================================
sc = axB.imshow(
    grid_from("D_minus"),
    origin="lower",
    aspect="auto",
    extent=extent,
    cmap="viridis",
    vmin=0.9,
    vmax=1.8,
    interpolation="nearest",
)
axB.set_xticks(x_ticks)
axB.set_yticks(y_ticks)
axB.tick_params(axis="both", direction="in")
cbar = fig.colorbar(sc, ax=axB, ticks=[1.0, 1.4, 1.8])
cbar.ax.tick_params(axis="both", direction="in")
title = cbar.ax.set_title(r"$D_-$", fontsize=8)
title.set_clip_on(False)
axB.set_xlabel(r"$\alpha$")

# ============================================================
# (c) D_plus
# ============================================================
sc = axC.imshow(
    grid_from("D_plus"),
    origin="lower",
    aspect="auto",
    extent=extent,
    cmap="viridis",
    vmin=0.5,
    vmax=1.1,
    interpolation="nearest",
)
axC.set_xticks(x_ticks)
axC.set_yticks(y_ticks)
axC.tick_params(axis="both", direction="in")
cbar = fig.colorbar(sc, ax=axC, ticks=[0.5, 0.8, 1.1])
cbar.ax.tick_params(axis="both", direction="in")
title = cbar.ax.set_title(r"$D_+$", fontsize=8)
title.set_clip_on(False)
axC.set_xlabel(r"$\alpha$")

# ============================================================
# Panel labels
# ============================================================
for i, ax in enumerate(axes):
    ax.text(
        -0.21, 1.13, f"({chr(ord('a') + i)})",
        transform=ax.transAxes,
        fontsize=9, fontweight="bold", va="top", clip_on=False,
    )

plt.savefig("Fig-alpha-lambda.png", dpi=300)
plt.savefig("Fig-alpha-lambda.pdf")
plt.close()
