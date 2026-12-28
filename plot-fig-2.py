import os
import json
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

theory_phase_path = "data/theory_phase"

theory_phase_records = []
for file_name in os.listdir(theory_phase_path):
    if file_name.endswith(".json"):
        file_path = os.path.join(theory_phase_path, file_name)
        try:
            with open(file_path, "r") as f:
                data = json.load(f)
        except:
            print(f"Error File: {file_path}")
            continue

        dF    = data["params"]["dF"]
        delta = data["params"]["delta"]
        acc   = data["results"]["acc"]
        D_inter   = data["results"]["D_inter"]
        D_intra   = data["results"]["D_intra"]

        theory_phase_records.append([dF, delta, acc, D_inter, D_intra])

theory_phase_df = pd.DataFrame(theory_phase_records, columns=["dF", "delta", "acc", "D_inter", "D_intra"])
df_mean = theory_phase_df.groupby(["dF", "delta"]).mean().reset_index()


cm = 1 / 2.54

fig, axes = plt.subplots(
    1, 3,
    figsize=(18 * cm, 5 * cm),
    constrained_layout=False
)
fig.subplots_adjust(left=0.05, right=1.0, bottom=0.2, top=0.89, wspace=0.2)

axB = axes[0]
axC = axes[1]
axD = axes[2]


x_ticks = [0.0, 1.0, 2.0, 3.0, 4.0]
y_ticks = [0.0, 1.0, 2.0]

dF_vals = np.sort(df_mean["dF"].unique())
delta_vals = np.sort(df_mean["delta"].unique())

dx = np.median(np.diff(dF_vals)) if len(dF_vals) > 1 else 1.0
dy = np.median(np.diff(delta_vals)) if len(delta_vals) > 1 else 1.0
extent = [
    dF_vals[0] - dx / 2,
    dF_vals[-1] + dx / 2,
    delta_vals[0] - dy / 2,
    delta_vals[-1] + dy / 2,
]

def grid_from(value_col):
    grid = (
        df_mean.pivot(index="delta", columns="dF", values=value_col)
        .reindex(index=delta_vals, columns=dF_vals)
    )
    return grid.values

# ============================================================
# Phase Diagram -- Accuracy
# ============================================================

sc = axB.imshow(
    grid_from("acc"),
    origin="lower",
    aspect="auto",
    extent=extent,
    cmap="viridis",
    vmin=0.5,
    vmax=1.0,
    interpolation="nearest",
)

# Derive the labelled accuracy contour from the same grid as the heatmap.
accuracy = grid_from("acc")
if np.nanmin(accuracy) < 0.90 < np.nanmax(accuracy):
    cs = axB.contour(dF_vals, delta_vals, accuracy, levels=[0.90],
                     colors="red", linewidths=1.2)
    axB.clabel(cs, fmt="%.2f", fontsize=7, inline=True)

axB.set_xlim(0, 4.5)
axB.set_xticks(x_ticks)
axB.set_ylim(0, 2.5)
axB.set_yticks(y_ticks)
axB.tick_params(axis='both', direction='in')

cbar = fig.colorbar(sc, ax=axB, ticks=[0.6, 0.8, 1.0])
cbar.ax.tick_params(axis='both', direction='in')
title = cbar.ax.set_title("Accuracy", fontsize=8)
title.set_clip_on(False)
axB.set_xlabel(r"$d_F$")
axB.set_ylabel(r"$\Delta$")

# ============================================================
# Phase Diagram -- D_inter
# ============================================================

sc = axC.imshow(
    grid_from("D_inter"),
    origin="lower",
    aspect="auto",
    extent=extent,
    cmap="viridis",
    vmin=0.5,
    vmax=2.0,
    interpolation="nearest",
)
axC.set_xlim(0, 4.5)
axC.set_xticks(x_ticks)
axC.set_ylim(0, 2.5)
axC.set_yticks(y_ticks)
axC.tick_params(axis='both', direction='in')

vmin = df_mean["D_inter"].min()
vmax = df_mean["D_inter"].max()

cbar = fig.colorbar(sc, ax=axC, ticks=[0.8, 1.4, 2.0])
cbar.ax.tick_params(axis='both', direction='in')
title = cbar.ax.set_title(r"$D_-$", fontsize=8)
title.set_clip_on(False)

axC.set_xlabel(r"$d_F$")
axC.set_ylabel(r"$\Delta$")

# ============================================================
# (d) Phase Diagram -- D_intra
# ============================================================

sc = axD.imshow(
    grid_from("D_intra"),
    origin="lower",
    aspect="auto",
    extent=extent,
    cmap="viridis",
    vmin=0.0,
    vmax=1.0,
    interpolation="nearest",
)
axD.set_xlim(0, 4.5)
axD.set_xticks(x_ticks)
axD.set_ylim(0, 2.5)
axD.set_yticks(y_ticks)
axD.tick_params(axis='both', direction='in')

vmin = df_mean["D_intra"].min()
vmax = df_mean["D_intra"].max()

cbar = fig.colorbar(sc, ax=axD, ticks=[0.2, 0.6, 1.0])
cbar.ax.tick_params(axis='both', direction='in')
title = cbar.ax.set_title(r"$D_+$", fontsize=8)
title.set_clip_on(False)

axD.set_xlabel(r"$d_F$")
axD.set_ylabel(r"$\Delta$")

# ============================================================

axes[0].text(-0.21, 1.13, "(a)", transform=axes[0].transAxes,
        fontsize=9, fontweight="bold", va="top", clip_on=False)

axes[1].text(-0.21, 1.13, "(b)", transform=axes[1].transAxes,
        fontsize=9, fontweight="bold", va="top", clip_on=False)

axes[2].text(-0.21, 1.13, "(c)", transform=axes[2].transAxes,
        fontsize=9, fontweight="bold", va="top", clip_on=False)

# ============================================================
# 保存 & 显示
# ============================================================

plt.savefig("Fig-2.png", dpi=300)
plt.savefig("Fig-2.pdf")
plt.close()
