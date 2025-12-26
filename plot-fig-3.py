import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

exp_gauss_dir = "gauss_results"

margin_list       = np.load(os.path.join(exp_gauss_dir, "margin_list.npy"))
d_pos_mean_list   = np.load(os.path.join(exp_gauss_dir, "d_pos_mean_list.npy"))
d_pos_std_list    = np.load(os.path.join(exp_gauss_dir, "d_pos_std_list.npy"))
d_neg_mean_list   = np.load(os.path.join(exp_gauss_dir, "d_neg_mean_list.npy"))
d_neg_std_list    = np.load(os.path.join(exp_gauss_dir, "d_neg_std_list.npy"))

d_pos_mean_list = np.sqrt(np.array(d_pos_mean_list))
d_neg_mean_list = np.sqrt(np.array(d_neg_mean_list))

phase_dir = "theory_phase"

records = []
for fname in os.listdir(phase_dir):
    if fname.endswith(".json"):
        fpath = os.path.join(phase_dir, fname)
        try:
            with open(fpath, "r") as f:
                data = json.load(f)
        except: print(fpath)

        dF    = data["params"]["dF"]
        delta = data["params"]["delta"]
        acc   = data["results"]["acc"]
        D_inter   = data["results"]["D_inter"]
        D_intra   = data["results"]["D_intra"]

        records.append([dF, delta, acc, D_inter, D_intra])

df = pd.DataFrame(records, columns=["dF", "delta", "acc", "D_inter", "D_intra"])
df_theory = df.groupby(["dF", "delta"], as_index=False).mean()

set_target = 0.1
delta_target= df_theory["delta"].iloc[(df_theory["delta"] - set_target).abs().argmin()]

df_sel_theory = df_theory[df_theory["delta"] == delta_target].copy()

# =====================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 8,
    'axes.titlesize': 8,
    'axes.labelsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
})
cm = 1 / 2.54

fig, axes = plt.subplots(
    1, 2,
    figsize=(8.5 * cm, 3 * cm),
    width_ratios=[1, 1],
    constrained_layout=False
)
fig.subplots_adjust(left=0.12, right=0.99, bottom=0.14, top=0.99, wspace=0.35)

# =====================================================
# =====================================================
ax = axes[0]

linewidth  = 1

df_list = df_sel_theory["dF"][::3]
D_inter_list = df_sel_theory["D_inter"][::3]

ax.plot(
    df_list,
    D_inter_list,
    marker="o",
    markersize=1.5,
    linewidth=linewidth,
    label=r"Theory"
)

ax.plot(
    margin_list,
    d_neg_mean_list,
    marker="s",
    markersize=2.2,
    linewidth=linewidth,
    label=r"Exp."
)

ax.set_xlim(-0.25, 5.2)
ax.set_ylim(0.4, 2.1)
ax.tick_params(axis='both', direction='in')
ax.set_xlabel(r"$d_F$")
ax.set_ylabel(r"$D_-$")
ax.legend()

# =====================================================
# =====================================================

ax = axes[1]
D_intra_list = df_sel_theory["D_intra"][::3]
ax.plot(
    df_list,
    D_intra_list,
    marker="o",
    markersize=1.5,
    linewidth=linewidth,
)
ax.plot(
    margin_list,
    d_pos_mean_list,
    marker="s",
    markersize=2.2,
    linewidth=linewidth,
)

ax.tick_params(axis='both', direction='in')
ax.set_xlim(-0.25, 5.2)
ax.set_ylim(-0.006, 0.115)
ax.set_yticks([0.0, 0.1])
ax.set_xlabel(r"$d_F$")
ax.set_ylabel(r"$D_+$")
ax.yaxis.labelpad = 0

# =====================================================
plt.savefig("Fig-3.png", dpi=300)
plt.savefig("Fig-3.pdf")
plt.close()