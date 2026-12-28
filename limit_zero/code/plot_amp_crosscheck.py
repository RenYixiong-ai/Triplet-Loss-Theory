"""Plot the AMP / GD / RS three-way cross-check (Task 3, revised).

Reads data/amp_vs_gd_vs_rs.csv (new protocol: amp_tap_raw on the ORIGINAL
hinge objective, KKT residuals, |M| with the Z2 note, deviations from the
RS saddle).  Panels: (M, q) per instance vs the RS prediction, KKT residual
and |w_amp - w_gd|.

Output: figures/amp_crosscheck.pdf
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
FIG = ROOT.parent / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DATA / "amp_vs_gd_vs_rs.csv"))
    ap.add_argument("--out", default=str(FIG / "amp_crosscheck.pdf"))
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.csv)))
    seeds = sorted({int(r["seed"]) for r in rows})

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # panel 1: M vs RS prediction
    ax = axes[0, 0]
    for r in rows:
        if r["method"] == "amp_tap_raw":
            ax.scatter([r["N"]], [abs(float(r["M"]))], color="C0", s=40,
                       label="AMP ($|M|$, Z2)" if r["seed"] == str(seeds[0]) else None)
            ax.scatter([r["N"]], [float(r["refM"])], color="C1", marker="^", s=40,
                       label="RS $M$" if r["seed"] == str(seeds[0]) else None)
    ax.set_xlabel("$N$")
    ax.set_ylabel("$M$")
    ax.set_title("|M|: AMP vs RS ($Z_2$-normalized)")
    ax.legend(fontsize=8)

    # panel 2: q vs RS prediction
    ax = axes[0, 1]
    for r in rows:
        if r["method"] == "amp_tap_raw":
            ax.scatter([r["N"]], [float(r["q"])], color="C0", s=40,
                       label="AMP" if r["seed"] == str(seeds[0]) else None)
            ax.scatter([r["N"]], [float(r["refQ"])], color="C1", marker="^", s=40,
                       label="RS" if r["seed"] == str(seeds[0]) else None)
    ax.set_xlabel("$N$")
    ax.set_ylabel("$q$")
    ax.set_title("q: AMP vs RS")
    ax.legend(fontsize=8)

    # panel 3: relative deviations d|M|, dq (both methods)
    ax = axes[1, 0]
    for meth, c in [("amp_tap_raw", "C0"), ("gd_hinge", "C2")]:
        xs = [int(r["N"]) + (0 if meth == "amp_tap_raw" else 12)
              for r in rows if r["method"] == meth]
        ys = [100 * float(r["dM_rel"]) for r in rows if r["method"] == meth]
        ax.scatter(xs, ys, color=c, label=meth)
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_xlabel("$N$")
    ax.set_ylabel("deviation from RS (%)")
    ax.set_title("d|M| (%) vs RS (<1% acceptance)")
    ax.legend(fontsize=8)

    # panel 4: KKT residuals
    ax = axes[1, 1]
    for r in rows:
        ax.scatter([int(r["N"])], [float(r["kktRel"])],
                   color="C0" if r["method"] == "amp_tap_raw" else "C2",
                   marker="o" if r["method"] == "amp_tap_raw" else "s", s=40)
    ax.set_yscale("log")
    ax.set_xlabel("$N$")
    ax.set_ylabel("KKT residual (original hinge)")
    ax.set_title("original-objective stationarity at the fixed point")
    fig.suptitle("AMP-TAP (original objective) vs GD vs zero-T RS "
                 "(Δ=0.3, dF=5, λ=0.8, α=1; same init, same objective)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
