"""analyze_tau.py -- tau -> 0 extrapolation and tau-sensitivity metrics (task 3).

Inputs : data/tau_scan_dF_line.csv, data/tau_scan_Delta_line.csv,
         data/tau_fine_dF.csv, data/tau_beta_grid.csv
Outputs: data/tau_extrapolation.csv (+ .meta.md), logs/tau_analysis.md

For every observable O and every parameter line, O(tau) is fitted with
   linear      O = a0 + a1 tau
   quadratic   O = a0 + a1 tau + a2 tau^2
over the fine grid tau in {0.02 ... 0.5}; the intercept at tau = 0 is the
unsmoothed (ReLU) extrapolation.  The acceptance metrics are
   |O(tau=0.25) - O(tau->0)| / |O(tau->0)|        (smoothing bias)
   rmse(fit) / |O(tau=0.25) - O(tau->0)|          (extrapolation quality)
plus the tau-beta coupling test: for beta in {10,20,40} and tau in {0.1,0.25}
we compare the change of O with tau against the effective-scale hypothesis
max(tau, 1/beta).
"""
from __future__ import annotations

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
LOGS = os.path.join(ROOT, "logs")

OBS = ["accuracy", "Dplus", "Dminus", "kappa", "M", "q", "Q", "KAT", "lamAT"]
CORE = ["accuracy", "Dplus", "Dminus", "lamAT"]


def fit_line(taus, vals):
    taus = np.asarray(taus, float)
    vals = np.asarray(vals, float)
    lin = np.polyfit(taus, vals, 1)
    quad = np.polyfit(taus, vals, 2)
    lin_rmse = float(np.sqrt(np.mean((np.polyval(lin, taus) - vals) ** 2)))
    quad_rmse = float(np.sqrt(np.mean((np.polyval(quad, taus) - vals) ** 2)))
    return dict(lin_a=lin[1], lin_b=lin[0], lin_rmse=lin_rmse,
                quad_a=quad[2], quad_b=quad[1], quad_c=quad[0], quad_rmse=quad_rmse)


def main():
    rows = []
    fine_path = os.path.join(DATA, "tau_fine_dF.csv")
    if os.path.exists(fine_path):
        fine = pd.read_csv(fine_path)
        fine = fine[fine["status"] == "converged"]
        for dF, sub in fine.groupby("dF"):
            sub = sub.sort_values("tau")
            for ob in OBS:
                o025 = float(sub.loc[np.isclose(sub["tau"], 0.25), ob].iloc[0])
                o010 = float(sub.loc[np.isclose(sub["tau"], 0.10), ob].iloc[0])
                s2 = sub[sub["tau"] <= 0.25]
                f2 = fit_line(s2["tau"], s2[ob])
                extrap = f2["quad_a"] if f2["quad_rmse"] <= f2["lin_rmse"] else f2["lin_a"]
                corr = abs(o025 - extrap)
                rel = corr / abs(extrap) if extrap != 0 else np.nan
                rmse = min(f2["lin_rmse"], f2["quad_rmse"])
                rows.append(dict(line="tau_fine_dF.csv", key=float(dF), observable=ob,
                                 O_tau025=o025, O_tau010=o010,
                                 rel_change_025_010=(abs(o010 - o025) / abs(o025)),
                                 O_extrap=extrap, abs_change=corr, rel_change=rel,
                                 rmse=rmse, extrap_ok=bool(corr > 0 and rmse < 0.1 * corr),
                                 method="quadratic" if f2["quad_rmse"] <= f2["lin_rmse"]
                                 else "linear", **f2))
    out = pd.DataFrame(rows)
    if len(out):
        path = os.path.join(DATA, "tau_extrapolation.csv")
        out.to_csv(path, index=False)
        print("wrote", path, out.shape)

    lines = ["# tau sensitivity analysis (task 3)", ""]
    lines.append(f"- generated: {datetime.now().isoformat(timespec='seconds')}")
    lines.append("- inputs: data/tau_scan_dF_line.csv, data/tau_scan_Delta_line.csv, "
                 "data/tau_fine_dF.csv, data/tau_beta_grid.csv")
    lines.append("- extrapolation: least-squares linear/quadratic in tau on the sub-range "
                 "tau <= 0.25; the fit with the smaller rmse gives O(tau->0)")
    lines.append("")
    lines.append("## 1. Relative change between tau = 0.25 and tau = 0.1")
    for fname, key in (("tau_scan_dF_line.csv", "dF"),
                       ("tau_scan_Delta_line.csv", "delta"),
                       ("tau_fine_dF.csv", "dF")):
        path = os.path.join(DATA, fname)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        df = df[df["status"] == "converged"]
        for ob in CORE + ["KAT", "kappa"]:
            vals = []
            for k, s in df.groupby(key):
                s = s.sort_values("tau")
                v025 = s.loc[np.isclose(s["tau"], 0.25), ob]
                v010 = s.loc[np.isclose(s["tau"], 0.10), ob]
                if len(v025) and len(v010):
                    vals.append(abs(float(v010.iloc[0]) - float(v025.iloc[0]))
                                / abs(float(v025.iloc[0])))
            if vals:
                lines.append(f"- {fname} ({key} scan) {ob}: max {100 * max(vals):.3f}% "
                             f"over {len(vals)} lines (mean {100 * np.mean(vals):.3f}%)")
    lines.append("")
    lines.append("## 2. tau -> 0 extrapolation (fine scan, tau in [0.02, 0.25])")
    if len(out):
        for ob in CORE + ["KAT"]:
            sub = out[out["observable"] == ob]
            if sub.empty:
                continue
            lines.append(f"- {ob}: bias at tau=0.25 |O(0.25)-O(0)|/|O(0)| = "
                         f"{100 * sub['rel_change'].max():.3f}% (max over d_F), "
                         f"extrapolation rmse < 0.1*|correction| for "
                         f"{int(sub['extrap_ok'].sum())}/{len(sub)} lines")
    lines.append("")
    lines.append("## 3. tau-beta coupling (effective smoothing scale max(tau, 1/beta))")
    tb = os.path.join(DATA, "tau_beta_grid.csv")
    if os.path.exists(tb):
        d = pd.read_csv(tb)
        d = d[d["status"] == "converged"]
        for ob in CORE:
            lines.append(f"- {ob}:")
            for (beta, tau), s in d.groupby(["beta", "tau"]):
                lines.append(f"    beta={beta:g}, tau={tau:g} (max(tau,1/beta)="
                             f"{max(tau, 1 / beta):.3f}): mean={s[ob].mean():.6f}, "
                             f"std={s[ob].std():.2e} over {len(s)} d_F values")
    with open(os.path.join(LOGS, "tau_analysis.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
