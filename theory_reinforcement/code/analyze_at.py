"""analyze_at.py -- AT boundary extraction and stability summary (task 1).

Inputs : data/at_boundary_fig2_grid.csv, data/at_alpha_scan.csv
Outputs: data/at_boundary_fig2_contour.csv, data/at_line_delta_at_vs_alpha.csv
         logs/at_analysis.md

The lambda_AT = 0 contour is extracted by monotone linear interpolation of
lambda_AT along Delta for every dF column (and along dF for every Delta row);
both estimates are reported so that the overlay can be drawn without any
extrapolation outside the computed grid.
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


def crossing(x, y):
    """First monotone sign change of y(x) -> linearly interpolated x."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    idx = np.where(np.diff(np.sign(y)) != 0)[0]
    if len(idx) == 0:
        return np.nan
    i = idx[0]
    if y[i + 1] == y[i]:
        return float(x[i])
    return float(x[i] + (x[i + 1] - x[i]) * (-y[i]) / (y[i + 1] - y[i]))


def extract_contour(df, group_cols):
    rows = []
    for key, sub in df.groupby(group_cols):
        if not isinstance(key, tuple):
            key = (key,)
        rec = dict(zip(group_cols, key))
        base = dict(rec)
        for dF, s in sub.groupby("dF"):
            s = s.sort_values("delta")
            rec2 = dict(base, dF=float(dF))
            rec2["Delta_AT"] = crossing(s["delta"], s["lamAT"])
            rec2["sweep"] = "delta"
            rows.append(rec2)
        for delta, s in sub.groupby("delta"):
            s = s.sort_values("dF")
            rec2 = dict(base, delta=float(delta))
            rec2["dF_AT"] = crossing(s["dF"], s["lamAT"])
            rec2["sweep"] = "dF"
            rows.append(rec2)
    return pd.DataFrame(rows)


def main():
    lines = ["# AT (replicon) stability analysis (task 1)", ""]
    lines.append(f"- generated: {datetime.now().isoformat(timespec='seconds')}")
    f2 = os.path.join(DATA, "at_boundary_fig2_grid.csv")
    if os.path.exists(f2):
        df = pd.read_csv(f2)
        df = df[df["status"] == "converged"]
        cont = extract_contour(df, ["lam"])
        out = os.path.join(DATA, "at_boundary_fig2_contour.csv")
        cont.to_csv(out, index=False)
        lines.append(f"## Fig. 2 grid (alpha = {df['alpha'].iloc[0]:g})")
        for lam, s in df.groupby("lam"):
            frac = float((s["lamAT"] < 0).mean())
            lines.append(f"- lambda = {lam:g}: RS-unstable fraction of the "
                         f"{s['dF'].nunique()}x{s['delta'].nunique()} grid = {100 * frac:.2f}%")
            cc = cont[np.isclose(cont["lam"], lam)]
            delta_line = cc.dropna(subset=["Delta_AT"]).sort_values("dF")
            if len(delta_line):
                lines.append(f"    Delta_AT(dF): min {delta_line['Delta_AT'].min():.3f}, "
                             f"max {delta_line['Delta_AT'].max():.3f}")
        lines.append(f"- contour file: {os.path.basename(out)} ({len(cont)} rows, "
                     "dF-sweep and Delta-sweep estimates)")
    a1 = os.path.join(DATA, "at_alpha_scan.csv")
    if os.path.exists(a1):
        df = pd.read_csv(a1)
        df = df[df["status"] == "converged"]
        cont = extract_contour(df, ["alpha"])
        out = os.path.join(DATA, "at_line_delta_at_vs_alpha.csv")
        cont.to_csv(out, index=False)
        lines.append("")
        lines.append("## alpha scan at lambda = 0.8")
        for alpha, s in df.groupby("alpha"):
            frac = float((s["lamAT"] < 0).mean())
            cc = cont[np.isclose(cont["alpha"], alpha)].dropna(subset=["Delta_AT"])
            dmin = cc["Delta_AT"].min() if len(cc) else np.nan
            dmax = cc["Delta_AT"].max() if len(cc) else np.nan
            lines.append(f"- alpha = {alpha:g}: unstable fraction = {100 * frac:.2f}%, "
                         f"Delta_AT(dF) in [{dmin:.3f}, {dmax:.3f}]")
    with open(os.path.join(LOGS, "at_analysis.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
