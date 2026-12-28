"""merge_parts.py -- merge the chunked scan parts into the final data files.

The chunk parts live in data/parts/<group>_<i>.csv; this script concatenates
them (sorted), writes the final CSV and its .meta.md, and appends a line to
logs/scan_log.md documenting the provenance.
"""
from __future__ import annotations

import glob
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
PARTS = os.path.join(DATA, "parts")
LOGS = os.path.join(ROOT, "logs")


def vals(df, col):
    """Actual parameter values (not the number of distinct values)."""
    if col not in df.columns:
        return "n/a"
    v = sorted(pd.unique(df[col].dropna()))
    if len(v) <= 8:
        return ", ".join(f"{x:g}" if isinstance(x, (int, float, np.floating)) else str(x)
                         for x in v)
    if isinstance(v[0], (int, float, np.floating)):
        return f"{len(v)} values in [{v[0]:g}, {v[-1]:g}]"
    return f"{len(v)} values"


def param_line(df) -> str:
    return ("m=" + vals(df, "m") + ", beta=" + vals(df, "beta")
            + ", tau=" + vals(df, "tau") + ", lam=" + vals(df, "lam")
            + ", alpha=" + vals(df, "alpha") + ", dF=" + vals(df, "dF")
            + ", delta=" + vals(df, "delta"))

GROUPS = {
    "alpha_scan": "alpha_scan.csv",
    "lambda_scan": "lambda_scan.csv",
    "at_alpha": "at_alpha_scan.csv",
    "at_fig2": "at_boundary_fig2_grid.csv",
    "ref_points_highacc": "ref_points_highacc.csv",
}


def main():
    for group, out in GROUPS.items():
        files = sorted(glob.glob(os.path.join(PARTS, group + "_*.csv")))
        # ref_points_highacc is a single chunk without an index suffix
        single = os.path.join(PARTS, group + ".csv")
        if os.path.exists(single):
            files.append(single)
        if not files:
            continue
        frames = [pd.read_csv(f) for f in files]
        df = pd.concat(frames, ignore_index=True)
        df = df.drop_duplicates(subset=["alpha", "dF", "delta", "tau", "beta", "lam", "m"],
                                keep="first")
        df = df.sort_values(["alpha", "delta", "dF", "lam", "tau"]).reset_index(drop=True)
        out_path = os.path.join(DATA, out)
        df.to_csv(out_path, index=False)
        nconv = int((df["status"] == "converged").sum())
        with open(out_path + ".meta.md", "w") as fh:
            fh.write(f"# {out}\n\n")
            fh.write(f"- generated: {datetime.now().isoformat(timespec='seconds')}\n")
            fh.write("- generator: theory_reinforcement/code/run_scan.py, chunked by "
                     "code/run_chunks.sh, merged by code/merge_parts.py\n")
            fh.write(f"- parts: {', '.join(os.path.basename(f) for f in files)}\n")
            fh.write("- solver: code/rs_core.py, matched Gauss-Hermite quadrature n_v=10, "
                     "n_u=5, fixed-point relative residual < 1e-10\n")
            fh.write(f"- points: {len(df)}, converged: {nconv} "
                     "(non-converged rows carry NaN and status != converged)\n")
            fh.write("- parameters: " + param_line(df) + "\n")
            fh.write("- quadrature uncertainty: ~1e-3 relative on K_AT at n_v=10 "
                     "(see logs/quadrature_convergence.md)\n")
        print(f"merged {len(files)} parts -> {out_path} ({len(df)} rows, {nconv} converged)")
        with open(os.path.join(LOGS, "scan_log.md"), "a") as fh:
            fh.write(f"| {datetime.now().isoformat(timespec='seconds')} | {group} (merged) | "
                     f"{out} | {len(df)} | {nconv} | - | n_v=10 n_u=5 | "
                     f"merge_parts.py from {len(files)} parts |\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
