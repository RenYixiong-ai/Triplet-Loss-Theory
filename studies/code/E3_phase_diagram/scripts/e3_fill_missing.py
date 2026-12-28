"""e3_fill_missing.py -- re-run ONLY the missing phase-diagram lines (R1-M2 W6).

The A-plan continuation run was stopped before the slow high-alpha/high-margin
lines finished, leaving gaps in the (alpha,Delta) and (alpha,dF) grids.  This
script re-runs just those lines (same continuation + E1 warm start + Newton-first
solver, production N=16384) under a fresh tag; the result is merged locally with
the existing `2026-12-02_cont_ad*.csv` / `cont_adf*.csv`.

Usage:
  python scripts/e3_fill_missing.py --grid phase_alpha_Delta --tag 2026-12-16_fill_ad  --shard K N
  python scripts/e3_fill_missing.py --grid phase_alpha_dF   --tag 2026-12-16_fill_adf --shard K N
"""
from __future__ import annotations

import argparse
import os
import sys

import e3_io as IO
import e3_phase_continuation as PC
import e3_lib as L  # noqa: F401 (keeps import graph identical to continuation)

# (alpha, dF) lines to RE-RUN: the broken transition regions reported by the user.
# dF=2, Delta 0.9-1.1, alpha 1.0-2.3 -> alpha=1.2,1.8,2.5
# dF=4, Delta 0.7-1.2, alpha 0.4-2.3 -> alpha=0.5,0.8,1.2,1.8,2.5
MISSING_AD = [
    (1.2, 2.0), (1.8, 2.0), (2.5, 2.0),
    (0.5, 4.0), (0.8, 4.0), (1.2, 4.0), (1.8, 4.0), (2.5, 4.0),
]

# (alpha, Delta) lines to RE-RUN: the Delta=0.9 and Delta=1.0 panels of the
# (alpha,dF) grid, where the earlier "newton-only maxfev=40" run missed the
# aligned branch (large 0.5 blocks in the phase diagram).  All 8 alpha for each.
MISSING_ADF = (
    [(a, 0.9) for a in (0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.8, 2.5)]
    + [(a, 1.0) for a in (0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.8, 2.5)]
)


def line_job(grid, cfg, alpha, fixed_val):
    """Build the same job dict as e3_phase_continuation.line_jobs for one line."""
    g = cfg["grids"][grid]
    lam = float(cfg["fixed"]["lambda"])
    tau = float(cfg["fixed"]["tau"])
    if grid == "phase_alpha_Delta":
        return dict(alpha=float(alpha), dF=float(fixed_val),
                    vals=[float(x) for x in g["Delta"]], sweep="Delta", lam=lam, tau=tau)
    # phase_alpha_dF
    return dict(alpha=float(alpha), Delta=float(fixed_val),
                vals=[float(x) for x in g["dF"]], sweep="dF", lam=lam, tau=tau)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True, choices=["phase_alpha_Delta", "phase_alpha_dF"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", default="phase_diagram_v1.json")
    ap.add_argument("--shard", type=int, nargs=2, required=True, metavar=("K", "N"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    cfg = IO.load_config(args.config)
    ref, _ = PC.load_reference(cfg)
    PC._E1 = PC.load_e1_ref()

    missing = MISSING_AD if args.grid == "phase_alpha_Delta" else MISSING_ADF
    k, n = args.shard
    lines = [ln for i, ln in enumerate(missing) if i % n == k]

    rows = []
    for (alpha, fx) in lines:
        job = line_job(args.grid, cfg, alpha, fx)
        try:
            rows.extend(PC.run_line(job, cfg, ref, fp_cap=60,
                                    newton_only=False, newton_maxfev=60,
                                    soft_tol=1e-3))
        except Exception as exc:
            print(f"[e3-fill] line a={alpha} fx={fx} EXC {exc}", flush=True)

    path = IO.data_path(f"{args.tag}_shard{k}of{n}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    IO.write_csv(path, PC.FIELDS, rows,
                 dict(task="E3_phase_diagram", script="e3_fill_missing.py",
                      grid=args.grid, tag=args.tag, shard=args.shard,
                      missing_lines=lines))
    print(f"[e3-fill] wrote {IO.rel(path)} rows={len(rows)} lines={len(lines)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
