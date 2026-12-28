"""run_scan.py -- production parameter scans for the theory_reinforcement tasks.

Every scan is fully parameterized on the command line (grids are never hard
coded into the solver); the named --group values only supply *default* grids
which can be overridden.  Each run writes
    <out>.csv          per-point results (one row per solved RS saddle point)
    <out>.csv.meta.md  generator, exact command line, parameters, tolerance
and appends a line to logs/scan_log.md.

Points are organised in *lines* and solved with warm-start continuation along
each line (rs_core.scan_lines), which is ~5x cheaper than cold-starting every
point.  --line-split subdivides long lines to expose more parallelism.

Usage examples
    python3 run_scan.py --group tau_dF_line --out data/tau_scan_dF_line.csv --workers 12
    python3 run_scan.py --group at_alpha --out data/at_alpha_scan.csv --n-v 12 --workers 12
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from rs_core import Params, scan_lines  # noqa: E402

DATA = os.path.join(ROOT, "data")
LOGS = os.path.join(ROOT, "logs")

M_REF, BETA_REF, TAU_REF, LAM_REF = 1.0, 20.0, 0.25, 0.8
FIG2_ALPHA, FIG2_LAM = 2.0, 0.05          # parameters of the main-text Fig. 2 source data
ALPHAS_AT = (0.3, 0.6, 0.9, 1.5, 3.0)     # task 1.3
TAUS = (0.05, 0.1, 0.25, 0.5)             # task 3
DF_GRID = np.round(np.arange(0.0, 4.0 + 1e-9, 0.25), 6)          # 17 points
DL_GRID = np.round(np.arange(0.0, 2.5 + 1e-9, 0.125), 6)         # 21 points
DL_LINE = np.round(np.arange(0.0, 2.5 + 1e-9, 0.15625), 6)       # 17 points


def build_lines(args):
    """Return (lines, meta) where lines is a list of lists of Params."""
    g, m, beta = args.group, args.m, args.beta

    def P(**kw):
        d = dict(m=m, beta=beta, lam=args.lam, tau=args.tau, alpha=args.alpha,
                 dF=args.dF_rep, delta=args.delta_rep, n_v=args.n_v, n_u=args.n_u)
        d.update(kw)
        return Params(**d)

    lines = []
    if g == "tau_dF_line":
        for tau in args.tau_list:
            for c in range(args.line_split):
                lines.append([P(tau=tau, dF=f) for f in np.array_split(args.dF_list,
                                                                       args.line_split)[c]])
    elif g == "tau_delta_line":
        for tau in args.tau_list:
            for c in range(args.line_split):
                lines.append([P(tau=tau, delta=d) for d in np.array_split(args.delta_list,
                                                                          args.line_split)[c]])
    elif g == "tau_sweep_dF":
        for dF in args.dF_list:
            lines.append([P(dF=dF, tau=t) for t in args.tau_list])
    elif g == "tau_sweep_delta":
        for delta in args.delta_list:
            lines.append([P(delta=delta, tau=t) for t in args.tau_list])
    elif g == "tau_beta_grid":
        for beta2 in args.beta_list:
            for tau in args.tau_list:
                lines.append([P(beta=beta2, tau=tau, dF=f) for f in args.dF_list])
    elif g == "at_fig2":
        for lam in args.lam_list:
            for delta in args.delta_list:
                lines.append([P(lam=lam, tau=args.tau, alpha=args.alpha, delta=delta, dF=f)
                              for f in args.dF_list])
    elif g == "at_alpha":
        for alpha in args.alpha_list:
            for delta in args.delta_list:
                lines.append([P(alpha=alpha, delta=delta, dF=f) for f in args.dF_list])
    elif g == "alpha_scan":
        for alpha in args.alpha_list:
            for delta in args.delta_list:
                lines.append([P(alpha=alpha, delta=delta, dF=f) for f in args.dF_list])
    elif g == "lambda_scan":
        for lam in args.lam_list:
            for delta in args.delta_list:
                lines.append([P(lam=lam, delta=delta, dF=f) for f in args.dF_list])
    elif g == "dF_alpha_phase":
        for alpha in args.alpha_list:
            lines.append([P(alpha=alpha, dF=f) for f in args.dF_list])
    elif g == "dF_lambda_phase":
        for lam in args.lam_list:
            lines.append([P(lam=lam, dF=f) for f in args.dF_list])
    elif g == "ref_points":
        for (alpha, dF, delta, tau, lam, beta2) in [
                (0.3, 1.0, 0.5, 0.25, 0.8, 20.0),
                (0.6, 2.0, 0.8, 0.25, 0.8, 20.0),
                (1.5, 0.5, 0.3, 0.25, 0.8, 20.0),
                (2.0, 1.0, 0.5, 0.25, 0.05, 20.0),
                (2.0, 1.0, 0.5, 0.10, 0.05, 20.0),
                (0.3, 1.0, 0.5, 0.10, 0.8, 40.0),
                (0.3, 1.0, 0.5, 0.50, 0.8, 10.0),
                (3.0, 3.0, 1.5, 0.25, 0.8, 20.0)]:
            lines.append([P(alpha=alpha, dF=dF, delta=delta, tau=tau, lam=lam, beta=beta2)])
    else:
        raise SystemExit(f"unknown group {g}")
    lines = [ln for ln in lines if len(ln) > 0]
    return lines


def parse():
    ap = argparse.ArgumentParser(description="theory_reinforcement production scans")
    ap.add_argument("--group", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--m", type=float, default=M_REF)
    ap.add_argument("--beta", type=float, default=BETA_REF)
    ap.add_argument("--lam", type=float, default=LAM_REF)
    ap.add_argument("--tau", type=float, default=TAU_REF)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--dF-rep", type=float, default=1.5, dest="dF_rep")
    ap.add_argument("--delta-rep", type=float, default=0.5, dest="delta_rep")
    ap.add_argument("--dF-list", default=None, dest="dF_list")
    ap.add_argument("--delta-list", default=None, dest="delta_list")
    ap.add_argument("--alpha-list", default=None, dest="alpha_list")
    ap.add_argument("--lam-list", default=None, dest="lam_list")
    ap.add_argument("--tau-list", default=None, dest="tau_list")
    ap.add_argument("--beta-list", default=None, dest="beta_list")
    ap.add_argument("--line-split", type=int, default=1, dest="line_split")
    ap.add_argument("--line-slice", default=None, dest="line_slice",
                    help="START:END slice of the line list (for chunked execution)")
    ap.add_argument("--n-v", type=int, default=10, dest="n_v")
    ap.add_argument("--n-u", type=int, default=5, dest="n_u")
    ap.add_argument("--tol", type=float, default=1e-11)
    ap.add_argument("--max-iter", type=int, default=500, dest="max_iter")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    args.dF_list = [float(t) for t in (args.dF_list.split(",") if args.dF_list else DF_GRID)]
    args.delta_list = [float(t) for t in (args.delta_list.split(",") if args.delta_list else DL_GRID)]
    if args.alpha_list:
        args.alpha_list = [float(t) for t in args.alpha_list.split(",")]
    elif args.group == "at_alpha":
        args.alpha_list = list(ALPHAS_AT)
    else:
        args.alpha_list = list(np.round(np.geomspace(0.05, 5.0, 26), 8))
    if args.lam_list:
        args.lam_list = [float(t) for t in args.lam_list.split(",")]
    elif args.group == "at_fig2":
        args.lam_list = [FIG2_LAM, LAM_REF]
    else:
        args.lam_list = list(np.round(np.geomspace(0.01, 2.0, 22), 8))
    args.tau_list = ([float(t) for t in args.tau_list.split(",")] if args.tau_list
                     else list(TAUS))
    args.beta_list = ([float(t) for t in args.beta_list.split(",")] if args.beta_list
                      else [10.0, 20.0, 40.0])
    return args


def main():
    args = parse()
    if args.group == "at_fig2" and args.alpha == 1.0:
        args.alpha = FIG2_ALPHA
    lines = build_lines(args)
    if args.line_slice:
        a, b = (int(t) for t in args.line_slice.split(":"))
        lines = lines[a:b]
    ntot = sum(len(l) for l in lines)
    print(f"[run_scan] group={args.group} lines={len(lines)} points={ntot} "
          f"n_v={args.n_v} n_u={args.n_u} workers={args.workers}", flush=True)
    t0 = time.time()
    out = scan_lines(lines, tol=args.tol, max_iter=args.max_iter, n_v=args.n_v,
                     n_u=args.n_u, workers=args.workers)
    wall = time.time() - t0
    rows = []
    for ln, res in zip(lines, out):
        for p, r in zip(ln, res):
            row = dict(p.as_dict())
            row.pop("n_v", None)
            row.pop("n_u", None)
            row.update({k: r.get(k, np.nan) for k in
                        ("status", "residual", "iterations", "M", "q", "Q", "Mh", "qh", "Qh",
                         "A", "KAT", "lamAT", "kappa", "accuracy", "Dminus", "Dplus",
                         "Dminus2", "Dplus2")})
            row["n_v"], row["n_u"] = args.n_v, args.n_u
            row["seconds"] = r.get("seconds", np.nan)
            rows.append(row)
    df = pd.DataFrame(rows)
    out_path = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    nconv = int((df["status"] == "converged").sum())
    print(f"[run_scan] wrote {out_path}  ({nconv}/{len(df)} converged, {wall:.1f}s wall)",
          flush=True)
    with open(out_path + ".meta.md", "w") as fh:
        fh.write(f"# {os.path.basename(out_path)}\n\n")
        fh.write(f"- generated: {datetime.now().isoformat(timespec='seconds')}\n")
        fh.write(f"- generator: theory_reinforcement/code/run_scan.py --group {args.group}\n")
        fh.write(f"- command: {' '.join(sys.argv)}\n")
        fh.write("- solver: theory_reinforcement/code/rs_core.py, matched Gauss-Hermite "
                 f"quadrature n_v={args.n_v}, n_u={args.n_u}\n")
        fh.write(f"- convergence: fixed-point relative residual < {args.tol:g}, "
                 f"max_iter={args.max_iter}; converged {nconv}/{len(df)} "
                 "(unconverged rows carry NaN and status != converged)\n")
        fh.write(f"- wall time: {wall:.1f} s\n")
        fh.write(f"- parameters: m={args.m}, beta={args.beta}, tau={args.tau}, "
                 f"alpha={args.alpha_list}, lam={args.lam_list}, dF={args.dF_list}, "
                 f"delta={args.delta_list}\n")
        if args.group == "tau_beta_grid":
            fh.write(f"- beta grid: {args.beta_list}\n")
        fh.write(f"- quadrature accuracy: ~1e-3 relative on K_AT at n_v=10, ~1e-4 at "
                 "n_v>=16 (see logs/quadrature_convergence.md)\n")
        fh.write(f"- tag: {args.tag}\n")
    with open(os.path.join(LOGS, "scan_log.md"), "a") as fh:
        fh.write(f"| {datetime.now().isoformat(timespec='seconds')} | {args.group} | "
                 f"{os.path.basename(out_path)} | {len(df)} | {nconv} | {wall:.0f}s | "
                 f"n_v={args.n_v} n_u={args.n_u} | {' '.join(sys.argv[1:])} |\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
