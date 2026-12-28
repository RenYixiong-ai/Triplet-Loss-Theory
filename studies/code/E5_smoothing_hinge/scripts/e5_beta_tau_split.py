"""e5_beta_tau_split.py -- E5 (R2-Q8-c) finite-beta vs zero-T at small tau.

Separates the thermal correction (beta) from the loss smoothing (tau) at small
margin: for the config points (Delta,dF,tau) the finite-beta RS saddle at
beta=20 is solved with the Laplace-matched Gauss-Hermite protocol of E2
((n_v,n_u)=(10,8), 20 independent cold restarts, anderson -> picard ->
picard_small, final residual <= 1e-10 and physical).  The tau=0.25 rows are
NOT recomputed here: they are taken from E2's ladder_summary_2026-11-18.csv
(per the plan).

Usage
-----
  python scripts/e5_beta_tau_split.py --tag 2026-11-19_btsplit --shard 0 6
  python scripts/e5_beta_tau_split.py --mode merge --tag 2026-11-19_btsplit
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time

import numpy as np

import e5_io as IO

sys.path.insert(0, IO.COMMON)
import ft_core                                        # noqa: E402

BETA_REF_RESTART = 5.0

FIELDS = [
    "point_id", "alpha", "Delta", "dF", "tau", "beta", "n_v", "n_u",
    "restart_id", "M0", "qself0", "qinter0", "chi0",
    "status", "solver_mode", "n_attempts", "iterations",
    "M", "Q", "q", "chi", "kappa", "Acc", "Dm2", "Dp2",
    "residual_solver", "residual_final", "accepted", "branch", "wall_s",
]


def make_restarts(n, seed):
    """Same deterministic independent restart set as E2's finite-beta task."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        if k < 4:
            M0 = float(rng.uniform(0.005, 0.05))
        elif k < 6:
            M0 = float(rng.uniform(0.90, 1.20))
        else:
            M0 = float(rng.uniform(0.05, 0.90))
        qint0 = float(rng.uniform(M0 * M0 + 0.02, 1.6))
        chi0 = float(rng.uniform(0.15, 2.5))
        qself0 = qint0 + chi0 / BETA_REF_RESTART
        out.append(dict(restart_id=k, M0=M0, qint0=qint0, chi0=chi0, qself0=qself0))
    return out


def solve_restart(alpha, delta, dF, tau, beta, base, cfg):
    t0 = time.time()
    p = ft_core.Params(m=float(cfg["fixed"]["m"]), beta=beta,
                       lam=float(cfg["fixed"]["lambda"]), tau=tau, alpha=alpha,
                       dF=dF, delta=delta, n_v=10, n_u=8)
    core = ft_core.RSCore(p)
    x0 = np.array([base["M0"], base["qself0"],
                   base["qself0"] - base["chi0"] / beta], dtype=float)
    tol = 1e-11
    max_iter = 800
    protocol = [("anderson", 0.5, 5, max_iter),
                ("picard", 0.5, 0, max_iter),
                ("picard_small", 0.25, 0, 2 * max_iter)]
    out, mode, n_att = None, "", 0
    for mode_i, damp, and_, mit in protocol:
        n_att += 1
        out = core._solve_once(x0=x0, tol=tol, max_iter=mit, damping=damp,
                               anderson=and_)
        mode = mode_i
        if out.get("status") == "converged":
            break
    x = np.array([out.get("M", np.nan), out.get("q", np.nan), out.get("Q", np.nan)])
    res_final = math.inf
    try:
        F, _ = core.rs_map(x)
        if F is not None and np.all(np.isfinite(F)):
            res_final = float(np.linalg.norm(F - x) / (1.0 + np.linalg.norm(x)))
    except Exception:
        pass
    # paper convention: Q = self overlap (solver q), q = inter overlap (solver Q)
    Q_paper, q_paper = out.get("q", np.nan), out.get("Q", np.nan)
    chi = beta * (Q_paper - q_paper) if np.isfinite(Q_paper) else np.nan
    physical = bool(np.isfinite(Q_paper) and Q_paper > q_paper >= out.get("M", np.nan) ** 2
                    and chi > 0)
    accepted = bool(out.get("status") == "converged" and res_final <= 1e-10 and physical)
    obs = out if "accuracy" in out else {}
    return dict(
        alpha=alpha, Delta=delta, dF=dF, tau=tau, beta=beta, n_v=10, n_u=8,
        restart_id=base["restart_id"], M0=base["M0"], qself0=base["qself0"],
        qinter0=base["qint0"], chi0=base["chi0"],
        status=out.get("status", "failed"), solver_mode=mode, n_attempts=n_att,
        iterations=int(out.get("iterations", -1)),
        M=out.get("M", np.nan), Q=Q_paper, q=q_paper, chi=chi,
        kappa=obs.get("kappa", np.nan), Acc=obs.get("accuracy", np.nan),
        Dm2=obs.get("Dminus2", np.nan), Dp2=obs.get("Dplus2", np.nan),
        residual_solver=float(out.get("residual", np.nan)),
        residual_final=res_final, accepted=int(accepted),
        branch="nontrivial" if abs(out.get("M", 0.0)) > 1e-6 else "trivial",
        wall_s=time.time() - t0)


def jobs_from_config(cfg):
    g = cfg["grids"]["beta_tau_split"]
    alpha = float(cfg["fixed"]["alpha"])
    out = []
    for p in g["points"]:
        for tau in p["taus"]:
            out.append((alpha, float(p["Delta"]), float(p["dF"]), float(tau)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="scan", choices=["scan", "merge"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", default="tau_scan_v1.json")
    ap.add_argument("--shard", nargs=2, type=int, default=None, metavar=("K", "N"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = IO.load_config(args.config)
    if args.mode == "merge":
        return merge(args.tag)

    g = cfg["grids"]["beta_tau_split"]
    betas = [float(b) for b in g["betas"]]
    n_restarts = int(g["n_restarts"])
    restarts = make_restarts(n_restarts, int(g["restart_seed"]))
    pts = jobs_from_config(cfg)

    jobs = []
    for i, (a, d, f, tau) in enumerate(pts):
        for beta in betas:
            for base in restarts:
                jobs.append((i, a, d, f, tau, beta, base))
    if args.shard:
        k, n = args.shard
        jobs = [j for i, j in enumerate(jobs) if i % n == k]
        print("[e5-fb] shard %d/%d -> %d jobs" % (k, n, len(jobs)), flush=True)
    print("[e5-fb] points=%d betas=%s restarts=%d jobs=%d"
          % (len(pts), betas, n_restarts, len(jobs)), flush=True)

    tag_out = args.tag
    if args.shard:
        tag_out = "%s_shard%dof%d" % (args.tag, args.shard[0], args.shard[1])
    out_csv = IO.data_path(tag_out + ".csv")
    if os.path.exists(out_csv) and not args.force:
        raise SystemExit("refusing to overwrite existing %s (use --force)" % out_csv)

    rows, t0 = [], time.time()
    for i, a, d, f, tau, beta, base in jobs:
        row = solve_restart(a, d, f, tau, beta, base, cfg)
        row["point_id"] = i
        rows.append(row)
        print("[e5-fb] %d/%d Delta=%.2f dF=%.2f tau=%.3f beta=%g r%d -> %s acc=%d res=%.2e (%.0fs)"
              % (len(rows), len(jobs), d, f, tau, beta, base["restart_id"],
                 row["status"], row["accepted"], row["residual_final"],
                 row["wall_s"]), flush=True)

    meta = dict(
        task="E5_smoothing_hinge",
        script="code/E5_smoothing_hinge/scripts/e5_beta_tau_split.py",
        created=IO.now_iso(), tag=tag_out, command=" ".join(sys.argv),
        shard=args.shard, fixed=cfg["fixed"], betas=betas,
        n_restarts=n_restarts, restart_seed=g["restart_seed"],
        points=[list(p) for p in pts],
        tau025_note="tau=0.25 rows reused from E2 ladder_summary_2026-11-18.csv (not recomputed)",
        environment=IO.env_info(), git_commit=IO.git_commit(),
        n_rows=len(rows), n_accepted=int(sum(int(r["accepted"]) for r in rows)),
        wall_s=time.time() - t0,
    )
    IO.write_csv(out_csv, FIELDS, rows, meta)
    IO.write_json(os.path.join(IO.run_dir(args.tag), tag_out + ".meta.json"), meta)
    print("[e5-fb] wrote %s rows=%d accepted=%d wall=%.1fs"
          % (IO.rel(out_csv), len(rows), meta["n_accepted"], meta["wall_s"]), flush=True)
    return 0


def merge(tag):
    files = sorted(glob.glob(IO.data_path(tag + "_shard*of*.csv")))
    if not files:
        raise SystemExit("no shard files for tag " + tag)
    hdr, rows, metas = None, [], []
    for f in files:
        m, rr = IO.read_csv(f)
        metas.append(m)
        if hdr is None:
            hdr = list(rr[0].keys()) if rr else None
        rows.extend(rr)
    out = IO.data_path(tag + ".csv")
    meta = dict(task="E5_smoothing_hinge", script="e5_beta_tau_split.py --mode merge",
                created=IO.now_iso(), tag=tag, merged_from=[IO.rel(f) for f in files],
                shard_metas=metas, n_rows=len(rows),
                n_accepted=int(sum(int(float(r["accepted"])) for r in rows)))
    IO.write_csv(out, hdr, rows, meta)
    print("[e5-fb] merged %d files -> %s rows=%d" % (len(files), IO.rel(out), len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
