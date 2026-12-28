"""e2_finite_beta.py -- small-d_F finite-beta ladder for E2 (R1-M1 b).

Reproduces the documented protocol of fig/rs_zero_temperature_beta_convergence:

  * Laplace-matched Gauss-Hermite production quadrature (n_v, n_u) = (10, 8);
  * 20 INDEPENDENT cold starts per (point, beta), from one fixed seed, with the
    same base triples across beta: q_self0 = q_inter0 + chi0/beta_ref, beta_ref=5;
  * one restart = one start; solver protocol anderson -> picard -> picard_small;
  * acceptance: converged AND residual recomputed at the final state <= 1e-10
    AND physically admissible (q_self > q_inter >= M^2, chi > 0).

Record convention (paper / main.tex): Q = self-overlap, q = inter-replica
overlap, chi = beta (Q - q).  The vendored solver ft_core uses the OPPOSITE
letters internally (its q = self, its Q = inter); the mapping is applied here
in exactly one place (`_record`).

Also runs the BRIDGE point (Delta=0.5, dF=2, beta=20): it must reproduce the
original Fig. 5 numbers (paper Q = 0.942725 -> acc correction -0.757 pp,
Q 9.21 % above q_inf) as a pipeline-consistency check.

Usage
-----
  python scripts/e2_finite_beta.py --tag 2026-11-18_ladder --shard 0 12
  python scripts/e2_finite_beta.py --mode merge --tag 2026-11-18_ladder
  python scripts/e2_finite_beta.py --points "0.5 2.0 0.3" --betas 20 --tag bridge
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time

import numpy as np

import e2_io as IO

sys.path.insert(0, IO.COMMON)
import ft_core                                        # noqa: E402

BETA_REF_RESTART = 5.0

FIELDS = [
    "point_id", "alpha", "Delta", "dF", "beta", "n_v", "n_u",
    "restart_id", "M0", "qself0", "qinter0", "chi0",
    "status", "solver_mode", "n_attempts", "iterations",
    "M", "Q", "q", "chi", "kappa", "Acc", "Dm2", "Dp2",
    "residual_solver", "residual_final", "accepted", "branch", "wall_s",
]


def make_restarts(n, seed):
    """Same deterministic independent restart set as the beta-convergence task."""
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


def solve_restart(alpha, delta, dF, beta, base, cfg):
    fb = cfg["finite_beta"]
    p = ft_core.Params(m=float(cfg["fixed"]["m"]), beta=beta,
                       lam=float(cfg["fixed"]["lambda"]),
                       tau=float(cfg["fixed"]["tau"]), alpha=alpha, dF=dF,
                       delta=delta, n_v=int(fb["n_v"]), n_u=int(fb["n_u"]))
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
    # residual recomputed at the final state (fresh map call)
    x = np.array([out.get("M", np.nan), out.get("q", np.nan), out.get("Q", np.nan)])
    res_final = math.inf
    try:
        F, _ = core.rs_map(x)
        if F is not None and np.all(np.isfinite(F)):
            res_final = float(np.linalg.norm(F - x) / (1.0 + np.linalg.norm(x)))
    except Exception:
        pass
    # paper convention: Q = self (= solver q), q = inter (= solver Q)
    Q_paper, q_paper = out.get("q", np.nan), out.get("Q", np.nan)
    chi = beta * (Q_paper - q_paper) if np.isfinite(Q_paper) else np.nan
    physical = bool(np.isfinite(Q_paper) and Q_paper > q_paper >= out.get("M", np.nan) ** 2
                    and chi > 0)
    accepted = bool(out.get("status") == "converged" and res_final <= 1e-10 and physical)
    obs = out if "accuracy" in out else {}
    return dict(
        status=out.get("status", "failed"), solver_mode=mode, n_attempts=n_att,
        iterations=int(out.get("iterations", -1)),
        M=out.get("M", np.nan), Q=Q_paper, q=q_paper, chi=chi,
        kappa=obs.get("kappa", np.nan), Acc=obs.get("accuracy", np.nan),
        Dm2=obs.get("Dminus2", np.nan), Dp2=obs.get("Dplus2", np.nan),
        residual_solver=float(out.get("residual", np.nan)),
        residual_final=res_final, accepted=int(accepted),
        branch="nontrivial" if abs(out.get("M", 0.0)) > 1e-6 else "trivial")


def parse_points(spec):
    out = []
    for chunk in spec.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        v = [float(t) for t in chunk.replace(",", " ").split()]
        out.append((v[2], v[0], v[1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="scan", choices=["scan", "merge"])
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--points", default=None,
                    help="';'-separated triples 'Delta dF alpha' (default: config)")
    ap.add_argument("--betas", default=None, help="comma-separated beta override")
    ap.add_argument("--n-restarts", type=int, default=None,
                    help="override the restart count (default from config)")
    ap.add_argument("--shard", nargs=2, type=int, default=None, metavar=("K", "N"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = IO.load_config(args.config)
    if args.mode == "merge":
        return merge(args.tag)

    fb = cfg["finite_beta"]
    if args.points:
        pts = parse_points(args.points)
    else:
        pts = [(float(p["alpha"]), float(p["Delta"]), float(p["dF"]))
               for p in fb["points"]]
    betas = ([float(b) for b in args.betas.split(",")] if args.betas
             else [float(b) for b in fb["betas"]])
    n_restarts = int(args.n_restarts or fb["n_restarts"])
    restarts = make_restarts(n_restarts, int(fb["restart_seed"]))

    jobs = []
    for i, (a, d, f) in enumerate(pts):
        for beta in betas:
            for base in restarts:
                jobs.append((i, a, d, f, beta, base))
    if args.shard:
        k, n = args.shard
        jobs = [j for i, j in enumerate(jobs) if i % n == k]
        print("[e2-fb] shard %d/%d -> %d jobs" % (k, n, len(jobs)), flush=True)
    print("[e2-fb] points=%d betas=%s restarts=%d jobs=%d"
          % (len(pts), betas, len(restarts), len(jobs)), flush=True)

    tag_out = args.tag
    if args.shard:
        tag_out = "%s_shard%dof%d" % (args.tag, args.shard[0], args.shard[1])
    out_csv = IO.data_path(tag_out + ".csv")
    if os.path.exists(out_csv) and not args.force:
        raise SystemExit("refusing to overwrite %s" % out_csv)

    rows, t0 = [], time.time()
    for n_i, (i, a, d, f, beta, base) in enumerate(jobs):
        t1 = time.time()
        try:
            r = solve_restart(a, d, f, beta, base, cfg)
        except Exception as exc:
            r = dict(status="EXC:%s" % str(exc)[:80], solver_mode="", n_attempts=0,
                     iterations=-1, M=np.nan, Q=np.nan, q=np.nan, chi=np.nan,
                     kappa=np.nan, Acc=np.nan, Dm2=np.nan, Dp2=np.nan,
                     residual_solver=np.nan, residual_final=np.nan, accepted=0,
                     branch="undetermined")
        r.update(dict(
            point_id="P%d_D%.3f_dF%.2f_a%.2f" % (i, d, f, a),
            alpha=a, Delta=d, dF=f, beta=beta, n_v=cfg["finite_beta"]["n_v"],
            n_u=cfg["finite_beta"]["n_u"], restart_id=base["restart_id"],
            M0=base["M0"], qself0=base["qself0"], qinter0=base["qint0"],
            chi0=base["chi0"], wall_s=time.time() - t1))
        rows.append(r)
        if (n_i + 1) % 20 == 0:
            print("[e2-fb] %d/%d" % (n_i + 1, len(jobs)), flush=True)

    meta = dict(task="E2_zero_temperature",
                script="code/E2_zero_temperature/scripts/e2_finite_beta.py",
                created=IO.now_iso(), tag=tag_out, command=" ".join(sys.argv),
                shard=args.shard, points=[[a, d, f] for a, d, f in pts],
                betas=betas, n_restarts=int(fb["n_restarts"]),
                restart_seed=int(fb["restart_seed"]),
                quadrature=dict(n_v=fb["n_v"], n_u=fb["n_u"],
                                kind="gauss-hermite (Laplace matched)"),
                acceptance=dict(residual_final_max=1e-10),
                environment=IO.env_info(), git_commit=IO.git_commit(),
                n_rows=len(rows), n_accepted=int(sum(r["accepted"] for r in rows)),
                wall_s=time.time() - t0)
    IO.write_csv(out_csv, FIELDS, rows, meta)
    IO.write_json(os.path.join(IO.run_dir(args.tag), tag_out + ".meta.json"), meta)
    print("[e2-fb] wrote %s rows=%d accepted=%d wall=%.1fs"
          % (IO.rel(out_csv), len(rows), meta["n_accepted"], meta["wall_s"]),
          flush=True)
    return 0


def merge(tag):
    files = sorted(glob.glob(IO.data_path(tag + "_shard*of*.csv")))
    if not files:
        raise SystemExit("no shard files for " + tag)
    hdr, rows, metas = None, [], []
    for f in files:
        m, rr = IO.read_csv(f)
        metas.append(m)
        if hdr is None and rr:
            hdr = list(rr[0].keys())
        rows.extend(rr)
    out = IO.data_path(tag + ".csv")
    meta = dict(task="E2_zero_temperature", script="e2_finite_beta.py --mode merge",
                created=IO.now_iso(), tag=tag,
                merged_from=[IO.rel(f) for f in files], shard_metas=metas,
                n_rows=len(rows))
    IO.write_csv(out, hdr, rows, meta)
    print("[e2-fb] merged -> %s rows=%d" % (IO.rel(out), len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
