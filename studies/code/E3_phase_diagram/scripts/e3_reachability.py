"""e3_reachability.py -- W3: initialisation reachability of the aligned branch.

Reuses the EXACT training protocol of the validated Fig. 7 experiment
(fig/gaussian_theory_experiment_comparison/scripts/experiment.py) read-only, and
adds the initialisation dimension requested by R1-M2(c): random weights vs a weak
vs a strong start along the class-mean (all-ones) direction.

Model / loss / data / optimiser / orientation / evaluation are the SAME as the
Fig. 7 experiment (bias-free N->1 map, scalar tanh, smoothed triplet loss at
tau=0.25, Adam + L-BFGS-B, training-label orientation, M_emp = w.mean(),
Q_emp = w @ w / N).  The class-mean direction is the all-ones vector 1 (the
signal direction); "strong" = 1 * ones (norm sqrt(N), matching the random init's
expected norm), "weak" = 0.1 * ones.  The class-mean start is a REACHABILITY
diagnostic only and uses the generative-model direction, so it is not a fair
baseline for a generic training algorithm.

Usage:
  python scripts/e3_reachability.py --tag 2026-12-02_reach --shard 0 6
  python scripts/e3_reachability.py --merge --tag 2026-12-02_reach
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time

import numpy as np

import e3_io as IO

# read-only reuse of the Fig. 7 experiment module (no bytecode written into it)
sys.dont_write_bytecode = True
_cand = [
    os.path.join(IO.REPO_ROOT, "fig", "gaussian_theory_experiment_comparison", "scripts"),
    IO.data_path("reference"),
]
_GAUSS = next((c for c in _cand if os.path.exists(os.path.join(c, "experiment.py"))), _cand[0])
if _GAUSS not in sys.path:
    sys.path.insert(0, _GAUSS)
import experiment as G  # noqa: E402

FIELDS = ["alpha", "Delta", "dF", "N", "repeat", "init",
          "M_emp", "Q_emp", "rho", "Acc", "Dm2", "Dp2",
          "loss_final", "grad_norm_Lsum_rel", "converged",
          "flipped", "branch", "wall_s"]

ALIGNED_M_TOL = 0.05


def init_w(init, N, alpha, Delta, repeat, cfg):
    if init == "random":
        return G.make_init(N, alpha, Delta, repeat)
    ones = np.ones(N, dtype=np.float64)
    if init == "strong":
        return (cfg.init_scale * ones).astype(np.float64)
    if init == "weak":
        return (0.1 * cfg.init_scale * ones).astype(np.float64)
    raise ValueError("unknown init " + init)


def run_one(alpha, Delta, dF, N, repeat, init, cfg):
    t0 = time.time()
    xa, xp, xn, ya, P = G.make_triplets(alpha, Delta, N, repeat)
    x_test, y_test = G.make_test(Delta, N, repeat, cfg.test_per_class)
    w0 = init_w(init, N, alpha, Delta, repeat, cfg)
    w, info = G.train_one(w0, xa, xp, xn, dF, cfg)
    w_or, winfo = G.orient(w, xa, xp, xn, ya)
    ev = G.evaluate(w_or, x_test, y_test)
    M = float(w_or.mean())
    Q = float(w_or @ w_or / N)
    rho = M / math.sqrt(Q) if Q > 0 else np.nan
    branch = "aligned" if abs(M) >= ALIGNED_M_TOL else "trivial"
    return dict(alpha=alpha, Delta=Delta, dF=dF, N=N, repeat=repeat, init=init,
                M_emp=M, Q_emp=Q, rho=rho, Acc=ev["Acc"],
                Dm2=ev["Dminus2"], Dp2=ev["Dplus2"],
                loss_final=info.get("loss_final"), converged=int(bool(info.get("converged"))),
                grad_norm_Lsum_rel=info.get("grad_norm_Lsum_rel"),
                flipped=int(bool(winfo["flipped"])), branch=branch,
                wall_s=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", default="phase_diagram_v1.json")
    ap.add_argument("--shard", nargs=2, type=int, default=None, metavar=("K", "N"))
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = IO.load_config(args.config)
    if args.merge:
        files = sorted(glob.glob(IO.data_path(args.tag + "_shard*of*.csv")))
        if not files:
            raise SystemExit("no shard files for " + args.tag)
        hdr, rows = None, []
        for f in files:
            _, rr = IO.read_csv(f)
            if hdr is None and rr:
                hdr = list(rr[0].keys())
            rows.extend(rr)
        IO.write_csv(IO.data_path(args.tag + ".csv"), hdr, rows,
                     dict(task="E3_phase_diagram", script="e3_reachability.py --merge",
                          created=IO.now_iso(), tag=args.tag, n_rows=len(rows),
                          merged_from=[IO.rel(f) for f in files]))
        print("[e3-reach] merged %d -> %s rows=%d" % (len(files), IO.rel(IO.data_path(args.tag + ".csv")), len(rows)))
        return 0

    rc = cfg["reachability"]
    N = int(rc["N"])
    n_data = int(rc["n_data"])
    inits = list(rc["init"])
    jobs = [(p["alpha"], p["Delta"], p["dF"], r, it)
            for p in rc["points"] for r in range(n_data) for it in inits]
    if args.shard:
        k, n = args.shard
        jobs = [j for i, j in enumerate(jobs) if i % n == k]
        print("[e3-reach] shard %d/%d -> %d jobs" % (k, n, len(jobs)), flush=True)

    tag_out = args.tag
    if args.shard:
        tag_out = "%s_shard%dof%d" % (args.tag, args.shard[0], args.shard[1])
    out_csv = IO.data_path(tag_out + ".csv")
    if not args.force and os.path.exists(out_csv):
        raise SystemExit("refusing to overwrite " + out_csv)

    rows = []
    for i, (a, d, f, r, it) in enumerate(jobs):
        rr = run_one(a, d, f, N, r, it, G.CFG)
        rows.append(rr)
        print("[e3-reach] %d/%d a=%.2f D=%.3f dF=%.2f rep=%d init=%s -> M=%.4f Acc=%.4f branch=%s (%.0fs)"
              % (i + 1, len(jobs), a, d, f, r, it, rr["M_emp"], rr["Acc"], rr["branch"], rr["wall_s"]), flush=True)

    meta = dict(task="E3_phase_diagram", script="e3_reachability.py",
                created=IO.now_iso(), tag=tag_out, command=" ".join(sys.argv),
                shard=args.shard, reachability=rc, fixed=cfg["fixed"],
                source_protocol="fig/gaussian_theory_experiment_comparison/scripts/experiment.py (read-only reuse)",
                n_jobs=len(jobs), n_rows=len(rows),
                environment=IO.env_info(), git_commit=IO.git_commit())
    IO.write_csv(out_csv, FIELDS, rows, meta)
    IO.write_json(IO.data_path(tag_out + ".meta.json"), meta)
    print("[e3-reach] wrote %s rows=%d" % (IO.rel(out_csv), len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
