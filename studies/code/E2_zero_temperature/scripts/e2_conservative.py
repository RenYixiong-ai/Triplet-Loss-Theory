"""e2_conservative.py -- fixed-eta damped Picard + Newton for the hard zero-T points.

The standard sweep ramps the damping up to 1.0 (full Picard), which overshoots
into the chi-denominator singularity near the tracked-branch marginal line and
stalls.  A FIXED moderate damping (eta ~ 0.5, no Anderson) converges
monotonically from a good init.  This script: fixed-eta damped Picard -> Newton
polish, production Sobol 32768, acceptance = fresh-map residual <= 1e-10 and
physical.

Usage:
  python scripts/e2_conservative.py --tag 2026-11-18_conv_D0p6dF1p0 \
      --alpha 0.3 --Delta 0.6 --dF 1.0 --x0 0.374740836368 0.248832237885 0.990553228557 \
      --eta 0.5
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

import e2_io as IO

sys.path.insert(0, IO.COMMON)
from zt_core import ZeroTSolver, zeroT_observables   # noqa: E402
from zt_quad import make_nodes                         # noqa: E402

FIELDS = ["alpha", "Delta", "dF", "M", "q", "chi", "kappa", "Acc", "mu", "nu",
          "Dm2", "Dp2", "residual", "converged", "status", "solver_mode",
          "n_eval", "wall_s"]


def solve_fixed(alpha, delta, dF, x0, eta, cfg):
    t0 = time.time()
    v, w = make_nodes("sobol", 32768, 20260921)
    inner = cfg["solver"]["inner"]
    sv = ZeroTSolver(m=1.0, delta=delta, alpha=alpha, dF=dF, lam=0.8, tau=0.25,
                     v=v, w=w, env_impl="fast", env_seed=int(inner["env_seed"]),
                     env_kw=dict(n_random=int(inner["n_random"]),
                                 max_newton=int(inner["max_newton"]),
                                 res_tol=float(inner["res_tol"]),
                                 curv_tol=float(inner["curv_tol"])))
    x = np.array(x0, dtype=float)
    mode = "fixed-eta"
    # 1) fixed-eta damped Picard
    for it in range(300):
        F, d = sv.saddle_map(x)
        if not np.all(np.isfinite(F)):
            break
        r = F - x
        res = float(np.linalg.norm(r) / (1.0 + np.linalg.norm(x)))
        x = x + eta * r
        if x[2] <= 0 or x[1] <= x[0] ** 2 - 1e-12:
            break
        if res < 1e-10:
            break
    # 2) Newton polish on G(x) = F(x) - x
    for _ in range(12):
        F0, d = sv.saddle_map(x)
        if not np.all(np.isfinite(F0)):
            break
        G0 = F0 - x
        ng = float(np.linalg.norm(G0))
        if ng <= 1e-10 * (1.0 + np.linalg.norm(x)):
            break
        eps = 1e-6 * np.maximum(1.0, np.abs(x))
        J = np.zeros((3, 3)); ok = True
        for j in range(3):
            xj = x.copy(); xj[j] += eps[j]
            Fj, dj = sv.saddle_map(xj)
            if not np.all(np.isfinite(Fj)):
                ok = False; break
            J[:, j] = ((Fj - xj) - G0) / eps[j]
        if not ok:
            break
        try:
            dx = np.linalg.solve(J, -G0)
        except np.linalg.LinAlgError:
            break
        improved = False
        for step in (1.0, 0.5, 0.25):
            xc = x + step * dx
            Fc, dc = sv.saddle_map(xc)
            if (np.all(np.isfinite(Fc)) and xc[1] > xc[0] ** 2 - 1e-12
                    and xc[2] > 0 and np.linalg.norm(Fc - xc) < ng):
                x = xc; improved = True; break
        if not improved:
            break
        if np.linalg.norm(sv.saddle_map(x)[0] - x) / (1.0 + np.linalg.norm(x)) < 1e-10:
            break
    mode = "fixed-eta+newton"
    # acceptance: fresh map call
    F, d = sv.saddle_map(x)
    if not np.all(np.isfinite(F)):
        res = math.inf; status = d.get("status", "invalid")
    else:
        res = float(np.linalg.norm(F - x) / (1.0 + np.linalg.norm(x)))
        status = d.get("status", "ok")
    M, q, chi = (float(t) for t in x)
    physical = bool(np.isfinite(res) and chi > 0 and q >= M * M - 1e-10 and q > 0)
    ok = bool(np.isfinite(res) and res <= 1e-10 and physical and d.get("n_fail", 0) == 0)
    o = zeroT_observables(M, q, m=1.0, delta=delta)
    return dict(alpha=alpha, Delta=delta, dF=dF, M=M, q=q, chi=chi, kappa=o["kappa"],
                Acc=o["Acc"], mu=o["mu"], nu=o["nu"], Dm2=o["Dm2"], Dp2=o["Dp2"],
                residual=float(res), converged=int(ok), status=status,
                solver_mode=mode, n_eval=sv.n_eval, wall_s=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--Delta", type=float, required=True)
    ap.add_argument("--dF", type=float, required=True)
    ap.add_argument("--x0", nargs=3, type=float, required=True)
    ap.add_argument("--eta", type=float, default=0.5)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = IO.load_config(args.config)
    out_csv = IO.data_path(args.tag + ".csv")
    if os.path.exists(out_csv) and not args.force:
        raise SystemExit("refusing to overwrite " + out_csv)
    row = solve_fixed(args.alpha, args.Delta, args.dF, tuple(args.x0), args.eta, cfg)
    IO.write_csv(out_csv, FIELDS, [row],
                 dict(task="E2 conservative", script="e2_conservative.py",
                      created=IO.now_iso(), command=" ".join(sys.argv),
                      x0=list(args.x0), eta=args.eta, environment=IO.env_info()))
    print("[conv] D=%.2f dF=%.2f eta=%.2f -> %s res=%.3e mode=%s acc=%.5f n_eval=%d"
          % (args.Delta, args.dF, args.eta, row["status"], row["residual"],
             row["solver_mode"], row["Acc"], row["n_eval"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
