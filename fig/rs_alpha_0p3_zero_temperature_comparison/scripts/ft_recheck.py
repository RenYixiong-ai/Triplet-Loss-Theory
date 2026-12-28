"""ft_recheck.py -- independent re-check of the finite-temperature beta=20 reference.

The neighbouring task's production data (../rs_alpha_0p3/data/rs_alpha_0p3_scan_final.csv)
was generated with the Laplace-matched Gauss-Hermite solver at (n_v, n_u) = (10, 5).
This script REPLAYS that solver from a verbatim local copy (scripts/ft_core.py,
identical sha256 to ../rs_alpha_0p3/scripts/rs_core.py) from INDEPENDENT initial
states and at several quadrature orders, and reports

  * the agreement with the stored reference row (nothing is overwritten),
  * the quadrature-order sensitivity of the finite-T side, which is the finite-T
    half of the PLAN Sec. 5.3 integration-precision gate,
  * the AT replicon eigenvalue lambda_AT at the replayed state.

Stages
------
  trial : the 6 trial points at quadrature orders (10,5) (12,6) (14,7)
  beta  : beta-linkage diagnostic at beta = 20, 40, 80 for given points
  point : one point, all orders

All outputs stay inside this task directory.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common                                                     # noqa: E402
import numpy as np                                                # noqa: E402
from ft_core import Params, RSCore                                # noqa: E402

BETA = 20.0
ORDERS = [(10, 5), (12, 6), (14, 7)]
X0S = [(0.5, 1.2, 0.2), (0.3, 0.8, 0.10), (1.0, 1.5, 0.30), (0.05, 0.0625, 1e-8)]

FIELDS = ["stage", "Delta", "dF", "beta", "n_v", "n_u", "init_id",
          "M", "Q", "q", "A", "Acc", "Dm2", "Dp2", "kappa",
          "residual", "status", "branch", "n_iter",
          "lamAT", "KAT", "ref_M", "ref_Q", "ref_q", "ref_Acc", "ref_Dm2",
          "ref_Dp2", "dAcc_vs_ref", "wall_s"]


def solve_ft(delta, dF, beta, nv, nu, x0):
    p = Params(m=1.0, beta=beta, lam=0.8, tau=0.25, alpha=0.3, dF=dF,
               delta=delta, n_v=nv, n_u=nu)
    core = RSCore(p)
    out = core.solve(x0=x0, tol=1e-11, max_iter=600, damping=0.5, anderson=5,
                     multistart=False)
    return out


def load_zerot(tag):
    """Best certified zero-T row per (Delta, dF) from a zero-T result file."""
    import glob as _glob
    files = sorted(_glob.glob(common.P("data", tag + "_shard*of*.csv")))
    if not files:
        files = [common.P("data", tag + ".csv")]
    best = {}
    for fp in files:
        if not os.path.isfile(fp):
            continue
        _, hdr, rows = common.read_csv(fp)
        i = {k: n for n, k in enumerate(hdr)}
        for r in rows:
            if r[i["converged"]] != "1" or r[i["status"]] != "ok":
                continue
            key = (round(float(r[i["Delta"]]), 6), round(float(r[i["dF"]]), 6))
            res = float(r[i["residual"]])
            if key not in best or res < best[key]["residual"]:
                best[key] = dict(M=float(r[i["M"]]), q=float(r[i["q"]]),
                                 chi=float(r[i["chi"]]), residual=res,
                                 Acc=float(r[i["Acc"]]))
    return best


def zt_to_ft_start(z, beta):
    """Map a zero-T state (M, q_self, chi) to the finite-T state (M, q_self, q_inter).

    chi = beta (Q_self - q_inter)  =>  q_inter = Q_self - chi/beta.
    rs_core.solve takes x = (M, q_self, q_inter).
    """
    return (z["M"], z["q"], z["q"] - z["chi"] / beta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["trial", "beta", "point", "grid"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--points", nargs="*", default=None)
    ap.add_argument("--betas", nargs="*", type=float, default=[20.0, 40.0, 80.0])
    ap.add_argument("--zt-tag", default="zeroT_trial",
                    help="zero-T result tag used to build branch-linkage starts")
    ap.add_argument("--shard", nargs=2, type=int, default=None, metavar=("K", "N"))
    args = ap.parse_args()

    with open(common.within_root(common.P("config", "config.json")), "r",
              encoding="utf-8") as fh:
        import json
        cfg = json.load(fh)
    meta_ref, hdr, rows = common.read_csv(common.P("data", "reference_index.csv"))
    idx = {k: i for i, k in enumerate(hdr)}
    ref = {}
    for r in rows:
        ref[(round(float(r[idx["Delta"]]), 6), round(float(r[idx["dF"]]), 6))] = r

    if args.stage == "trial":
        pts = [tuple(p) for p in cfg["trial_points"]]
    elif args.stage == "grid":
        pts = [(d, f) for d in cfg["grid"]["Delta"] for f in cfg["grid"]["dF"]]
    elif args.stage == "point":
        pts = [(float(a), float(b)) for a, b in (args.points or [])]
    else:
        pts = [(float(a), float(b)) for a, b in (args.points or [])]

    if args.shard:
        k, nsh = args.shard
        pts = [p for i, p in enumerate(pts) if i % nsh == k]
        print("[ft_recheck] shard %d/%d -> %d points" % (k, nsh, len(pts)), flush=True)
    zt = load_zerot(args.zt_tag) if args.stage == "beta" else {}
    out_rows = []
    t0 = time.time()
    for (delta, dF) in pts:
        r = ref.get((round(delta, 6), round(dF, 6)))
        orders = ORDERS if args.stage in ("trial", "point") else [(10, 5)]
        betas = args.betas if args.stage == "beta" else [BETA]
        for beta in betas:
            for (nv, nu) in orders:
                inits = list(enumerate(X0S))
                z = zt.get((round(delta, 6), round(dF, 6)))
                if args.stage == "beta":
                    if r is not None:
                        inits.append((90, (float(r[idx["M"]]), float(r[idx["Q"]]),
                                           float(r[idx["q"]]))))
                    if z is not None:
                        inits.append((91, zt_to_ft_start(z, beta)))
                if args.stage == "grid":
                    inits = inits[:3]
                for i, x0 in inits:
                    t1 = time.time()
                    o = solve_ft(delta, dF, beta, nv, nu, x0)
                    row = dict(stage=args.stage, Delta=delta, dF=dF, beta=beta,
                               n_v=nv, n_u=nu, init_id=i,
                               M=o.get("M", np.nan), Q=o.get("q", np.nan),
                               q=o.get("Q", np.nan), A=o.get("A", np.nan),
                               Acc=o.get("accuracy", np.nan),
                               Dm2=o.get("Dminus2", np.nan),
                               Dp2=o.get("Dplus2", np.nan),
                               kappa=o.get("kappa", np.nan),
                               residual=o.get("residual", np.nan),
                               status=o.get("status", "failed"),
                               branch=o.get("branch", "undetermined"),
                               n_iter=o.get("iterations", 0),
                               lamAT=o.get("lamAT", np.nan),
                               KAT=o.get("KAT", np.nan),
                               ref_M=float(r[idx["M"]]) if r else np.nan,
                               ref_Q=float(r[idx["Q"]]) if r else np.nan,
                               ref_q=float(r[idx["q"]]) if r else np.nan,
                               ref_Acc=float(r[idx["Acc"]]) if r else np.nan,
                               ref_Dm2=float(r[idx["Dm2"]]) if r else np.nan,
                               ref_Dp2=float(r[idx["Dp2"]]) if r else np.nan,
                               dAcc_vs_ref=(o.get("accuracy", np.nan) -
                                            float(r[idx["Acc"]])) if r else np.nan,
                               wall_s=time.time() - t1)
                    out_rows.append(row)
                    print("[ft_recheck] Delta=%.2f dF=%.1f beta=%g nv=%d nu=%d init=%d "
                          "-> %s res=%.2e M=%.6f Acc=%.6f (ref %.6f)"
                          % (delta, dF, beta, nv, nu, i, row["status"],
                             row["residual"], row["M"], row["Acc"], row["ref_Acc"]),
                          flush=True)

    meta = dict(script="scripts/ft_recheck.py", created=common.now_iso(),
                command=common.command_line(), stage=args.stage,
                beta=args.betas if args.stage == "beta" else BETA,
                orders=ORDERS, init_states=[list(x) for x in X0S],
                solver="verbatim local copy of ../rs_alpha_0p3/scripts/rs_core.py "
                       "(scripts/ft_core.py, identical sha256)",
                source_sha256=common.read_json(common.P("data", "source_hashes.json"))["data"]
                ["reference_csv"]["sha256"] if os.path.isfile(common.P("data", "source_hashes.json")) else None,
                wall_s=time.time() - t0)
    tag_out = args.tag
    if args.shard:
        tag_out = "%s_shard%dof%d" % (args.tag, args.shard[0], args.shard[1])
        meta["shard"] = list(args.shard)
    common.write_csv(common.P("data", tag_out + ".csv"), FIELDS,
                     [[r.get(f, "") for f in FIELDS] for r in out_rows], meta)
    common.write_meta_md(common.P("data", tag_out + ".csv.meta.md"), meta)
    print("[ft_recheck] wrote data/%s.csv rows=%d wall=%.1fs"
          % (tag_out, len(out_rows), meta["wall_s"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
