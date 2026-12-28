"""e2_zeroT_chain.py -- d_F-continuation zero-T solves (rescue / acceleration).

Solves one Delta at a time along d_F (ascending or descending), seeding each point
from the PREVIOUS converged solution (M, q, chi) plus the mapped beta=20 start.
This is the numerically robust way through regions where the mapped beta=20 start
does not converge in one go (the plain grid scan then saturates the iteration cap).

Writes the same columns as e2_zeroT_scan.py.

Usage
  # rescue Delta=0.4 at the two d_F values that failed in the grid scan
  python scripts/e2_zeroT_chain.py --alpha 0.3 --Delta 0.4 --dF 0.5 2.5 \
      --order ascending --tag 2026-11-18_chain_D0p4

  # whole section, ascending
  python scripts/e2_zeroT_chain.py --alpha 0.3 --Delta 0.7 --dF 0 0.5 1 1.5 ... \
      --order ascending --tag 2026-11-18_chain_D0p7
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

import e2_io as IO
import e2_zeroT_scan as Z

sys.path.insert(0, IO.COMMON)
from zt_core import ZeroTSolver, zeroT_observables    # noqa: E402
from zt_quad import make_nodes                        # noqa: E402


def solve(alpha, delta, dF, x0s, quad, cfg, max_iter_override=None):
    v, w = make_nodes(quad["kind"], int(quad["n"]), int(quad["seed"]))
    inner = cfg["solver"]["inner"]
    outer = cfg["solver"]["outer"] if "outer" in cfg["solver"] else cfg["solver"]
    solver = ZeroTSolver(m=float(cfg["fixed"]["m"]), delta=delta, alpha=alpha,
                         dF=dF, lam=float(cfg["fixed"]["lambda"]),
                         tau=float(cfg["fixed"]["tau"]), v=v, w=w,
                         env_impl="fast", env_seed=int(inner["env_seed"]),
                         env_kw=dict(n_random=int(inner["n_random"]),
                                     max_newton=int(inner["max_newton"]),
                                     res_tol=float(inner["res_tol"]),
                                     curv_tol=float(inner["curv_tol"])))
    rows = []
    for lbl, x0 in x0s:
        rec = solver.solve(x0=x0, tol=float(outer["tol"]),
                           max_iter=int(max_iter_override or outer["max_iter"]),
                           damping=float(outer["damping"]),
                           anderson=int(outer["anderson"]),
                           anderson_from=float(outer["anderson_from"]),
                           eta_floor=float(outer["eta_floor"]))
        M, q, chi = rec["x"]
        o = zeroT_observables(M, q, m=float(cfg["fixed"]["m"]), delta=delta)
        rows.append(dict(stage="chain", alpha=alpha, Delta=delta, dF=dF,
                         quad_kind=quad["kind"], quad_n=quad["n"],
                         quad_seed=quad["seed"], init_id=len(rows), init_label=lbl,
                         x0_M=x0[0], x0_q=x0[1], x0_chi=x0[2],
                         M=M, q=q, chi=chi, kappa=o["kappa"], Acc=o["Acc"],
                         mu=o["mu"], nu=o["nu"], Dm2=o["Dm2"], Dp2=o["Dp2"],
                         residual=rec["residual"], converged=int(rec["converged"]),
                         status=(rec.get("obs") or {}).get("status", "unknown"),
                         n_iter=rec.get("n_iter", np.nan), wall_s=np.nan,
                         branch=("trivial" if abs(M) < 1e-4 else "nontrivial")))
        if rec["converged"]:
            break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--Delta", type=float, required=True)
    ap.add_argument("--dF", nargs="+", type=float, required=True)
    ap.add_argument("--order", default="ascending", choices=["ascending", "descending"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-iter", type=int, default=None,
                    help="cap the fixed-point iterations per start (default from config)")
    ap.add_argument("--init-csv", default=None,
                    help="glob (relative to the data dir) of CSVs whose converged "
                         "solutions seed the nearest d_F, e.g. '2026-11-18*.csv'")
    ap.add_argument("--skip-anchors", action="store_true",
                    help="do not re-solve coordinates that already have an anchor")
    ap.add_argument("--flush-each", action="store_true",
                    help="rewrite the CSV after every converged point (crash-safe)")
    args = ap.parse_args()
    cfg = IO.load_config(args.config)
    Z._REF, _ = Z.load_reference(cfg)
    prod = dict(cfg["quadrature"]["production"])
    anchors = {}
    if args.init_csv:
        import glob as _glob
        for f in sorted(_glob.glob(IO.data_path(args.init_csv))):
            try:
                _, rr = IO.read_csv(f)
            except Exception:
                continue
            for r in rr:
                try:
                    if int(float(r["converged"])) != 1 or float(r["residual"]) > 1e-10:
                        continue
                    k = (round(float(r["alpha"]), 4), round(float(r["Delta"]), 4))
                    anchors.setdefault(k, []).append(
                        (float(r["dF"]), (float(r["M"]), float(r["q"]),
                                          float(r["chi"]))))
                except Exception:
                    continue
        for k in anchors:
            anchors[k].sort(key=lambda t: t[0])
    def nearest_anchor(alpha, delta, dF):
        lst = anchors.get((round(alpha, 4), round(delta, 4)))
        if not lst:
            return None
        best = min(lst, key=lambda t: abs(t[0] - dF))
        return ("anchor_dF%.2f" % best[0], best[1])
    dfs = sorted(args.dF, reverse=(args.order == "descending"))

    out_csv = IO.data_path(args.tag + ".csv")
    if os.path.exists(out_csv) and not args.force:
        raise SystemExit("refusing to overwrite " + out_csv)

    rows, prev, t0 = [], None, __import__("time").time()
    for f in dfs:
        x0s = []
        if prev is not None:
            x0s.append(("dF_continuation", prev))
        exact = anchors.get((round(args.alpha, 4), round(args.Delta, 4)))
        if args.skip_anchors and exact is not None:
            hit = [t for t in exact if abs(t[0] - f) < 1e-9]
            if hit:
                prev = hit[0][1]
                print("[chain] skip dF=%.2f (anchor)" % f, flush=True)
                continue
        anc = nearest_anchor(args.alpha, args.Delta, f)
        if anc is not None and (prev is None or abs(anc[1][0] - prev[0]) > 1e-9):
            x0s.append(anc)
        x0s.extend(Z.initial_states(args.alpha, args.Delta, f, Z._REF)[:1])
        seen, uniq = set(), []
        for lbl, x in x0s:
            k = tuple(round(float(t), 10) for t in x)
            if k in seen:
                continue
            seen.add(k)
            uniq.append((lbl, x))
        rr = solve(args.alpha, args.Delta, f, uniq, prod, cfg, args.max_iter)
        rows.extend(rr)
        if args.flush_each:
            IO.write_csv(out_csv, Z.FIELDS, rows,
                         dict(task="E2_zero_temperature (partial flush)",
                              script="e2_zeroT_chain.py", tag=args.tag,
                              created=IO.now_iso(), partial=True))
        ok = [r for r in rr if r["converged"]]
        prev = (ok[0]["M"], ok[0]["q"], ok[0]["chi"]) if ok else None
        print("[chain] Delta=%.2f dF=%.2f -> %s init=%s res=%.2e"
              % (args.Delta, f, rr[-1]["status"], rr[-1]["init_label"],
                 rr[-1]["residual"]), flush=True)

    meta = dict(task="E2_zero_temperature",
                script="code/E2_zero_temperature/scripts/e2_zeroT_chain.py",
                created=IO.now_iso(), tag=args.tag, command=" ".join(sys.argv),
                alpha=args.alpha, Delta=args.Delta, dF=dfs, order=args.order,
                quadrature=prod, solver=cfg["solver"], environment=IO.env_info(),
                n_rows=len(rows), wall_s=__import__("time").time() - t0)
    IO.write_csv(out_csv, Z.FIELDS, rows, meta)
    IO.write_json(os.path.join(IO.run_dir(args.tag), args.tag + ".meta.json"), meta)
    print("[chain] wrote %s rows=%d" % (IO.rel(out_csv), len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
