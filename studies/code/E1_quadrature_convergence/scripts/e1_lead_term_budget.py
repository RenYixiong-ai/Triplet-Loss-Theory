"""Lead-side independent check: term-wise cancellation budget for the AT sign.

lambda_AT = A^2 - alpha*Delta^4*K_AT.  Near the AT boundary the two terms nearly
cancel: |lambda| << A^2.  This script measures, from a matched-GH order ladder,
the relative error of each TERM (not of lambda), so we can say for each point how
much term accuracy would be needed to resolve the sign, and whether any tested
order achieves it.

Usage (on the GPU node):
  python -u scripts/e1_lead_term_budget.py \
      --tag 2026-11-19_lead_term_budget --workers 9
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3]
sys.path.insert(0, str(_HERE.parents[2] / "common"))
import ft_core                                          # noqa: E402

DATA_ROOT = ROOT / "data" / "processed" / "E1_quadrature_convergence"

# boundary-band points (from config/unstable_region_finiteT.json)
POINTS = [
    ("b01", 1.8, 2.5, 1.00, -0.352),
    ("b02", 0.6, 1.3, 1.15, 0.841),
    ("b03", 0.9, 3.9, 0.85, -1.622),
    ("b04", 1.5, 1.8, 0.85, -2.006),
    ("b05", 1.8, 3.2, 1.40, -2.171),
    ("b06", 1.5, 2.9, 1.05, 2.456),
    ("b10", 0.6, 0.0, 1.25, -5.373),
    ("b11", 0.9, 3.8, 0.85, 8.786),
    ("c01", 0.3, 2.0, 0.50, 352.3),
    ("c02", 0.3, 2.2, 1.50, 752.3),
]
ORDERS = [(9, 4), (12, 6), (12, 8), (16, 8)]


def solve_one(job):
    pid, alpha, dF, Delta, n_v, n_u, lam_ref, seed = job
    p = ft_core.Params(m=1.0, beta=20.0, lam=0.8, tau=0.25, alpha=alpha,
                       dF=dF, delta=Delta, n_v=n_v, n_u=n_u)
    core = ft_core.RSCore(p)
    t0 = time.time()
    out = core.solve(tol=1e-10, max_iter=500, multistart=True)
    sec = time.time() - t0
    row = dict(point_id=pid, alpha=alpha, dF=dF, Delta=Delta, n_v=n_v, n_u=n_u,
               order=f"({n_v},{n_u})", status=out["status"],
               M=out["M"], q=out["q"], Q=out["Q"], A=out["A"],
               KAT=out["KAT"], lamAT=out["lamAT"], residual=out["residual"],
               branch=out.get("branch", ""), seconds=sec, lam_ref=lam_ref)
    if np.isfinite(out["lamAT"]) and np.isfinite(out["A"]):
        A2 = out["A"] ** 2
        term2 = A2 - out["lamAT"]          # = alpha*Delta^4*K_AT
        row.update(A2=A2, term2=term2,
                   amp=abs(term2) / max(abs(out["lamAT"]), 1e-300),
                   needed_term_rel=abs(out["lamAT"]) / max(abs(term2), 1e-300))
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="2026-11-19_lead_term_budget")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--orders", default="")
    args = ap.parse_args(argv)
    orders = ORDERS
    if args.orders:
        orders = [tuple(int(x) for x in o.split("x")) for o in args.orders.split(",")]

    jobs = []
    for (pid, a, dF, D, lam_ref) in POINTS:
        for (nv, nu) in orders:
            jobs.append((pid, a, dF, D, nv, nu, lam_ref, 0))

    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, r in enumerate(ex.map(solve_one, jobs), 1):
            rows.append(r)
            print(f"[{k}/{len(jobs)}] {r['point_id']} {r['order']} "
                  f"{r['status']} lamAT={r['lamAT']:.4g} "
                  f"res={r['residual']:.2e} {r['seconds']:.1f}s", flush=True)
    outdir = DATA_ROOT / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    fields = ["point_id", "alpha", "dF", "Delta", "n_v", "n_u", "order", "status",
              "M", "q", "Q", "A", "KAT", "lamAT", "A2", "term2", "amp",
              "needed_term_rel", "residual", "branch", "seconds", "lam_ref"]
    with (outdir / "ladder.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    meta = dict(tag=args.tag, beta=20.0, tau=0.25, m=1.0, lam=0.8,
                orders=orders, model="ft_core.RSCore matched GH",
                host=__import__("os").uname().nodename, n_rows=len(rows),
                wall_s=round(time.time() - t0, 1),
                note=("A2 and term2 are the two cancelling terms of lamAT=A2-alpha*D^4*KAT; "
                      "needed_term_rel = |lamAT|/|term2| is the term-wise relative accuracy "
                      "required to resolve the sign."))
    (outdir / "run.json").write_text(json.dumps(meta, indent=1))
    print(f"[lead] wrote {outdir/'ladder.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
