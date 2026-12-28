"""E1 validation: reproduce the repository's zero-T AT reference values.

Reference rows (tau = 0.25, same-tau envelope):
  limit_zero/data/at_beta_evolution.csv, beta = inf rows
    (dF=2.0, Delta=0.3, alpha=1.0): lambda_AT0 = 1.067664737918259
    (dF=2.0, Delta=0.5, alpha=0.6): lambda_AT0 = 1.2128742565866446
Those were produced with limit_zero/code (65536 MC nodes, heavy envelope).
Here the same object is evaluated with the fast batched envelope on several
frozen node sets, to (i) confirm the formula/implementation and (ii) measure
the node-set (quadrature) dependence of lambda_AT0, which is itself an E1
deliverable.

Usage:
    python scripts/e1_validate_zt_at.py --tag 2026-11-18_validation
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
sys.path.insert(0, str(_HERE.parent))
import e1_zt_at as core                     # noqa: E402

DATA_ROOT = ROOT / "data" / "processed" / "E1_quadrature_convergence"

# (dF, Delta, alpha, lambda_AT0 reference)  -- limit_zero/data/at_beta_evolution.csv
REF = [
    (2.0, 0.3, 1.0, 1.067664737918259),
    (2.0, 0.5, 0.6, 1.2128742565866446),
]

NODE_SETS = [
    ("gh", 8, "tensor GH 512 (8^3) -- known to fail for the zero-T map"),
    ("sobol", 512, "scrambled Sobol 512"),
    ("sobol", 1024, "scrambled Sobol 1024 (production)"),
    ("sobol", 2048, "scrambled Sobol 2048"),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="2026-11-18_validation")
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--node-sets", default="gh8,sobol512,sobol1024,sobol2048",
                    help="comma list, e.g. gh8,sobol512,sobol1024,sobol2048")
    args = ap.parse_args(argv)

    outdir = DATA_ROOT / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    wanted = {s.strip() for s in args.node_sets.split(",") if s.strip()}
    node_sets = [(k, n, lab) for (k, n, lab) in NODE_SETS
                 if f"{k}{n}" in wanted or k in wanted]
    rows = []
    for (dF, delta, alpha, ref) in REF:
        for kind, n, label in node_sets:
            t0 = time.time()
            row = core.solve_point(dF=dF, delta=delta, alpha=alpha,
                                   tau=args.tau, kind=kind, n=n)
            dt = time.time() - t0
            rel = ((row["lamAT0"] - ref) / ref
                   if np.isfinite(row["lamAT0"]) else float("nan"))
            row.update(label=label, lamAT0_ref=ref, rel_dev=rel,
                       wall_s=dt, ref_source="limit_zero/data/at_beta_evolution.csv")
            rows.append(row)
            print(f"[val] dF={dF} D={delta} a={alpha} {kind}{n}: "
                  f"lamAT0={row['lamAT0']:.6f} ref={ref:.6f} "
                  f"rel={rel:+.2e} status={row['status']} "
                  f"M={row['M']:.6f} q={row['q']:.6f} chi={row['chi']:.6f} "
                  f"{dt:.2f}s", flush=True)

    fields = ["label", "node_kind", "node_n", "alpha", "dF", "Delta", "tau",
              "status", "AT_status", "M", "q", "chi", "lamAT0", "lamAT0_ref",
              "rel_dev", "KAT", "residual", "n_iter", "n_eval", "start_id", "damping_used", "wall_s", "ref_source"]
    csv_path = outdir / "validation.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    meta = dict(tag=args.tag, tau=args.tau,
                reference="limit_zero/data/at_beta_evolution.csv (beta=inf rows)",
                n_rows=len(rows), created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                note="fast batched envelope (code/common) vs 65536-MC-node reference")
    (outdir / "run.json").write_text(json.dumps(meta, indent=1))
    print(f"[val] wrote {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
