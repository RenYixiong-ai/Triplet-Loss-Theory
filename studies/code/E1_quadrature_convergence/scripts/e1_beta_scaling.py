"""E1: finite-beta AT along the temperature axis at fixed tau=0.25.

For selected (alpha, dF, Delta) points, solve the finite-beta RS saddle at
beta in {5, 20, 50} with the matched Gauss-Hermite solver (code/common/ft_core,
read-only) and compare

    lambda_AT(beta) / beta^2   vs   lambda_AT^0 [zero-T, E1 e1_zt_at.py]

The zero-T reference is read from the C2 grid CSV (or passed explicitly with
--zt-lam).  It checks that the
beta^2 scaling (and *the sign* in the unstable region) survives when the
unstable points are actually negative at tau=0.25 -- the repository has never
tested a beta-evolution at a negative lambda_AT^0 point.

Usage
-----
    python scripts/e1_beta_scaling.py --tag 2026-11-18_beta_scaling \
        --points "(0.9,2.9,1.5);(1.2,0.7,1.4)" --betas 5,20,50 --workers 3
    # or select the most negative points of a C2 grid:
    python scripts/e1_beta_scaling.py --from-zt-csv <csv> --n-neg 6 --workers 6

Outputs: <ROOT>/data/processed/E1_quadrature_convergence/<tag>/
    beta_scaling.csv, beta_scaling.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3]
sys.path.insert(0, str(_HERE.parents[2] / "common"))

import ft_core                                     # noqa: E402

DATA_ROOT = ROOT / "data" / "processed" / "E1_quadrature_convergence"
FIELDS = ["alpha", "dF", "Delta", "tau", "beta", "status", "branch",
          "M", "q", "Q", "chi", "lamAT", "lamAT_over_beta2", "lamAT0",
          "ratio_to_lamAT0", "KAT", "seconds", "n_v", "n_u"]


def parse_points(spec):
    pts = []
    for chunk in spec.split(";"):
        chunk = chunk.strip().strip("()")
        if not chunk:
            continue
        a, dF, d = [float(x) for x in chunk.replace(" ", ",").split(",") if x != ""]
        pts.append((a, dF, d))
    return pts


def load_neg_points(csv_path, n_neg):
    rows = list(csv.DictReader(open(csv_path)))
    ok = [r for r in rows if r.get("AT_status") == "ok"
          and r.get("lamAT0") not in ("", "nan")]
    ok.sort(key=lambda r: float(r["lamAT0"]))
    return [(float(r["alpha"]), float(r["dF"]), float(r["Delta"]),
             float(r["lamAT0"])) for r in ok[:n_neg]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="2026-11-18_beta_scaling")
    ap.add_argument("--points", default="")
    ap.add_argument("--from-zt-csv", default="")
    ap.add_argument("--n-neg", type=int, default=6)
    ap.add_argument("--betas", default="5,20,50")
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--n-v", type=int, default=7)
    ap.add_argument("--n-u", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)

    betas = [float(b) for b in args.betas.split(",")]
    if args.from_zt_csv:
        neg = load_neg_points(Path(args.from_zt_csv), args.n_neg)
        base = [(a, dF, d, lam0) for (a, dF, d, lam0) in neg]
        # also add a stable control (alpha=0.3, dF=2.0, Delta=0.5) if absent
        if not any(abs(a - 0.3) < 1e-9 and abs(dF - 2.0) < 1e-9
                   and abs(d - 0.5) < 1e-9 for a, dF, d, _ in base):
            base.append((0.3, 2.0, 0.5, float("nan")))
        print(f"[beta] points: {[(a, dF, d) for a, dF, d, _ in base]}", flush=True)
    elif args.points:
        base = [(a, dF, d, float("nan")) for (a, dF, d) in parse_points(args.points)]
    else:
        raise SystemExit("give --points or --from-zt-csv")

    pts, lam0_of = [], {}
    for (a, dF, d, lam0) in base:
        lam0_of[(a, dF, d)] = lam0
        for b in betas:
            pts.append(ft_core.Params(m=1.0, beta=b, lam=0.8, tau=args.tau,
                                      alpha=a, dF=dF, delta=d,
                                      n_v=args.n_v, n_u=args.n_u))
    t0 = time.time()
    res = ft_core.scan(pts, n_v=args.n_v, n_u=args.n_u, workers=args.workers,
                       progress=True)
    rows = []
    for p, r in zip(pts, res):
        chi = None
        if r["status"] == "converged" and np.isfinite(r["q"]) \
                and np.isfinite(r["Q"]) and r["q"] >= r["Q"]:
            chi = p.beta * (r["q"] - r["Q"])
        row = dict(alpha=p.alpha, dF=p.dF, Delta=p.delta, tau=p.tau,
                   beta=p.beta, status=r["status"], branch=r.get("branch", ""),
                   M=r["M"], q=r["q"], Q=r["Q"], chi=chi,
                   lamAT=r["lamAT"],
                   lamAT_over_beta2=(r["lamAT"] / p.beta ** 2
                                     if np.isfinite(r["lamAT"]) else np.nan),
                   lamAT0=lam0_of[(p.alpha, p.dF, p.delta)],
                   KAT=r["KAT"], seconds=r["seconds"], n_v=args.n_v, n_u=args.n_u)
        row["ratio_to_lamAT0"] = (row["lamAT_over_beta2"] / row["lamAT0"]
                                  if np.isfinite(row["lamAT0"])
                                  and row["lamAT0"] != 0 else np.nan)
        rows.append(row)
        print(f"[beta] a={p.alpha} dF={p.dF} D={p.delta} beta={p.beta}: "
              f"{r['status']} M={r['M']:.5f} lamAT={r['lamAT']:.4g} "
              f"lamAT/b2={row['lamAT_over_beta2']:.5g} "
              f"lam0={row['lamAT0']:.5g}", flush=True)

    outdir = DATA_ROOT / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "beta_scaling.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    meta = dict(tag=args.tag, tau=args.tau, betas=betas,
                n_v=args.n_v, n_u=args.n_u, workers=args.workers,
                from_zt_csv=args.from_zt_csv, points=[list(p) for p in base],
                wall_s=round(time.time() - t0, 1),
                host=os.uname().nodename,
                note=("finite-beta AT with matched GH at the same tau; compare "
                      "lamAT/beta^2 with the zero-T lamAT^0 of the C2 grid."))
    (outdir / "beta_scaling.json").write_text(json.dumps(meta, indent=1))
    print(f"[beta] wrote {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
