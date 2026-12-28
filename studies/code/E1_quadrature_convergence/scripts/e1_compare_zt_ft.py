"""E1/C3: pointwise comparison of zero-T AT (this work) vs finite-T AT (Fig. 6).

Inputs (read-only):
  - C2 grid CSV produced by e1_zerot_at_grid.py (zero-T AT at tau=0.25)
  - fig/rs_finite_temperature_at_stability/data/
        rs_finite_temperature_at_stability_scan.npz
    (the production Fig. 6 finite-T map, beta=20, tau=0.25, (n_v,n_u)=(9,4))
  - optionally fig/rs_finite_temperature_at_stability/data/at_boundary_summary.json
    (the 21-point re-solve audit) to flag whether a matched point is confirmed

For every C2 point that lies exactly on the Fig. 6 grid, compare
sign(lamAT0) and sign(lamAT(beta=20)), and also compare lamAT(20)/400 with
lamAT0 (the naive beta^2 rescaling).  The deliverable is the count of sign
agreements / disagreements plus the list of disagreements with values.

Output: <ROOT>/data/processed/E1_quadrature_convergence/<tag>/
  zt_vs_ft.csv, zt_vs_ft_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3]
REPO = ROOT.parent                    # repository root
FIG6 = REPO / "fig" / "rs_finite_temperature_at_stability" / "data"
DATA_ROOT = ROOT / "data" / "processed" / "E1_quadrature_convergence"


def sgn(x):
    if not np.isfinite(x):
        return 0
    return 1 if x > 0 else (-1 if x < 0 else 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--zt-csv", required=True)
    ap.add_argument("--fig6-npz", default=str(FIG6 / "rs_finite_temperature_at_stability_scan.npz"))
    ap.add_argument("--audit-json", default=str(FIG6 / "at_boundary_summary.json"))
    ap.add_argument("--tag", default="2026-11-18_zt_vs_ft")
    args = ap.parse_args(argv)

    zt = list(csv.DictReader(open(args.zt_csv)))
    d = np.load(args.fig6_npz, allow_pickle=True)
    alphas, dFs, Ds = d["alphas"], d["dF"], d["Delta"]
    lamAT, conv = d["lamAT"], d["converged"]

    audit = {}
    p = Path(args.audit_json)
    if p.exists():
        rec = json.loads(p.read_text())
        for r in rec.get("boundary_confirm", []):
            audit[(round(r["alpha"], 6), round(r["dF"], 6), round(r["Delta"], 6))] = \
                ("confirmed" if r["confirmed"] else "undecided",
                 "signflip" if not r["sign_same"] else "samesign", r["kind"])

    rows = []
    for r in zt:
        if r.get("AT_status") != "ok":
            continue
        a, dF, D = float(r["alpha"]), float(r["dF"]), float(r["Delta"])
        try:
            ia = int(np.argmin(np.abs(alphas - a)))
            iF = int(np.argmin(np.abs(dFs - dF)))
            iD = int(np.argmin(np.abs(Ds - D)))
        except Exception:
            continue
        if not (abs(alphas[ia] - a) < 1e-9 and abs(dFs[iF] - dF) < 1e-9
                and abs(Ds[iD] - D) < 1e-9):
            continue
        lam_ft = float(lamAT[ia, iD, iF])
        conv_pt = bool(conv[ia, iD, iF])
        lam0 = float(r["lamAT0"])
        key = (round(a, 6), round(dF, 6), round(D, 6))
        aud = audit.get(key, ("not-audited", "", ""))
        rows.append(dict(alpha=a, dF=dF, Delta=D, lamAT0=lam0, lamAT_ft=lam_ft,
                         conv_ft=conv_pt, sign0=sgn(lam0), sign_ft=sgn(lam_ft),
                         sign_agree=(sgn(lam0) == sgn(lam_ft)),
                         scaled_ft=lam_ft / 400.0 if np.isfinite(lam_ft) else np.nan,
                         ratio=((lam_ft / 400.0) / lam0) if lam0 != 0 else np.nan,
                         audit_status=aud[0], audit_sign=aud[1], audit_kind=aud[2]))

    outdir = DATA_ROOT / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    fields = ["alpha", "dF", "Delta", "lamAT0", "lamAT_ft", "conv_ft",
              "sign0", "sign_ft", "sign_agree", "scaled_ft", "ratio",
              "audit_status", "audit_sign", "audit_kind"]
    csv_path = outdir / "zt_vs_ft.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    both = [r for r in rows if r["sign0"] != 0 and r["sign_ft"] != 0]
    agree = [r for r in both if r["sign_agree"]]
    neg0 = [r for r in both if r["sign0"] < 0]
    neg_ft = [r for r in both if r["sign_ft"] < 0]
    mism = [r for r in both if not r["sign_agree"]]
    ratios = np.array([r["ratio"] for r in rows if np.isfinite(r["ratio"])])
    summary = dict(
        tag=args.tag, n_zt_ok_rows=len(rows), n_matched=len(rows),
        n_both_nonzero=len(both), n_sign_agree=len(agree),
        sign_agreement=float(len(agree) / max(1, len(both))),
        n_zt_negative=len(neg0), n_ft_negative=len(neg_ft),
        n_mismatch=len(mism),
        mismatches=[{k: r[k] for k in ("alpha", "dF", "Delta", "lamAT0",
                                      "lamAT_ft", "audit_status")} for r in mism],
        ratio_median=float(np.median(ratios)) if ratios.size else None,
        ratio_p10_p90=([float(np.percentile(ratios, 10)),
                        float(np.percentile(ratios, 90))] if ratios.size else None),
        note=("lamAT0 = zero-T tau=0.25 (this work, frozen scrambled Sobol 1024); lamAT_ft = production "
              "Fig. 6 map (beta=20, tau=0.25, (9,4)); scaled_ft = lamAT_ft/400."),
        created=__import__("time").strftime("%Y-%m-%dT%H:%M:%S"),
    )
    (outdir / "zt_vs_ft_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "mismatches"},
                     indent=1), flush=True)
    print(f"[cmp] wrote {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
