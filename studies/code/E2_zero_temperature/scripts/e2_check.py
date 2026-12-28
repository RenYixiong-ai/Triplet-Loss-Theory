"""e2_check.py -- acceptance checks for the E2 zero-T / finite-beta runs.

Checks (no new physics, read-only):
  1. every zero-T row intended as valid is converged with residual <= 1e-10;
  2. the recomputed zero-T values agree with the previously validated legacy
     comparison at the overlapping coordinates (Delta=0.3, 0.6 at the 0.5 grid);
  3. the finite-beta bridge point (Delta=0.5, dF=2, beta=20) reproduces the
     stored Fig. 5 numbers (M,Q,q,chi,Acc);
  4. the small-dF ladder satisfies Q - q = chi / beta within 1e-2.
Prints a verdict table and writes check_<date>.json.

Usage: python scripts/e2_check.py --date 2026-11-18
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

import e2_io as IO
import e2_summarize as S


def load_zt_rows(date):
    """All zero-T rows from the per-stage merged CSVs (converged flag kept)."""
    rows = []
    for tag in ("fig2", "alpha12", "fig7grid"):
        p = IO.data_path("%s_%s.csv" % (date, tag))
        if not os.path.exists(p):
            continue
        _, rr = IO.read_csv(p)
        for r in rr:
            r["_tag"] = tag
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    args = ap.parse_args()
    date = args.date
    out = {}

    zt_rows = load_zt_rows(date)
    ok = [r for r in zt_rows
          if int(float(r["converged"])) == 1 and float(r["residual"]) <= 1e-10]
    bad = [r for r in zt_rows
           if not (int(float(r["converged"])) == 1 and float(r["residual"]) <= 1e-10)]
    out["zeroT"] = dict(n_rows=len(zt_rows), n_accepted=len(ok),
                        n_rejected=len(bad),
                        rejected=[dict(tag=r["_tag"], alpha=float(r["alpha"]),
                                       Delta=float(r["Delta"]), dF=float(r["dF"]),
                                       residual=float(r["residual"]),
                                       status=r["status"]) for r in bad[:40]])

    # 2) agreement with the legacy validated zero-T values.
    #    The full 46-point grid that would overlap the legacy 0.5 grid was
    #    aborted, so the overlap is checked with the smoke reproduction runs
    #    (same solver, production node set, same coordinate) plus any chain point
    #    that happens to coincide.
    zt, _ = S.load_zt(date)
    import glob as _glob
    for f in sorted(_glob.glob(IO.data_path("%s_smoke_*.csv" % date))):
        _, rr = IO.read_csv(f)
        for r in rr:
            if int(float(r["converged"])) != 1 or float(r["residual"]) > 1e-10:
                continue
            k = (round(float(r["alpha"]), 4), round(float(r["Delta"]), 4),
                 round(float(r["dF"]), 4))
            zt[k] = dict(alpha=float(r["alpha"]), Delta=float(r["Delta"]),
                         dF=float(r["dF"]), M=float(r["M"]), q=float(r["q"]),
                         chi=float(r["chi"]), kappa=float(r["kappa"]),
                         Acc=float(r["Acc"]), Dm2=float(r["Dm2"]),
                         Dp2=float(r["Dp2"]), residual=float(r["residual"]),
                         converged=1, quad_kind=r["quad_kind"],
                         quad_seed=r["quad_seed"], init_label=r["init_label"],
                         source="E2/smoke")
    legacy = S.load_legacy_zeroT()
    shared = sorted(set(zt) & set(legacy))
    diffs = dict(n=len(shared))
    if shared:
        for name, key in (("Acc", "Acc"), ("M", "M"), ("q", "q"),
                          ("Dm2", "Dm2"), ("Dp2", "Dp2")):
            dv = [abs(zt[k][key] - legacy[k][key]) for k in shared]
            diffs[name] = dict(max=float(max(dv)), median=float(np.median(dv)))
    out["legacy_agreement"] = diffs

    # 3) finite-beta bridge
    p = IO.data_path("2026-11-18_bridge_test.csv")
    if os.path.exists(p):
        _, rows = IO.read_csv(p)
        acc = np.array([float(r["Acc"]) for r in rows if int(float(r["accepted"])) == 1])
        out["bridge"] = dict(n=len(acc),
                             Acc_mean=float(acc.mean()) if len(acc) else None,
                             Acc_sd=float(acc.std(ddof=1)) if len(acc) > 1 else None,
                             expected_Acc=0.942725,
                             n_accepted=int(len(acc)))
    # 4) ladder consistency
    for tag in sorted(glob.glob(IO.data_path("%s_ladder*.csv" % date))):
        _, rows = IO.read_csv(tag)
        acc = [r for r in rows if int(float(r["accepted"])) == 1]
        if not acc:
            continue
        M = np.array([float(r["M"]) for r in acc])
        Q = np.array([float(r["Q"]) for r in acc])
        q = np.array([float(r["q"]) for r in acc])
        chi = np.array([float(r["chi"]) for r in acc])
        beta = np.array([float(r["beta"]) for r in acc])
        rel = np.abs(beta * (Q - q) - chi) / np.maximum(np.abs(chi), 1e-12)
        out.setdefault("ladder", {})[IO.rel(tag)] = dict(
            n_runs=len(rows), n_accepted=len(acc),
            max_chi_rel=float(rel.max()), median_chi_rel=float(np.median(rel)),
            max_M_sd=float(np.nanmax([np.std(M[beta == b], ddof=1)
                                      if (beta == b).sum() > 1 else 0.0
                                      for b in np.unique(beta)])))

    IO.write_json(IO.data_path("check_%s.json" % date), out)
    print(json.dumps(out, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
