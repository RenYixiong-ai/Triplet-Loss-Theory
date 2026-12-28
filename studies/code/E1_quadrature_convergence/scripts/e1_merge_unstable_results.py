"""Lead-side merge of the two unstable-region batteries (R1-M5).

Reads whatever is available:
  data/processed/E1_quadrature_convergence/2026-11-19_unstable_finiteT/summary.csv
  data/processed/E1_quadrature_convergence/2026-11-19_unstable_zerot/summary.csv
  data/processed/E1_quadrature_convergence/2026-11-19_lead_term_budget/ladder.csv
  data/processed/E1_quadrature_convergence/2026-11-19_zerot_rescued_map/rescued.csv

Writes a unified point table + statistics to
  data/processed/E1_quadrature_convergence/2026-11-19_merged/{merged_summary.csv,merged_stats.json}

The two batteries were written by different teammates, so the reader is
defensive: it picks the first existing column name among known aliases.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
DATA = ROOT / "data" / "processed" / "E1_quadrature_convergence"

FINITE = DATA / "2026-11-19_unstable_finiteT" / "summary.csv"
ZERO = DATA / "2026-11-19_unstable_zerot" / "summary.csv"
LEAD = DATA / "2026-11-19_lead_term_budget" / "ladder.csv"
RESCUED = DATA / "2026-11-19_zerot_rescued_map" / "rescued.csv"
OUT = DATA / "2026-11-19_merged"


def pick(row, *names, default=""):
    for n in names:
        if n in row and row[n] not in ("", None):
            return row[n]
    return default


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def read_summary(path, region):
    out = []
    if not path.exists():
        return out
    with path.open() as fh:
        for r in csv.DictReader(fh):
            out.append(dict(
                region=region,
                id=pick(r, "id", "point_id"),
                alpha=fnum(pick(r, "alpha")),
                dF=fnum(pick(r, "dF", "dF_", "d_F")),
                Delta=fnum(pick(r, "Delta", "delta")),
                kind=pick(r, "kind", "category"),
                production_ref=fnum(pick(r, "lam_ref", "lam_reference")),
                classification=pick(r, "classification", "class"),
                best_method=pick(r, "best_method", "method"),
                best_value=fnum(pick(r, "best_value", "lam_best", "lamAT", "lamAT0")),
                spread=fnum(pick(r, "spread", "lam_spread_abs", "u_lam")),
                sign_agreement=pick(r, "sign_agreement"),
                n_families=pick(r, "n_families", "n_trusted"),
                term_budget_ok=pick(r, "sign_resolvable", "sign_resolvable_"),
                notes=pick(r, "notes", "reason", "note"),
            ))
    return out


def main():
    rows = read_summary(FINITE, "finiteT") + read_summary(ZERO, "zeroT")
    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["region", "id", "alpha", "dF", "Delta", "kind", "production_ref",
              "classification", "best_method", "best_value", "spread",
              "sign_agreement", "n_families", "term_budget_ok", "notes"]
    with (OUT / "merged_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    stats = {"n_points": len(rows),
             "by_region": {}, "by_classification": {}, "by_region_class": {}}
    for reg in ("finiteT", "zeroT"):
        sub = [r for r in rows if r["region"] == reg]
        stats["by_region"][reg] = len(sub)
        stats["by_classification"][reg] = dict(Counter(r["classification"] for r in sub))
        stats["by_region_class"][reg] = {
            "n": len(sub),
            "resolved_stable": sum(r["classification"] == "resolved_stable" for r in sub),
            "resolved_unstable": sum(r["classification"] == "resolved_unstable" for r in sub),
            "undecided": sum(r["classification"] == "undecided" for r in sub),
            "saddle_not_converged": sum(r["classification"] == "saddle_not_converged" for r in sub),
        }
    # lead ladder: how many points have both (9,4) and (16,8) finite
    if LEAD.exists():
        by = {}
        with LEAD.open() as fh:
            for r in csv.DictReader(fh):
                by.setdefault(r["point_id"], {})[r["order"]] = fnum(r["lamAT"])
        n_both = sum(1 for pid, d in by.items()
                     if d.get("(9,4)") is not None and d.get("(16,8)") is not None)
        signsame = sum(1 for pid, d in by.items()
                       if d.get("(9,4)") is not None and d.get("(16,8)") is not None
                       and (d["(9,4)"] > 0) == (d["(16,8)"] > 0))
        stats["lead_ladder"] = {"n_points": len(by), "n_with_94_168": n_both,
                                "n_same_sign": signsame,
                                "sign_agreement": (signsame / n_both) if n_both else None}
    if RESCUED.exists():
        with RESCUED.open() as fh:
            rr = list(csv.DictReader(fh))
        stats["rescued_map"] = {"n": len(rr),
                                "classification": dict(Counter(r.get("classification", "") for r in rr))}
    (OUT / "merged_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    print(f"wrote {OUT/'merged_summary.csv'}")


if __name__ == "__main__":
    main()
