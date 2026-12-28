"""e1_uf_report_tables.py -- read-only report generator for the R1-M5 finite-T
unstable-region battery (companion of e1_unstable_finiteT.py).

Reads
  data/processed/E1_quadrature_convergence/<tag>/methods.csv
  data/processed/E1_quadrature_convergence/<tag>/summary.csv
and prints markdown tables used in
  code/E1_quadrature_convergence/report/unstable_finiteT_findings.md
Nothing is written; the report cites the CSV files for every number.

Usage:
  python scripts/e1_uf_report_tables.py --tag 2026-11-19_unstable_finiteT
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = ROOT / "data" / "processed" / "E1_quadrature_convergence"


def num(x, default=float("nan")):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def f(x, kind="g"):
    v = num(x)
    if not math.isfinite(v):
        return "—"
    if kind == "e":
        return f"{v:.2e}"
    if kind == "3":
        return f"{v:.3f}"
    return f"{v:.6g}"


def load(tag):
    d = DATA_ROOT / tag
    rows = list(csv.DictReader(open(d / "methods.csv")))
    summ = list(csv.DictReader(open(d / "summary.csv")))
    return d, rows, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="2026-11-19_unstable_finiteT")
    args = ap.parse_args()
    d, rows, summ = load(args.tag)
    print(f"# tables from `{d.relative_to(ROOT)}`\n")
    points = sorted({r["id"] for r in rows},
                    key=lambda s: (s[0], int("".join(c for c in s if c.isdigit()) or 0)))
    meta = {r["id"]: r for r in rows}

    # ---------- 1. GH ladder matrix ----------
    print("## 1. matched-GH order ladder (tracked branch, full re-solve)\n")
    orders = ["GH9x4", "GH12x6", "GH12x8", "GH16x8", "GH20x10", "GH24x12"]
    print("| id | kind | λ_ref | " + " | ".join(o.replace("x", "×") for o in orders)
          + " |")
    print("|" + "---|" * (3 + len(orders)))
    for pid in points:
        sel = {}
        for r in rows:
            if r["id"] != pid or r["method"] != "gh_ladder" or r["is_selected"] != "1":
                continue
            key = f"GH{r['n_v']}x{r['n_u']}"
            if num(r["lamAT"]) == num(r["lamAT"]):
                sel[key] = r
        cells = []
        for o in orders:
            r = sel.get(o)
            if r is None:
                cells.append("—")
            elif r["status"] != "converged":
                cells.append(f"*{r['status'][:9]}*")
            else:
                cells.append(f(r["lamAT"]))
        print(f"| {pid} | {meta[pid]['kind'][:14]} | {f(meta[pid]['lam_ref'])} | "
              + " | ".join(cells) + " |")

    # ---------- 2. independent families ----------
    print("\n## 2. independent integration families at the best saddle\n")
    print("| id | kind | GH(top) | outer-Sobol 4096 | mixture c≈3 | inner-GL 28 "
          "| root/Newton | family signs | classification |")
    print("|" + "---|" * 10)
    for pid in points:
        def pick(method, pred):
            for r in rows:
                if r["id"] == pid and r["method"] == method and pred(r):
                    return r
            return None
        gh = None
        for r in rows:
            if r["id"] == pid and r["method"] == "gh_ladder" and r["is_selected"] == "1" \
                    and r["status"] == "converged":
                if gh is None or (int(r["n_v"]), int(r["n_u"])) > (int(gh["n_v"]),
                                                                  int(gh["n_u"])):
                    gh = r
        sb = pick("outer_sobol", lambda r: r["outer_n"] == "4096"
                  and r["status"] == "converged")
        mx = pick("ismc_mixture", lambda r: "scaling" not in r["setting"]
                  and r["status"] == "ok_at_fixed_saddle" and "_c3_" in r["setting"])
        if mx is None:
            mx = pick("ismc_mixture", lambda r: "scaling" not in r["setting"]
                      and r["status"] == "ok_at_fixed_saddle")
        gl = pick("inner_gl", lambda r: "GL28" in r["setting"]
                  and r["status"] == "ok_at_fixed_saddle")
        rt = pick("root_newton", lambda r: r["status"] == "converged")
        s = {r["id"]: r for r in summ}[pid]

        def cell(r):
            return "—" if r is None else f(r["lamAT"])
        print(f"| {pid} | {meta[pid]['kind'][:14]} | {cell(gh)} | {cell(sb)} | "
              f"{cell(mx)} | {cell(gl)} | {cell(rt)} | {s['sign_agreement'][:60]} "
              f"| {s['classification']} |")

    # ---------- 3. per-point summary + error budget ----------
    print("\n## 3. per-point classification and term-wise error budget\n")
    print("| id | kind | α | d_F | Δ | λ_ref | classification | λ_best | spread "
          "| A² | αΔ⁴K_AT | cancellation | rel.err A² | rel.err K_AT | sign resolvable |")
    print("|" + "---|" * 15)
    for s in summ:
        print(f"| {s['id']} | {s['kind'][:14]} | {f(s['alpha'])} | {f(s['dF'])} | "
              f"{f(s['Delta'])} | {f(s['lam_ref'])} | **{s['classification']}** | "
              f"{f(s['lam_best'])} | {f(s['lam_spread_abs'])} | {f(s['A2'])} | "
              f"{f(s['alphaDelta4KAT'])} | {f(s['cancellation_ratio'], '3')} | "
              f"{f(s['relative_error_A2'], 'e')} | "
              f"{f(s['relative_error_KAT'], 'e')} | {s['sign_resolvable']} |")

    # ---------- 4. counts ----------
    print("\n## 4. classification counts\n")
    by_kind = {}
    for s in summ:
        by_kind.setdefault(s["kind"], {}).setdefault(s["classification"], 0)
        by_kind[s["kind"]][s["classification"]] += 1
    cls_all = {}
    for s in summ:
        cls_all[s["classification"]] = cls_all.get(s["classification"], 0) + 1
    print("| kind | " + " | ".join(sorted(cls_all)) + " |")
    print("|" + "---|" * (1 + len(cls_all)))
    for kind, cc in by_kind.items():
        print(f"| {kind} | " + " | ".join(str(cc.get(c, 0))
                                          for c in sorted(cls_all)) + " |")
    print(f"\ntotal: {dict(sorted(cls_all.items()))}")

    # ---------- 5. branch multiplicity ----------
    print("\n## 5. branch scan (24 diverse cold multistarts at (9,4))\n")
    print("| id | kind | distinct converged branches | λ_AT per branch | sign spread |")
    print("|" + "---|" * 5)
    for pid in points:
        brs = [r for r in rows if r["id"] == pid and r["method"] == "branch_scan"
               and r["branch"].startswith("B") and "_member" not in r["setting"]
               and r["status"] == "converged"]
        if not brs:
            print(f"| {pid} | {meta[pid]['kind'][:14]} | 0 | — | — |")
            continue
        vals = [num(r["lamAT"]) for r in brs]
        print(f"| {pid} | {meta[pid]['kind'][:14]} | {len(brs)} | "
              f"{', '.join(f(v) for v in vals)} | "
              f"{'mixed' if min(vals) < 0 < max(vals) else 'single sign'} |")

    # ---------- 6. failures / timeouts ----------
    print("\n## 6. non-converged / timeout / budget rows (kept, not dropped)\n")
    bad = [r for r in rows if r["status"] not in
           ("converged", "ok_at_fixed_saddle")]
    print(f"{len(bad)} / {len(rows)} method rows are not converged rows:")
    from collections import Counter
    cnt = Counter((r["method"], r["status"]) for r in bad)
    for (m, st), n in sorted(cnt.items()):
        print(f"- `{m}` `{st}`: {n}")
    print("\nper point:")
    for pid in points:
        bb = [r for r in bad if r["id"] == pid]
        if bb:
            print(f"- {pid}: " + "; ".join(
                f"{r['method']}/{r['setting']}={r['status']}" for r in bb))


if __name__ == "__main__":
    main()
