"""Report the numbers the manuscript results sections need, computed from
the NEW (revision-14-compliant) CSVs.  All statements are honest: converged
means final-state residual <= tol AND n_fail == 0 (zero-T grid).

Output sections: phase grid, AT, beta20 diff, experiment line, capacity.
"""
import csv
from collections import Counter
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


def load(p):
    return list(csv.DictReader(open(DATA / p)))


def f(x, default=np.nan):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def main():
    # ---------- zero-T phase grid ----------
    g = load("zero_T_phase_grid.csv")
    print("== zero_T_phase_grid ==")
    print("rows:", len(g), "status:", dict(Counter(r["status"] for r in g)))
    conv = [r for r in g if r["status"] == "converged"]
    print("converged:", len(conv))
    print("converged & nFail>0:", sum(1 for r in conv if f(r.get("nFail")) > 0))
    print("converged & resRecheck>2e-4:",
          sum(1 for r in conv if f(r.get("resRecheck")) > 2e-4))
    nontr = [r for r in conv if r.get("branch") == "nontrivial"]
    print("converged & nontrivial:", len(nontr))
    for a in [0.3, 0.6, 0.9]:
        sub = [r for r in nontr if abs(f(r["alpha"]) - a) < 1e-9]
        if sub:
            print(f"  alpha={a}: {len(sub)} nontrivial, "
                  f"Delta range {min(f(r['Delta']) for r in sub):.2f}-"
                  f"{max(f(r['Delta']) for r in sub):.2f}")
        else:
            print(f"  alpha={a}: 0 nontrivial (scan incomplete?)")
    # AT
    at_known = [r for r in nontr if r.get("lambdaAT0") not in (None, "", "nan")
                and np.isfinite(f(r["lambdaAT0"]))]
    at_stab = [r for r in at_known if f(r["lambdaAT0"]) > 0]
    at_unst = [r for r in at_known if f(r["lambdaAT0"]) <= 0]
    at_unk = [r for r in nontr
              if r.get("AT_status") in ("unknown",) or not np.isfinite(f(r["lambdaAT0"]))]
    print("AT: known", len(at_known), "stable", len(at_stab),
          "unstable", len(at_unst), "unknown", len(at_unk))
    if at_unst:
        v = [f(r["lambdaAT0"]) for r in at_unst]
        print("  unstable lambdaAT0 range:", min(v), "to", max(v))

    # ---------- beta20 grid ----------
    b = load("beta20_phase_grid.csv")
    print("\n== beta20_phase_grid ==")
    print("rows:", len(b), "status:", dict(Counter(r["status"] for r in b)))
    bc = [r for r in b if r["status"] == "converged"
          and r.get("branch") == "nontrivial"]
    print("converged & nontrivial:", len(bc))

    # ---------- zero-T vs beta20 diff ----------
    print("\n== zero-T vs beta20 (key-joined, both converged & nontrivial) ==")
    def key(r):
        return (r["alpha"], f(float(r["dF"]), -1), f(float(r["Delta"]), -1))
    bmap = {key(r): r for r in bc}
    joined = [(r, bmap[key(r)]) for r in nontr if key(r) in bmap]
    print("joined pairs:", len(joined))
    for field, nm in [("accuracy", "dAcc"), ("Dplus2", "dDp2"),
                      ("Dminus2", "dDm2")]:
        d = [abs(f(r[field]) - f(r2[field])) for r, r2 in joined
             if np.isfinite(f(r[field])) and np.isfinite(f(r2[field]))]
        if d:
            print(f"  |{nm}|: mean {np.mean(d):.3f} median {np.median(d):.3f} "
                  f"max {np.max(d):.3f} (n={len(d)})")

    # ---------- experiment line ----------
    e = load("zero_T_experiment_line.csv")
    print("\n== zero_T_experiment_line ==")
    print("rows:", len(e), "status:", dict(Counter(r["status"] for r in e)))
    for a in ["0.2", "1.0"]:
        sel = sorted([r for r in e if r["alpha"] == a], key=lambda r: f(r["dF"]))
        acc = [f(r["accuracy"]) for r in sel]
        if acc:
            im = int(np.argmin(acc))
            plat = [a_ for a_, r in zip(acc, sel) if f(r["dF"]) >= 4.0]
            print(f"  alpha={a}: n={len(sel)} min Acc={min(acc):.3f} at "
                  f"dF={f(sel[im]['dF']):.1f}, plateau(dF>=4) mean "
                  f"{np.mean(plat):.4f}")

    # ---------- capacity ----------
    c = load("zero_T_capacity.csv")
    if c:
        print("\n== zero_T_capacity ==")
        print("rows:", len(c))
        print("verdicts:", dict(Counter(r.get("verdict") for r in c)))
        for r in c:
            print(f"  dF={r['dF']} D={r['Delta']} a={r['alpha']}: "
                  f"{r.get('verdict')}")

    # ---------- AT beta evolution ----------
    a = load("at_beta_evolution.csv")
    if a:
        print("\n== at_beta_evolution ==")
        for r in a:
            print(f"  dF={r['dF']} D={r['Delta']} a={r['alpha']} "
                  f"beta={r['beta']}: {r['status']} "
                  f"scaled={r.get('lambdaAT_scaled','')[:8]} "
                  f"zeroT={r.get('lambdaAT0','')[:8]}")


if __name__ == "__main__":
    main()
