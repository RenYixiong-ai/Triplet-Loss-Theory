"""Results digest for the revised manuscript (revision P1).

Reads the new-protocol CSVs and prints the statistics cited in the
manuscript: convergence counts, RS-stable region, temperature differences,
optimal-margin table, capacity verdicts.
Run after the scans complete.
"""

import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


def load_grid(path):
    rows = list(csv.DictReader(open(path)))
    conv = [r for r in rows if r.get("status") == "converged"
            and r.get("branch") == "nontrivial"]
    stable = [r for r in conv
              if r.get("lambdaAT0") not in (None, "")
              and float(r["lambdaAT0"]) > 0]
    return rows, conv, stable


def digest_grid():
    p = DATA / "zero_T_phase_grid.csv"
    if not p.exists():
        print("zero_T grid not ready")
        return
    rows, conv, stable = load_grid(p)
    alphas = sorted({float(r["alpha"]) for r in conv})
    print(f"zero-T grid: total={len(rows)} converged-nontrivial={len(conv)} "
          f"stable={len(stable)}")
    for a in alphas:
        sel = [r for r in conv if float(r["alpha"]) == a]
        st = [r for r in stable if float(r["alpha"]) == a]
        if st:
            dmax = max(float(r["Delta"]) for r in st)
            acc = [float(r["accuracy"]) for r in st]
            print(f"  alpha={a}: conv={len(sel)} stable={len(st)} "
                  f"stable-Delta-max={dmax:.2f} "
                  f"Acc range in stable = [{min(acc):.3f},{max(acc):.3f}]")
        else:
            print(f"  alpha={a}: conv={len(sel)} stable=0")


def digest_diff():
    p0 = DATA / "zero_T_phase_grid.csv"
    pB = DATA / "beta20_phase_grid.csv"
    if not (p0.exists() and pB.exists()):
        print("diff grids not ready")
        return
    r0 = list(csv.DictReader(open(p0)))
    rB = list(csv.DictReader(open(pB)))

    def ok(r):
        return r.get("status") == "converged" and r.get("branch") == "nontrivial"

    z0 = {(float(r["alpha"]), float(r["dF"]), float(r["Delta"])): r
          for r in r0 if ok(r)}
    zB = {(float(r["alpha"]), float(r["dF"]), float(r["Delta"])): r
          for r in rB if ok(r)}
    common = sorted(set(z0) & set(zB))
    print(f"diff: common converged points = {len(common)}")
    for key in ["accuracy", "Dplus2", "Dminus2"]:
        d = [abs(float(z0[k][key]) - float(zB[k][key])) for k in common
             if z0[k].get(key) not in (None, "") and zB[k].get(key) not in (None, "")]
        print(f"  |d{key}|: max={max(d):.3f} mean={np.mean(d):.4f} "
              f"median={np.median(d):.4f}")


def digest_dfstar():
    p = DATA / "zero_T_optimal_dF.csv"
    if not p.exists():
        print("optimal_dF not ready")
        return
    rows = list(csv.DictReader(open(p)))
    arg = [r for r in rows if r["isArgmax"] == "1"]
    print("dF* table (dF<=4 physical window):")
    for r in sorted(arg, key=lambda r: (float(r["alpha"]), float(r["Delta"]))):
        print(f"  alpha={r['alpha']} Delta={r['Delta']}: dF*={r['dF']} "
              f"kind={r['kind']} accFGSM={r['accFGSM']}")


def digest_capacity():
    p = DATA / "zero_T_capacity.csv"
    if not p.exists():
        print("capacity not ready")
        return
    rows = list(csv.DictReader(open(p)))
    from collections import Counter
    c = Counter(r["verdict"] for r in rows)
    print("capacity verdicts:", dict(c))


def digest_m1():
    p = DATA / "m1_beta_convergence.csv"
    if not p.exists():
        print("m1 not ready")
        return
    rows = list(csv.DictReader(open(p)))
    for line in ["lineA", "lineB"]:
        sel = [r for r in rows if r["line"] == line]
        if not sel:
            continue
        ref = [r for r in sel if r["beta"] == "inf"][0]
        print(f"{line} zero-T tau reference: M={ref['M']} q={ref['q']} "
              f"chi={ref['chi']} status={ref['status']}")
        for r in sel:
            if r["beta"] != "inf":
                dM = abs(float(r["M"]) - float(ref["M"])) / max(abs(float(ref["M"])), 1e-12)
                dq = abs(float(r["q"]) - float(ref["q"])) / max(abs(float(ref["q"])), 1e-12)
                dchi = abs(float(r["chi"]) - float(ref["chi"])) / max(abs(float(ref["chi"])), 1e-12)
                print(f"  beta={r['beta']}: dM={dM:.2e} dq={dq:.2e} "
                      f"dchi={dchi:.2e} status={r['status']}")


if __name__ == "__main__":
    digest_grid()
    digest_diff()
    digest_dfstar()
    digest_capacity()
    digest_m1()
