#!/usr/bin/env python3
"""Extract beta=20 finite-temperature RS theory lines for the 2x3 figure.

The independent RS saddle-point solutions (M, Q=self-overlap, q=inter-replica)
are reused from an already-converged sibling scan.  No theory solver is run
here; this script only reads saved results, recomputes the three observables
(Acc, D_-^2, D_+^2) from (M, Q) with Gauss-Hermite quadrature, and writes them
into THIS task directory as data/theory/theory_lines.{npz,csv}.

Source of the RS order parameters (read-only):
  fig/rs_finite_temperature_at_stability/data/rs_finite_temperature_at_stability_scan.npz
      md5 f077b03b6337f9b5bb1caa6b62c1e05a
      produced by fig/rs_finite_temperature_at_stability/scripts/rs_core.py
      (a local copy of theory_reinforcement/code/rs_core.py, md5 89ebe7b295300d3df3a44702971c6fd4)
      with fixed parameters m=1, beta=20, tau=0.25, lambda=0.8,
      quadrature n_v=9, n_u=4, tol 1e-11, dF-ascending continuation, M>=0 branch.

Cross-check (read-only):
  fig/rs_alpha_0p3/data/rs_alpha_0p3_scan_final.csv
      independently stores Acc, D_-^2, D_+^2 at alpha=0.3; used to validate
      the observable computation below.

Observables (publication/physica_a_submission/main.tex Sec. 3.1, and PLAN.md):
  kappa  = m M / sqrt(Q)
  Acc    = Phi(kappa / Delta)
  mu     = E_u[ tanh(m M + Delta sqrt(Q) u) ],  nu = E_u[ tanh^2(...) ]
  D_-^2  = 2 (nu + mu^2),   D_+^2 = 2 (nu - mu^2)
where u ~ N(0,1) and Q is the SELF-overlap (test-field variance is Delta^2 Q).

The required lines are alpha in {0.3, 1.2} x Delta in {0.3, 0.6} over
dF in [0, 4.5] step 0.1 (46 points).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC_NPZ = os.path.join(
    ROOT, "..", "rs_finite_temperature_at_stability", "data",
    "rs_finite_temperature_at_stability_scan.npz")
XCHECK_CSV = os.path.join(
    ROOT, "..", "rs_alpha_0p3", "data", "rs_alpha_0p3_scan_final.csv")
OUT_DIR = os.path.join(ROOT, "data", "theory")

FIXED = dict(m=1.0, beta=20.0, tau=0.25, lam=0.8)
ALPHAS = [0.3, 1.2]
DELTAS = [0.3, 0.6]
N_GH = 120  # Gauss-Hermite order for the 1-D observable averages


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gh_nodes1(n: int):
    x, w = np.polynomial.hermite.hermgauss(n)
    return math.sqrt(2.0) * x, w / math.sqrt(math.pi)


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def observables(M: float, Q: float, m: float, Delta: float, n_gh: int = N_GH):
    """Compute Acc, D_-^2, D_+^2 from order parameters (matches rs_core)."""
    if not np.isfinite(M) or not np.isfinite(Q) or Q <= 0.0:
        return dict(kappa=np.nan, Acc=np.nan, Dm2=np.nan, Dp2=np.nan)
    u, w = gh_nodes1(n_gh)
    t1 = np.tanh(m * M + Delta * math.sqrt(Q) * u)
    t2 = np.tanh(-m * M + Delta * math.sqrt(Q) * u)
    mu1 = float(np.sum(w * t1))
    mu2 = float(np.sum(w * t2))
    nu1 = float(np.sum(w * t1 ** 2))
    nu2 = float(np.sum(w * t2 ** 2))
    Dm2 = max(0.0, nu1 + nu2 - 2.0 * mu1 * mu2)
    Dp2 = max(0.0, nu1 + nu2 - mu1 ** 2 - mu2 ** 2)
    kappa = m * M / math.sqrt(Q)
    return dict(kappa=float(kappa), Acc=float(norm_cdf(kappa / Delta)),
                Dm2=float(Dm2), Dp2=float(Dp2))


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    src_md5 = md5(SRC_NPZ)
    print(f"[extract_theory] source {SRC_NPZ} md5={src_md5}", flush=True)

    z = np.load(SRC_NPZ)
    alphas = z["alphas"]
    Delta_arr = z["Delta"]
    dF = z["dF"]
    M = z["M"]
    Q = z["Q"]
    q = z["q"]
    conv = z["converged"]
    nontriv = z["nontrivial"]
    lamAT = z["lamAT"]
    residual = z["residual"]

    ai = {float(a): i for i, a in enumerate(alphas)}
    di = {float(d): i for i, d in enumerate(Delta_arr)}

    rows = []
    for a in ALPHAS:
        for dl in DELTAS:
            i, j = ai[a], di[dl]
            for k, f in enumerate(dF):
                mval = float(M[i, j, k])
                qval = float(Q[i, j, k])
                qint = float(q[i, j, k])
                obs = observables(mval, qval, FIXED["m"], dl)
                rows.append({
                    "alpha": a, "Delta": dl, "dF": float(f),
                    "M": mval, "Q": qval, "q": qint,
                    "kappa": obs["kappa"], "Acc": obs["Acc"],
                    "Dm2": obs["Dm2"], "Dp2": obs["Dp2"],
                    "converged": int(conv[i, j, k]),
                    "nontrivial": int(nontriv[i, j, k]),
                    "lamAT": float(lamAT[i, j, k]),
                    "residual": float(residual[i, j, k]),
                })

    nbad = sum(1 for r in rows if r["converged"] != 1 or r["nontrivial"] != 1)
    nlam = sum(1 for r in rows if not np.isfinite(r["lamAT"]) or r["lamAT"] <= 0.0)
    print(f"[extract_theory] {len(rows)} theory points; "
          f"non-converged/non-trivial={nbad}, lamAT<=0 or NaN={nlam}", flush=True)

    xref = {}
    with open(XCHECK_CSV) as fh:
        for r in csv.DictReader(fh):
            key = (round(float(r["Delta"]), 9), round(float(r["dF"]), 9))
            xref[key] = r
    max_abs = {k: 0.0 for k in ("M", "Q", "Acc", "Dm2", "Dp2")}
    for r in rows:
        if abs(r["alpha"] - 0.3) > 1e-12:
            continue
        key = (round(r["Delta"], 9), round(r["dF"], 9))
        ref = xref.get(key)
        if ref is None:
            continue
        for k in ("M", "Q", "Acc", "Dm2", "Dp2"):
            diff = abs(r[k] - float(ref[k]))
            max_abs[k] = max(max_abs[k], diff)
    print(f"[extract_theory] cross-check max|diff| vs rs_alpha_0p3 (alpha=0.3): "
          f"{max_abs}", flush=True)

    cols = ["alpha", "Delta", "dF", "M", "Q", "q", "kappa", "Acc", "Dm2", "Dp2",
            "converged", "nontrivial", "lamAT", "residual"]
    csv_path = os.path.join(OUT_DIR, "theory_lines.csv")
    with open(csv_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)

    nA, nD, nF = len(ALPHAS), len(DELTAS), len(dF)
    arrs = {c: np.full((nA, nD, nF), np.nan) for c in
            ("M", "Q", "q", "kappa", "Acc", "Dm2", "Dp2",
             "converged", "nontrivial", "lamAT", "residual")}
    for r in rows:
        a = ALPHAS.index(r["alpha"]); d = DELTAS.index(r["Delta"])
        k = int(round(r["dF"] * 10))
        for c in arrs:
            arrs[c][a, d, k] = r[c]
    meta = dict(FIXED, alphas=ALPHAS, Deltas=DELTAS,
                dF=list(map(float, dF)), n_gh=N_GH,
                source_npz=SRC_NPZ, source_md5=src_md5,
                crosscheck_csv=XCHECK_CSV,
                note="beta=20 finite-T RS; Q=self-overlap, q=inter-replica; "
                     "test-field variance = Delta^2 Q")
    npz_path = os.path.join(OUT_DIR, "theory_lines.npz")
    np.savez_compressed(npz_path, alphas=np.array(ALPHAS), Deltas=np.array(DELTAS),
                        dF=dF, **arrs, meta=json.dumps(meta))
    print(f"[extract_theory] wrote {csv_path}", flush=True)
    print(f"[extract_theory] wrote {npz_path}", flush=True)

    print("")
    print("alpha  Delta  dF      M          Q          Acc       Dm2       Dp2")
    for r in rows:
        if r["dF"] in (0.0, 2.0, 4.5):
            print(f"{r['alpha']:5.1f} {r['Delta']:5.2f} {r['dF']:4.1f} "
                  f"{r['M']:9.6f} {r['Q']:9.6f} {r['Acc']:9.6f} "
                  f"{r['Dm2']:9.6f} {r['Dp2']:9.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
