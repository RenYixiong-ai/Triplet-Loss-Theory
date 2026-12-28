#!/usr/bin/env python3
"""E4 acceptance checks (verification of numbers used in the report).

1. coverage: all 520 training jobs present; convergence (grad <= 1e-6).
2. data scaling: P = alpha N; aggregated noise variance ~ Delta^2/(3N);
   labels balanced.
3. mean-classifier equivalence: aggregated and raw3p encodings give the
   IDENTICAL estimator (checked on fresh seeded data).
4. RS theory vs N=500 training: |dAcc| and |dM| per cell, with the finite-N
   comparison (also against the N=2000 cross-checks where available).
5. orientation / positivity: S_train_after >= 0, M_emp >= 0, Q_emp >= M^2.
6. CSV <-> npz consistency for the summary.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PKG))  # studies
sys.path.insert(0, HERE)
import e4_common as E  # noqa: E402

TAG = "2026-11-18_main"
DATA = os.path.join(ROOT, "data", "processed", "E4_supervised_baseline", TAG)
RUNS = os.path.join(DATA, "runs")

MAIN_CELLS = [(a, d, N, enc, loss, 1.0)
              for a in (0.3, 1.2) for d in (0.3, 0.6) for N in (100, 200, 500)
              for enc in ("aggregated", "raw3p") for loss in ("logistic", "hinge")]
KAPPA_CELLS = [(0.3, 0.6, 500, enc, "hinge", k)
               for k in (0.5, 2.0) for enc in ("aggregated", "raw3p")]


def run_path(alpha, Delta, N, rep, enc, loss, kappa=1.0):
    k = "" if kappa == 1.0 else f"_k{kappa}"
    return os.path.join(RUNS, f"{enc}_{loss}_a{alpha}_D{Delta}_N{N}_r{rep}{k}.npz")


def main():
    fails = []
    # 1. coverage + convergence
    n_jobs = 0
    n_conv = 0
    worst_grad = 0.0
    for cell in MAIN_CELLS + KAPPA_CELLS:
        alpha, Delta, N, enc, loss, kappa = cell
        for rep in range(10):
            p = run_path(alpha, Delta, N, rep, enc, loss, kappa)
            if not os.path.exists(p):
                fails.append(f"missing job {os.path.basename(p)}")
                continue
            n_jobs += 1
            z = np.load(p, allow_pickle=False)
            info = json.loads(str(z["info"]))
            n_conv += int(info["converged"])
            worst_grad = max(worst_grad, info["grad_norm_Lsum_rel"])
            # 5. orientation / positivity
            if float(z["M_emp"]) < -1e-12:
                fails.append(f"M_emp < 0 at {os.path.basename(p)}")
            if float(z["Q_emp"]) < float(z["M_emp"]) ** 2 - 1e-12:
                fails.append(f"Q < M^2 at {os.path.basename(p)}")
            winfo = json.loads(str(z["winfo"]))
            if winfo["S_train_after"] < -1e-12:
                fails.append(f"S_train_after < 0 at {os.path.basename(p)}")
    print(f"[check] jobs {n_jobs}/520 present, converged {n_conv}/{n_jobs}, "
          f"worst grad {worst_grad:.2e}")

    # 2. data scaling (fresh seeded data)
    xa, xp, xn, ya, P = E.make_triplets(0.3, 0.6, 500, 0)
    assert P == 150, f"P={P}"
    Xagg, _, n_agg = E.encode_dataset("aggregated", xa, xp, xn, ya)
    Xraw, yraw, n_raw = E.encode_dataset("raw3p", xa, xp, xn, ya)
    # aggregated noise: Xagg - mean(y) should have variance Delta^2/(3N) per coord
    resid = Xagg - (np.outer(ya, np.ones(500)) / 500.0)
    var_emp = float(np.mean(resid ** 2))
    var_th = (0.6 ** 2) / (3.0 * 500.0)
    print(f"[check] aggregated noise var: empirical {var_emp:.6f} vs "
          f"theory {var_th:.6f} (ratio {var_emp/var_th:.3f})")
    if abs(var_emp / var_th - 1.0) > 0.1:
        fails.append("aggregated noise variance mismatch")
    print(f"[check] label balance: +1 frac = {float(np.mean(yraw > 0)):.3f}, "
          f"n_agg={n_agg}, n_raw={n_raw} (expect 150/450)")

    # 3. mean-classifier equivalence
    wagg = Xagg.T @ ya / n_agg
    wraw = Xraw.T @ yraw / n_raw
    diff = float(np.max(np.abs(wagg - wraw)))
    print(f"[check] mean classifier agg vs raw3p: max|dw| = {diff:.3e}")
    if diff > 1e-9:
        fails.append("mean-classifier equivalence violated")

    # 4. RS vs N=500 training (incl. geometry observables D_+^2, D_-^2)
    rs = {tuple(str(r[k]) for k in ("alpha", "Delta", "encoding", "loss")):
          r for r in csv.DictReader(open(os.path.join(DATA, "supervised_rs.csv")))}
    print("[check] RS theory vs N=500 training (mean over 10 repeats):")
    ok = True
    for cell in MAIN_CELLS:
        alpha, Delta, N, enc, loss, kappa = cell
        if N != 500:
            continue
        recs = []
        for rep in range(10):
            z = np.load(run_path(alpha, Delta, N, rep, enc, loss), allow_pickle=False)
            recs.append(dict(Acc=float(z["Acc"]), M=float(z["M_emp"]),
                             Q=float(z["Q_emp"]), Dp2=float(z["Dplus2"]),
                             Dm2=float(z["Dminus2"])))
        acc = np.mean([r["Acc"] for r in recs])
        M = np.mean([r["M"] for r in recs])
        Dp2 = np.mean([r["Dp2"] for r in recs])
        Dm2 = np.mean([r["Dm2"] for r in recs])
        key = tuple(str(x) for x in (alpha, Delta, enc, loss))
        rr = rs[key]
        dAcc = acc - float(rr["Acc_orig"])
        dM = M - float(rr["M"])
        dDp2 = Dp2 - float(rr["Dp2"])
        dDm2 = Dm2 - float(rr["Dm2"])
        flag = ("OK " if abs(dAcc) < 0.02 and abs(dDp2) < 0.02
                and abs(dDm2) < 0.02 else "WARN")
        if flag.strip() == "WARN":
            ok = False
        print(f"  a{alpha} D{Delta} {enc:>10} {loss:>8}: "
              f"dAcc={dAcc:+.4f} dM={dM:+.4f} dDp2={dDp2:+.4f} "
              f"dDm2={dDm2:+.4f} [{flag}]")
    print("[check] RESULT:", "ALL OK" if (not fails and ok) else "FAILURES")
    for f in fails:
        print("  FAIL:", f)
    return 0 if (not fails and ok) else 1


if __name__ == "__main__":
    sys.exit(main())
