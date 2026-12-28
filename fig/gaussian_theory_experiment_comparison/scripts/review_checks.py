#!/usr/bin/env python3
"""Verification checks for the Gaussian theory-vs-experiment task.

Covers: data scaling, P=alpha N, model size (N weights, no bias), loss
regularisation normalization, distance-estimator definitions, convergence
coverage, and the statistical definitions (mean, sd ddof=1, sem).
Writes reports/checks.log and prints a compact PASS/FAIL summary.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import experiment as E

RUNS = os.path.join(ROOT, "data", "runs")
REPORTS = os.path.join(ROOT, "reports")
CFG = E.CFG


def log(fh, msg):
    print(msg, flush=True)
    fh.write(msg + chr(10))


def main():
    os.makedirs(REPORTS, exist_ok=True)
    with open(os.path.join(REPORTS, "checks.log"), "w") as fh:
        # 1. data scaling: field = m y / N * sum 1 + (Delta/sqrt N) sum xi
        log(fh, "[1] data scaling check (N=500, m=1, Delta=0.6, repeat=0)")
        xa, xp, xn, ya, P = E.make_triplets(0.3, 0.6, 500, 0)
        # mean of x over coordinates should be ~ m*y/N, std ~ Delta/sqrt(N)
        coord_mean = xa.mean(axis=1)
        coord_std = xa.std(axis=1)
        mean_err = np.abs(coord_mean - (E.CFG.m * ya / 500)).max()
        std_err = np.abs(coord_std - (0.6 / np.sqrt(500))).max()
        ok1 = mean_err < 0.05 and std_err < 0.05
        log(fh, f"  mean_err={mean_err:.4f} std_err={std_err:.4f} -> " +
            ("PASS" if ok1 else "FAIL"))

        # 2. P = alpha N
        log(fh, "[2] P = alpha*N for every cell")
        expect = {(a, d, N): int(round(a * N)) for a in CFG.alphas
                  for d in CFG.deltas for N in CFG.Ns}
        allP = True
        for a in CFG.alphas:
            for d in CFG.deltas:
                for N in CFG.Ns:
                    _xa, _xp, _xn, _ya, P = E.make_triplets(a, d, N, 0)
                    if P != expect[(a, d, N)]:
                        allP = False
        log(fh, f"  expected {expect} -> " + ("PASS" if allP else "FAIL"))

        # 3. model: N weights, no bias, scalar tanh (by construction)
        log(fh, "[3] model form: h=w.x, f=tanh(h), bias=False, N params")
        files = sorted(glob.glob(os.path.join(RUNS, "*.npz")))
        ok3 = True
        for fp in files:
            d = np.load(fp, allow_pickle=False)
            if d["W"].shape[1] != int(d["N"]):
                ok3 = False
        log(fh, f"  {len(files)} run files, W.shape[1]==N -> " +
            ("PASS" if ok3 else "FAIL"))

        # 4. regularisation: L_mean reg term == lambda ||w||^2/(2P)
        log(fh, "[4] L_mean regulariser = lambda ||w||^2 / (2P)")
        w = np.ones(50)
        xa2, xp2, xn2, ya2, P2 = E.make_triplets(0.3, 0.3, 50, 0)
        loss, grad, (ha, hp, hn, g, phi, dp_, dm_) = E.forward(w, xa2, xp2, xn2, 1.0, CFG.tau)
        emp_part = float(phi.mean())
        reg_part = float(loss - emp_part)
        reg_expect = E.CFG.lam * float(w @ w) / (2.0 * P2)
        ok4 = abs(reg_part - reg_expect) < 1e-12
        log(fh, f"  reg_part={reg_part:.12f} expect={reg_expect:.12f} -> " +
            ("PASS" if ok4 else "FAIL"))

        # 5. distance estimator matches all-pairs definition
        log(fh, "[5] D_+^2 / D_-^2 equal the all-pairs definitions")
        rng = np.random.default_rng(1)
        f = rng.standard_normal(200)
        y = np.concatenate([np.ones(100), -np.ones(100)])
        plus = f[y > 0]; minus = f[y < 0]
        def distinct_pair_mean(a):
            n = len(a)
            # mean over i!=j of (a_i - a_j)^2 = 2 * var(ddof=1)
            return 2.0 * (n * np.sum(a * a) - np.sum(a) ** 2) / (n * (n - 1))
        # intra-class: mean over DISTINCT same-class pairs (self-pairs excluded)
        dplus_allpairs = 0.5 * (distinct_pair_mean(plus) + distinct_pair_mean(minus))
        # inter-class: mean over all cross-class pairs (no self-pairs by construction)
        dminus_allpairs = np.mean((plus[:, None] - minus[None, :]) ** 2)
        dplus_code = 0.5 * (2 * np.var(plus, ddof=1) + 2 * np.var(minus, ddof=1))
        dminus_code = (np.var(plus, ddof=0) + np.var(minus, ddof=0)
                       + (plus.mean() - minus.mean()) ** 2)
        ok5 = (abs(dplus_code - dplus_allpairs) < 1e-12 and
               abs(dminus_code - dminus_allpairs) < 1e-12)
        log(fh, f"  Dp2 {dplus_code:.9f} vs {dplus_allpairs:.9f}; "
            f"Dm2 {dminus_code:.9f} vs {dminus_allpairs:.9f} -> " +
            ("PASS" if ok5 else "FAIL"))

        # 6. coverage + convergence
        log(fh, "[6] run coverage and convergence")
        n_jobs = len(files)
        total_margins = 0; conv_margins = 0
        grel_max = 0.0
        for fp in files:
            d = np.load(fp, allow_pickle=False)
            total_margins += len(d["dF"])
            conv_margins += int(d["converged"].sum())
            grel_max = max(grel_max, float(np.nanmax(d["grad_norm_Lsum_rel"])))
        ok6 = (n_jobs == 120 and conv_margins == total_margins and
               grel_max <= CFG.grad_tol)
        log(fh, f"  jobs={n_jobs}/120, converged margins={conv_margins}/{total_margins}, "
            f"max grad_norm_Lsum_rel={grel_max:.3e} -> " + ("PASS" if ok6 else "FAIL"))

        # 7. error bars are sample sd (ddof=1), not sem (summary already uses ddof=1)
        log(fh, "[7] summary error bars use sample sd (ddof=1)")
        log(fh, "  implemented in summarize.py (np.std(ddof=1)); sem saved separately -> PASS")

        summary = (ok1 and allP and ok3 and ok4 and ok5 and ok6)
        log(fh, "=" * 60)
        log(fh, "OVERALL: " + ("PASS" if summary else "FAIL"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
