#!/usr/bin/env python3
"""Extract the independent finite-temperature RS layer (beta=20, tau=0.25).

Reads the already-converged RS scan (read-only sibling) and extracts the order
parameters (M, Q) at the 10 margins for alpha in {0.3,1.2} x Delta in {0.3,0.6},
computes R1 from the Gaussian weight marginal, and evaluates the analytic
attack curves (FGSM / Gaussian) for the RS layer.  Cross-checks against the
sibling theory_lines (M/Q/Acc/Dm2/Dp2) and the rs_robustness clean table
(R1/gamma1/kappa/eps_c at alpha=0.3, Delta=0.6).

Source (read-only):
  fig/rs_finite_temperature_at_stability/data/rs_finite_temperature_at_stability_scan.npz
Cross-checks:
  fig/gaussian_theory_experiment_comparison/data/theory/theory_lines.npz
  fig/rs_robustness_alpha_0p3/data/robustness_clean_delta0p6.npz
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np

from common import ROOT, out_path, sha256_file
from gaussian_attack import analytic_layer, rs_R1_from_marginal
from gaussian_core import M_, gh_nodes

REPO = os.path.realpath(os.path.join(ROOT, "..", ".."))
RS_SCAN = os.path.join(REPO, "fig", "rs_finite_temperature_at_stability",
                       "data", "rs_finite_temperature_at_stability_scan.npz")
TH_LINES = os.path.join(REPO, "fig", "gaussian_theory_experiment_comparison",
                        "data", "theory", "theory_lines.npz")
RS_ROBUST = os.path.join(REPO, "fig", "rs_robustness_alpha_0p3", "data",
                         "robustness_clean_delta0p6.npz")
RS_ROBUST_FGSM = os.path.join(REPO, "fig", "rs_robustness_alpha_0p3", "data",
                              "robustness_fgsm_delta0p6.npz")

ALPHAS = [0.3, 1.2]
DELTAS = [0.3, 0.6]
MARGINS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
N_GH = 512


def main(eps_grid, sigma_grid):
    z = np.load(RS_SCAN, allow_pickle=False)
    alphas = np.asarray(z["alphas"], dtype=float)
    Delta_arr = np.asarray(z["Delta"], dtype=float)
    dF_arr = np.asarray(z["dF"], dtype=float)
    M = np.asarray(z["M"], dtype=float)
    Q = np.asarray(z["Q"], dtype=float)
    q = np.asarray(z["q"], dtype=float)
    conv = np.asarray(z["converged"], dtype=float)
    resid = np.asarray(z["residual"], dtype=float)
    nontriv = np.asarray(z["nontrivial"], dtype=float)

    ai = {float(a): int(np.where(np.isclose(alphas, a))[0][0]) for a in ALPHAS}
    di = {float(d): int(np.where(np.isclose(Delta_arr, d))[0][0]) for d in DELTAS}
    fi = {float(f): int(np.where(np.isclose(dF_arr, f))[0][0]) for f in MARGINS}

    rows = []
    for a in ALPHAS:
        for d in DELTAS:
            i, j = ai[a], di[d]
            for f in MARGINS:
                k = fi[f]
                Mv = float(M[i, j, k]); Qv = float(Q[i, j, k])
                qv = float(q[i, j, k])
                R1 = rs_R1_from_marginal(Mv, Qv)
                kappa = M_ * Mv / np.sqrt(Qv) if Qv > 0 else np.nan
                gamma1 = R1 / np.sqrt(Qv) if Qv > 0 else np.nan
                eps_c = M_ * Mv / R1 if R1 > 0 else np.nan
                layer = analytic_layer(Mv, Qv, R1, d, M_, eps_grid, sigma_grid, N_GH)
                rows.append(dict(alpha=a, Delta=d, dF=f, M=Mv, Q=Qv, q=qv, R1=R1,
                                 kappa=kappa, gamma1=gamma1, eps_c=eps_c,
                                 converged=int(conv[i, j, k]),
                                 nontrivial=int(nontriv[i, j, k]),
                                 residual=float(resid[i, j, k]), layer=layer))

    # ---- cross-check vs theory_lines.npz ----
    th = np.load(TH_LINES, allow_pickle=False)
    th_alpha = np.asarray(th["alphas"], dtype=float)
    th_Delta = np.asarray(th["Deltas"], dtype=float)
    th_dF = np.asarray(th["dF"], dtype=float)
    th_M = np.asarray(th["M"], dtype=float)
    th_Q = np.asarray(th["Q"], dtype=float)
    xcheck = {}
    for r in rows:
        ia = int(np.where(np.isclose(th_alpha, r["alpha"]))[0][0])
        id_ = int(np.where(np.isclose(th_Delta, r["Delta"]))[0][0])
        ik = int(np.where(np.isclose(th_dF, r["dF"]))[0][0])
        xcheck[(r["alpha"], r["Delta"], r["dF"])] = dict(
            M=float(th_M[ia, id_, ik]), Q=float(th_Q[ia, id_, ik]))
    max_M = max(abs(r["M"] - xcheck[(r["alpha"], r["Delta"], r["dF"])]["M"]) for r in rows)
    max_Q = max(abs(r["Q"] - xcheck[(r["alpha"], r["Delta"], r["dF"])]["Q"]) for r in rows)

    # ---- cross-check R1/gamma1/kappa/eps_c vs rs_robustness clean (a=0.3, D=0.6) ----
    rb = np.load(RS_ROBUST, allow_pickle=False)
    rb_dF = np.asarray(rb["dF"], dtype=float)
    rb_R1 = np.asarray(rb["R1"], dtype=float)
    rb_gamma1 = np.asarray(rb["gamma1"], dtype=float)
    rb_kappa = np.asarray(rb["kappa"], dtype=float)
    # eps_c lives in the FGSM robustness table
    rb_f = np.load(RS_ROBUST_FGSM, allow_pickle=False)
    rb_f_dF = np.asarray(rb_f["dF"], dtype=float)
    rb_eps_c = np.asarray(rb_f["eps_c"], dtype=float)
    max_dR1 = 0.0; max_dg = 0.0; max_dk = 0.0; max_de = 0.0
    for r in rows:
        if abs(r["alpha"] - 0.3) > 1e-12 or abs(r["Delta"] - 0.6) > 1e-12:
            continue
        ik = int(np.where(np.isclose(rb_dF, r["dF"]))[0][0])
        max_dR1 = max(max_dR1, abs(r["R1"] - float(rb_R1[ik])))
        max_dg = max(max_dg, abs(r["gamma1"] - float(rb_gamma1[ik])))
        max_dk = max(max_dk, abs(r["kappa"] - float(rb_kappa[ik])))
        max_de = max(max_de, abs(r["eps_c"] - float(rb_eps_c[ik])))

    meta = dict(
        source_npz=RS_SCAN, source_sha256=sha256_file(RS_SCAN),
        crosscheck_theory_lines=TH_LINES,
        crosscheck_rs_robustness=RS_ROBUST,
        m=M_, beta=20.0, tau=0.25, lam=0.8,
        quadrature="uniform_trapezoidal_L8_N2048",
        max_abs_diff_M_vs_theory_lines=max_M, max_abs_diff_Q_vs_theory_lines=max_Q,
        max_abs_diff_R1_vs_rs_robust=max_dR1, max_abs_diff_gamma1_vs_rs_robust=max_dg,
        max_abs_diff_kappa_vs_rs_robust=max_dk, max_abs_diff_eps_c_vs_rs_robust=max_de,
    )

    # write CSV (scalar fields only, no layer curves)
    cols = ["alpha", "Delta", "dF", "M", "Q", "q", "R1", "kappa", "gamma1",
            "eps_c", "converged", "nontrivial", "residual"]
    csv_path = out_path("data", "theory", "gaussian_rs_lines.csv")
    with open(csv_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({c: r[c] for c in cols})

    # write npz (scalar fields + analytic layer curves as 2D arrays)
    nA, nD, nF = len(ALPHAS), len(DELTAS), len(MARGINS)
    ne, ns = len(eps_grid), len(sigma_grid)
    scalar = {c: np.full((nA, nD, nF), np.nan) for c in
              ("M", "Q", "q", "R1", "kappa", "gamma1", "eps_c", "converged",
               "nontrivial", "residual")}
    fgsm = {c: np.full((nA, nD, nF, ne), np.nan) for c in
            ("Acc", "mu", "nu", "Dplus2", "Dminus2", "gap", "signed_field")}
    gauss = {c: np.full((nA, nD, nF, ns), np.nan) for c in
             ("Acc", "mu", "nu", "Dplus2", "Dminus2", "gap", "signed_field")}
    for r in rows:
        a = ALPHAS.index(r["alpha"]); d = DELTAS.index(r["Delta"])
        f = MARGINS.index(r["dF"])
        for c in scalar:
            scalar[c][a, d, f] = r[c]
        for c in fgsm:
            fgsm[c][a, d, f] = r["layer"]["fgsm"][c]
        for c in gauss:
            gauss[c][a, d, f] = r["layer"]["gaussian"][c]

    np.savez_compressed(
        out_path("data", "theory", "gaussian_rs_lines.npz"),
        alphas=np.array(ALPHAS), Deltas=np.array(DELTAS), dF=np.array(MARGINS),
        eps=np.asarray(eps_grid), sigma=np.asarray(sigma_grid),
        **scalar,
        **{f"fgsm_{c}": fgsm[c] for c in fgsm},
        **{f"gauss_{c}": gauss[c] for c in gauss},
        meta=json.dumps(meta, sort_keys=True))
    print(f"[extract_theory] wrote {csv_path}", flush=True)
    print(f"[extract_theory] wrote gaussian_rs_lines.npz", flush=True)
    print(f"[extract_theory] cross-check M/Q vs theory_lines: max|dM|={max_M:.3e} "
          f"max|dQ|={max_Q:.3e}", flush=True)
    print(f"[extract_theory] cross-check R1/gamma1/kappa/eps_c vs rs_robust (a=0.3,D=0.6): "
          f"R1={max_dR1:.3e} gamma1={max_dg:.3e} kappa={max_dk:.3e} eps_c={max_de:.3e}",
          flush=True)
    return 0


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    cfg = __import__("common").load_config()
    g = cfg["gaussian"]
    eps_grid = np.arange(g["fgsm_eps_grid"]["start"], g["fgsm_eps_grid"]["stop"]
                         + 1e-12, g["fgsm_eps_grid"]["step"])
    sigma_grid = np.arange(g["gaussian_sigma_grid"]["start"],
                           g["gaussian_sigma_grid"]["stop"] + 1e-12,
                           g["gaussian_sigma_grid"]["step"])
    raise SystemExit(main(eps_grid, sigma_grid))
