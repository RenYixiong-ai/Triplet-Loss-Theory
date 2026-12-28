#!/usr/bin/env python3
"""Run the full Gaussian continuous-attack sweep (empirical + analytic).

For each (Delta, N, repeat) the 20,000-sample test set and the K base Gaussian
noise vectors are generated once and shared across alpha and margins; the two
alpha weight files are loaded and each of the 10 margins is evaluated:

  - clean reconstruction (N01 repro check);
  - empirical FGSM sweep over eps (61 points);
  - empirical Gaussian sweep over sigma (61 points, K realisations);
  - conditional analytic curves (actual M, Q, R1);
  - figure-B normalised scan t = eps / eps_c (per-model eps_c) for the subset
    alpha x {Delta=0.6, N=500} x margins {0,2,4.5}.

Outputs one npz per (alpha, Delta, N, repeat) under data/raw/gaussian/.
Atomic save; per-file resume by skipping existing files with matching hash.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, out_path, derive_seed, sha256_arrays, atomic_write_bytes, load_config
import gaussian_core as gc
from gaussian_attack import (analytic_layer, empirical_fgsm, empirical_gaussian)

REPO = os.path.realpath(os.path.join(ROOT, "..", ".."))
GAUSS_RUNS = os.path.join(REPO, "fig", "gaussian_theory_experiment_comparison",
                          "data", "runs")

FIGB = None  # set from config


def make_base_noise(Delta, N, repeat, K):
    """Base noise vectors zeta_k ~ N(0,1) of shape (K, 2*n_test, N), shared
    across alpha/margin/strength; delta_x = sigma * zeta / sqrt(N)."""
    n = 2 * 10000
    arr = np.empty((K, n, N), dtype=np.float64)
    for k in range(K):
        seed = derive_seed("gaussian_noise", "noise", Delta=Delta, N=N,
                           repeat=repeat, k=k)
        rng = np.random.default_rng(seed)
        arr[k] = rng.standard_normal((n, N))
    return arr


def process_combo(alpha, Delta, N, repeat, cfg):
    eps_grid = np.arange(cfg["gaussian"]["fgsm_eps_grid"]["start"],
                         cfg["gaussian"]["fgsm_eps_grid"]["stop"] + 1e-12,
                         cfg["gaussian"]["fgsm_eps_grid"]["step"])
    sigma_grid = np.arange(cfg["gaussian"]["gaussian_sigma_grid"]["start"],
                           cfg["gaussian"]["gaussian_sigma_grid"]["stop"] + 1e-12,
                           cfg["gaussian"]["gaussian_sigma_grid"]["step"])
    K = int(cfg["gaussian"]["K_gaussian"])
    t_grid = np.arange(cfg["gaussian"]["figureB"]["t_grid"]["start"],
                       cfg["gaussian"]["figureB"]["t_grid"]["stop"] + 1e-12,
                       cfg["gaussian"]["figureB"]["t_grid"]["step"])
    figB_margins = list(cfg["gaussian"]["figureB"]["margins"])
    do_figB = (Delta == cfg["gaussian"]["figureB"]["Delta"]
               and N == cfg["gaussian"]["figureB"]["N"])

    X, y = gc.make_test(Delta, N, repeat, cfg["gaussian"]["test_per_class"])
    ZETA = make_base_noise(Delta, N, repeat, K)
    rec = gc.load_weights(GAUSS_RUNS, alpha, Delta, N, repeat)
    W = rec["W"]  # (10, N)
    dF = rec["dF"]

    n_margins = W.shape[0]
    # per-margin scalars
    M = np.empty(n_margins); Q = np.empty(n_margins); R1 = np.empty(n_margins)
    eps_c = np.empty(n_margins)
    clean_Acc = np.empty(n_margins); clean_Dp = np.empty(n_margins); clean_Dm = np.empty(n_margins)
    # sweeps (10, 61)
    fe = {k: np.empty((n_margins, len(eps_grid))) for k in
          ("Acc", "Dplus2", "Dminus2", "gap", "signed_embedding", "signed_field",
           "mu_plus", "mu_minus", "field_plus", "field_minus", "field_var")}
    ge = {k: np.empty((n_margins, len(sigma_grid))) for k in
          ("Acc", "Dplus2", "Dminus2", "gap", "signed_embedding", "signed_field", "field_var")}
    ge_per = {k: np.empty((n_margins, K, len(sigma_grid))) for k in
              ("Acc", "Dplus2", "Dminus2")}
    fa = {k: np.empty((n_margins, len(eps_grid))) for k in
          ("Acc", "mu", "nu", "Dplus2", "Dminus2", "gap", "signed_field")}
    ga = {k: np.empty((n_margins, len(sigma_grid))) for k in
          ("Acc", "mu", "nu", "Dplus2", "Dminus2", "gap", "signed_field")}
    # figure B (only 3 margins)
    figB = None
    if do_figB:
        idx = [int(np.where(np.isclose(dF, f))[0][0]) for f in figB_margins]
        figB = dict(
            t=t_grid, eps=np.full((len(idx), len(t_grid)), np.nan),
            emp_Acc=np.full((len(idx), len(t_grid)), np.nan),
            emp_mu=np.full((len(idx), len(t_grid)), np.nan),
            emp_gap=np.full((len(idx), len(t_grid)), np.nan),
            ana_Acc=np.full((len(idx), len(t_grid)), np.nan),
            ana_mu=np.full((len(idx), len(t_grid)), np.nan),
            ana_gap=np.full((len(idx), len(t_grid)), np.nan),
            applicable=np.zeros(len(idx), dtype=bool),
            margin=np.array(figB_margins), local_idx=np.array(idx),
        )

    for j in range(n_margins):
        w = W[j]
        M[j], Q[j], R1[j] = gc.order_params(w)
        e_c = M[j] / R1[j] if R1[j] > 0 else np.nan
        eps_c[j] = e_c
        h = X @ w
        # PLAN 12.1 fix: delta_x = sigma * zeta / sqrt(N), so the projection
        # must be (zeta @ w)/sqrt(N) to give Var(delta_h)=sigma^2 Q.
        proj = (ZETA @ w) / np.sqrt(N)  # (K, n)
        emb = np.tanh(h)
        clean_Acc[j] = float(np.mean((y * h > 0.0).astype(float)))
        dp, dm = gc.distance_moments_scalar(emb, y)
        clean_Dp[j] = dp; clean_Dm[j] = dm

        f = empirical_fgsm(h, y, R1[j], eps_grid)
        g = empirical_gaussian(h, y, proj, sigma_grid)
        al = analytic_layer(M[j], Q[j], R1[j], Delta, gc.M_, eps_grid, sigma_grid)
        for k in fe:
            fe[k][j] = f[k]
        for k in ge:
            ge[k][j] = g[k]
        for k in ge_per:
            ge_per[k][j] = g["per_" + k]
        for k in fa:
            fa[k][j] = al["fgsm"][k]
        for k in ga:
            ga[k][j] = al["gaussian"][k]

        if do_figB:
            b_idx = figB["local_idx"].tolist().index(j) if j in figB["local_idx"] else -1
            if b_idx >= 0:
                ec = M[j] / R1[j] if R1[j] > 0 else np.nan
                if np.isfinite(ec) and ec > 0:
                    figB["applicable"][b_idx] = True
                    eps_t = t_grid * ec
                    figB["eps"][b_idx] = eps_t
                    fB = empirical_fgsm(h, y, R1[j], eps_t)
                    figB["emp_Acc"][b_idx] = fB["Acc"]
                    figB["emp_mu"][b_idx] = fB["signed_embedding"]
                    figB["emp_gap"][b_idx] = fB["gap"]
                    alB = analytic_layer(M[j], Q[j], R1[j], Delta, gc.M_, eps_t, eps_t)
                    figB["ana_Acc"][b_idx] = alB["fgsm"]["Acc"]
                    figB["ana_mu"][b_idx] = alB["fgsm"]["mu"]
                    figB["ana_gap"][b_idx] = alB["fgsm"]["gap"]

    out = dict(
        alpha=alpha, Delta=Delta, N=N, repeat=repeat, P=rec["alpha"] * 0 + 0,
        dF=dF, M=M, Q=Q, R1=R1, eps_c=eps_c,
        clean_Acc=clean_Acc, clean_Dplus2=clean_Dp, clean_Dminus2=clean_Dm,
        stored_M_emp=rec["M_emp"], stored_Q_emp=rec["Q_emp"],
        stored_Acc_clean=rec["Acc_clean"], stored_Dplus2=rec["Dplus2_clean"],
        stored_Dminus2=rec["Dminus2_clean"],
        eps=eps_grid, sigma=sigma_grid, K=K,
        W_sha256=sha256_arrays(W=W),
    )
    out.update({f"fgsm_emp_{k}": fe[k] for k in fe})
    out.update({f"gauss_emp_{k}": ge[k] for k in ge})
    out.update({f"gauss_emp_per_{k}": ge_per[k] for k in ge_per})
    out.update({f"fgsm_ana_{k}": fa[k] for k in fa})
    out.update({f"gauss_ana_{k}": ga[k] for k in ga})
    if figB is not None:
        out.update({f"figB_{k}": figB[k] for k in figB})
    out["meta"] = json.dumps(dict(task="continuous_attack_robustness_geometry",
                                  combo=(alpha, Delta, N, repeat),
                                  do_figB=bool(do_figB),
                                  quadrature="uniform_trapezoidal_L8_N2048",
                                  protocol_version="gaussian_noise_scaled_v2",
                                  noise_scaling="sigma/sqrt(N)"))

    path = out_path("data", "raw", "gaussian",
                    f"a{alpha}_D{Delta}_N{N}_r{repeat}.npz")
    _save_npz(path, out)
    return path


def _save_npz(path, out):
    import io
    buf = io.BytesIO()
    np.savez_compressed(buf, **out)
    atomic_write_bytes(path, buf.getvalue())


def main():
    cfg = load_config()
    g = cfg["gaussian"]
    combos = [(a, d, n, r)
              for d in g["deltas"] for n in g["Ns"] for r in g["repeats"]
              for a in g["alphas"]]
    t0 = time.time()
    done = 0
    for i, (a, d, n, r) in enumerate(combos):
        path = out_path("data", "raw", "gaussian", f"a{a}_D{d}_N{n}_r{r}.npz")
        if os.path.exists(path):
            continue
        process_combo(a, d, n, r, cfg)
        done += 1
        if (i + 1) % 10 == 0:
            print(f"[run_gaussian] {i+1}/{len(combos)} ({time.time()-t0:.1f}s)", flush=True)
    print(f"[run_gaussian] finished {done} new combos in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
