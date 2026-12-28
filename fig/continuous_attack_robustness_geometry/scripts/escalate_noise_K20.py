#!/usr/bin/env python3
"""K=20 noise escalation (PLAN.md Sec. 7.3) for the triggered Gaussian combos.

The noise-precision audit found Acc sd/sqrt(5) marginally above 0.002 for the
four Gaussian (alpha, Delta=0.6, N in {200,500}) combos.  This re-runs those
combos with K=20 independent Gaussian-noise realisations (keeping the K=5 base
as the first 5 realisations so the old sigma=0.2 point is preserved) and saves
the K=20 mean curves to data/raw/gaussian_K20/.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, out_path, derive_seed, load_config, atomic_write_bytes
import gaussian_core as gc
import gaussian_attack as ga

REPO = os.path.realpath(os.path.join(ROOT, "..", ".."))
GAUSS_RUNS = os.path.join(REPO, "fig", "gaussian_theory_experiment_comparison", "data", "runs")

COMBOS = [(0.3, 0.6, 200), (0.3, 0.6, 500), (1.2, 0.6, 200), (1.2, 0.6, 500)]
K = 20


def make_noise(Delta, N, repeat, K):
    n = 2 * 10000
    arr = np.empty((K, n, N), dtype=np.float64)
    for k in range(K):
        seed = derive_seed("gaussian_noise", "noise", Delta=Delta, N=N, repeat=repeat, k=k)
        arr[k] = np.random.default_rng(seed).standard_normal((n, N))
    return arr


def process(alpha, Delta, N, repeat, cfg):
    g = cfg["gaussian"]
    sigma_grid = np.arange(g["gaussian_sigma_grid"]["start"],
                           g["gaussian_sigma_grid"]["stop"] + 1e-12,
                           g["gaussian_sigma_grid"]["step"])
    X, y = gc.make_test(Delta, N, repeat, g["test_per_class"])
    ZETA = make_noise(Delta, N, repeat, K)
    rec = gc.load_weights(GAUSS_RUNS, alpha, Delta, N, repeat)
    W = rec["W"]
    nf = W.shape[0]
    ns = len(sigma_grid)
    acc = np.empty((nf, ns)); dp = np.empty((nf, ns)); dm = np.empty((nf, ns))
    gap = np.empty((nf, ns)); per_Acc = np.empty((nf, K, ns))
    per_Dp = np.empty((nf, K, ns)); per_Dm = np.empty((nf, K, ns))
    for j in range(nf):
        w = W[j]
        h = X @ w
        proj = (ZETA @ w) / np.sqrt(N)  # PLAN 12.1 scaling
        for si, sigma in enumerate(sigma_grid):
            accs = np.empty(K); dps = np.empty(K); dms = np.empty(K)
            for k in range(K):
                h_adv = h + sigma * proj[k]
                emb = np.tanh(h_adv)
                accs[k] = float(np.mean((y * h_adv > 0).astype(float)))
                dpx, dmx = gc.distance_moments_scalar(emb, y)
                dps[k] = dpx; dms[k] = dmx
            acc[j, si] = float(accs.mean()); dp[j, si] = float(dps.mean())
            dm[j, si] = float(dms.mean()); gap[j, si] = float(dms.mean() - dps.mean())
            per_Acc[j, :, si] = accs; per_Dp[j, :, si] = dps; per_Dm[j, :, si] = dms
    out = dict(alpha=alpha, Delta=Delta, N=N, repeat=repeat, dF=rec["dF"],
               sigma=sigma_grid, K=K, acc=acc, Dplus2=dp, Dminus2=dm, gap=gap,
               per_Acc=per_Acc, per_Dplus2=per_Dp, per_Dminus2=per_Dm,
               meta=json.dumps(dict(task="continuous_attack_robustness_geometry_K20",
                                    combo=(alpha, Delta, N, repeat), K=K)))
    buf = io.BytesIO(); np.savez_compressed(buf, **out)
    p = out_path("data", "raw", "gaussian_K20", f"a{alpha}_D{Delta}_N{N}_r{repeat}.npz")
    atomic_write_bytes(p, buf.getvalue())
    return p


def main():
    cfg = load_config()
    t0 = time.time()
    n = 0
    for a, d, N in COMBOS:
        for r in cfg["gaussian"]["repeats"]:
            p = out_path("data", "raw", "gaussian_K20", f"a{a}_D{d}_N{N}_r{r}.npz")
            if os.path.exists(p):
                continue
            process(a, d, N, r, cfg)
            n += 1
    print(f"[K20] wrote {n} combos in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
