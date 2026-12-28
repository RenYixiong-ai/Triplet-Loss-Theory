"""e3_certify.py -- independent-node-set certification (R1-M2 W8).

Re-solves M=0 and the aligned branch at representative points on TWO frozen
node sets (Sobol N=32768 seed 20260921 and N=16384 seed 20260922) and reports the
node-set spread of lambda_align and of the branch energy difference
e0(M=0) - e0(aligned).  This quantifies the quadrature uncertainty used to (i)
locate the M=0 instability threshold and (ii) assert that the aligned/M=0 energy
difference only approaches zero (degeneracy) rather than changing sign.

Points: the config `certify.points` plus extra threshold / degeneracy points.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

import e3_io as IO
import e3_lib as L
import e3_phase_continuation as PC

# extra points beyond config certify.points: (alpha, Delta, dF, role)
EXTRA = [
    (0.3, 0.45, 2.0, "threshold_below"),
    (0.3, 0.50, 2.0, "threshold_above"),
    (0.3, 0.80, 2.0, "degeneracy"),
    (0.3, 0.90, 2.0, "degeneracy"),
    (0.3, 1.00, 2.0, "degeneracy"),
    (0.3, 1.10, 2.0, "degeneracy"),
]

FIELDS = ["alpha", "dF", "Delta", "role", "n_nodes", "node_seed",
          "q0", "chi0", "e0_m0", "lambda_align", "M_al", "q_al", "chi_al",
          "e0_al", "e0_diff"]


def one(alpha, delta, dF, role, lam, tau, v, w, ref, cfg, env_kw, env_seed, out):
    m0 = L.solve_m0(alpha, delta, dF, lam, tau, v, w,
                    max_iter=int(cfg["solver"].get("max_iter", 400)),
                    tol=float(cfg["solver"].get("tol", 1e-10)),
                    damping=0.7, fp_cap=int(cfg["solver"].get("fp_cap", 60)),
                    env_seed=env_seed, env_kw=env_kw)
    e0_m0 = np.nan; la = np.nan
    q0 = m0.get("q", np.nan); chi0 = m0.get("chi", np.nan)
    if m0.get("converged") and np.isfinite(q0) and np.isfinite(chi0):
        e0_m0 = (m0.get("obs") or {}).get("e0", np.nan)
        la, _ = L.lambda_align_at_m0(alpha, delta, dF, lam, tau, q0, chi0, v, w,
                                     env_seed=env_seed, env_kw=env_kw)
    e1 = PC.lookup_e1(alpha, delta, dF)
    al = L.solve_aligned(alpha, delta, dF, lam, tau, v, w, ref,
                         env_seed=env_seed, env_kw=env_kw,
                         outer=dict(tol=float(cfg["solver"].get("tol", 1e-10)),
                                    max_iter=int(cfg["solver"].get("max_iter", 400)),
                                    damping=float(cfg["solver"].get("damping", 1.0)),
                                    anderson=int(cfg["solver"].get("anderson", 8)),
                                    anderson_from=float(cfg["solver"].get("anderson_from", 0.05)),
                                    eta_floor=float(cfg["solver"].get("eta_floor", 0.5))),
                         early_break=True,
                         extra_inits=[e1] if e1 is not None else None)
    M_al = q_al = chi_al = e0_al = np.nan
    for r in al:
        if r["converged"] and np.isfinite(r["M"]) and abs(r["M"]) >= 1e-4:
            M_al, q_al, chi_al = r["M"], r["q"], r["chi"]
            e0_al = L.e0_of(alpha, lam, M_al, q_al, chi_al, r.get("ell_mean", np.nan))
            break
    diff = (e0_m0 - e0_al) if (np.isfinite(e0_m0) and np.isfinite(e0_al)) else np.nan
    out.append(dict(alpha=alpha, dF=dF, Delta=delta, role=role,
                    n_nodes=int(v.shape[0]), node_seed=int(cfg["quadrature"]["production"]["seed"]),
                    q0=q0, chi0=chi0, e0_m0=e0_m0, lambda_align=la,
                    M_al=M_al, q_al=q_al, chi_al=chi_al, e0_al=e0_al, e0_diff=diff))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="2026-12-16_certify")
    ap.add_argument("--config", default="phase_diagram_v1.json")
    ap.add_argument("--shard", type=int, nargs=2, required=True, metavar=("K", "N"))
    args = ap.parse_args(argv)

    cfg = IO.load_config(args.config)
    lam = cfg["fixed"]["lambda"]; tau = cfg["fixed"]["tau"]
    inner = cfg["solver"]["inner"]
    env_kw = dict(n_random=int(inner["n_random"]), max_newton=int(inner["max_newton"]),
                  res_tol=float(inner["res_tol"]), curv_tol=float(inner["curv_tol"]))
    env_seed = int(inner["env_seed"])
    ref, _ = PC.load_reference(cfg)
    PC._E1 = PC.load_e1_ref()

    base = [(a, d, f, "certify") for (a, d, f) in cfg["grids"]["certify"]["points"]]
    points = base + EXTRA

    k, n = args.shard
    pts = [p for i, p in enumerate(points) if i % n == k]

    out = []
    for (a, d, f, role) in pts:
        # node set 1: N=32768 (production seed) + node set 2: N=16384 (alt seed)
        for n_nodes, seed in ((32768, 20260921), (16384, 20260922)):
            from zt_quad import make_nodes
            v, w = make_nodes("sobol", n_nodes, seed)
            try:
                one(a, d, f, role, lam, tau, v, w, ref, cfg, env_kw, env_seed, out)
            except Exception as exc:
                print(f"[e3-cert] point a={a} D={d} dF={f} N={n_nodes} EXC {exc}", flush=True)
        print(f"[e3-cert] done a={a} D={d} dF={f}", flush=True)

    path = IO.data_path(f"{args.tag}_shard{k}of{n}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        for r in out:
            wr.writerow(r)
    print(f"[e3-cert] wrote {IO.rel(path)} rows={len(out)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
