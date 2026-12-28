# =============================================================================
# e8_run_scan.py -- E8 anisotropic-covariance RS scan (special cases +
# spectral effects).  Reads config/config.json, writes CSVs to
# data/processed/E8_anisotropic/<tag>/.
#
# Usage:
#   cd code/E8_anisotropic
#   python3 scripts/e8_run_scan.py --config config/config.json
# =============================================================================
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.dirname(HERE)   # code/E8_anisotropic
CODE = os.path.dirname(PACKAGE)   # code
COMMON = os.path.join(CODE, "common")
sys.path.insert(0, COMMON)

import rs_aniso as RA  # noqa: E402


def data_out_dir(cfg):
    return os.path.join(PACKAGE, cfg["output"]["data_dir"], cfg["output"]["tag"])


def load_config(path):
    with open(path) as fh:
        return json.load(fh)


def make_params(cfg):
    b = cfg["base"]
    q = cfg["quadrature"]
    return RA.AnisoParams(m=b["m"], beta=b["beta"], lam=b["lam"], tau=b["tau"],
                          alpha=b["alpha"], n_v=q["n_v"], n_u=q["n_u"])


def solve_one(p, spec, dF, solver_cfg):
    p = RA.AnisoParams(m=p.m, beta=p.beta, lam=p.lam, tau=p.tau,
                       alpha=p.alpha, dF=dF, n_v=p.n_v, n_u=p.n_u)
    core = RA.AnisoRSCore(p, spec)
    out = core.solve(tol=solver_cfg["tol"], max_iter=solver_cfg["max_iter"],
                     damping=solver_cfg["damping"], anderson=solver_cfg["anderson"],
                     multistart=solver_cfg["multistart"])
    return out


def write_csv(path, fieldnames, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_special_cases(cfg, p):
    dFs = cfg["dF_grid"]
    sc = cfg["special_cases"]
    rows = []
    # isotropic
    for dF in dFs:
        out = solve_one(p, RA.Spectrum.isotropic(sc["isotropic"]["delta2"]), dF,
                        cfg["solver"])
        rows.append(dict(case="isotropic", dF=dF, param=np.nan, **out))
    # spike along signal
    for c in sc["spike_signal"]["c"]:
        spec = RA.Spectrum.spike_signal(sc["spike_signal"]["delta2"], c, frac=1e-4)
        for dF in dFs:
            out = solve_one(p, spec, dF, cfg["solver"])
            rows.append(dict(case="spike_signal", dF=dF, param=c, **out))
    # spike orthogonal (weak / O(1/N) effect; kept for completeness)
    for c in sc["spike_orthogonal"]["c"]:
        # orthogonal spike: eigenvalue Delta^2+c in a zero-signal direction
        spec = RA.Spectrum(np.array([sc["spike_orthogonal"]["delta2"] + c,
                                     sc["spike_orthogonal"]["delta2"]]),
                           np.array([1e-4, 1.0 - 1e-4]),
                           np.array([0.0, 1.0]))
        for dF in dFs:
            out = solve_one(p, spec, dF, cfg["solver"])
            rows.append(dict(case="spike_orthogonal", dF=dF, param=c, **out))
    # two-scale (trace-matched to isotropic delta2)
    ts = sc["two_scale"]
    spec = RA.Spectrum.two_scale(ts["delta2_lo"], ts["delta2_hi"], ts["frac_hi"],
                                 signal_frac_hi=ts["frac_hi"])
    for dF in dFs:
        out = solve_one(p, spec, dF, cfg["solver"])
        rows.append(dict(case="two_scale", dF=dF, param=np.nan, **out))

    out_dir = data_out_dir(cfg)
    path = os.path.join(out_dir, "special_cases.csv")
    cols = ["case", "dF", "param", "status", "residual", "iterations",
            "M", "Q", "q", "R", "r", "rho", "rho_tilde", "accuracy",
            "Dminus2", "Dplus2"]
    write_csv(path, cols, rows)
    print(f"[E8] wrote {path} ({len(rows)} rows)")


def run_spectral_scan(cfg, p):
    dFs = cfg["dF_grid"]
    ss = cfg["spectral_scan"]
    rows = []
    # trace vs spectrum: power-law spectra at fixed trace
    for gamma in ss["powerlaw_gamma"]:
        spec = RA.Spectrum.powerlaw(ss["trace_fixed_delta2"], gamma, n=800)
        for dF in dFs:
            out = solve_one(p, spec, dF, cfg["solver"])
            rows.append(dict(family="powerlaw", key=gamma, dF=dF, **out))
    # signal-eigenbasis angle: two-scale, vary signal energy on high-noise block
    ts = cfg["special_cases"]["two_scale"]
    for sfrac in ss["signal_angle_frac"]:
        spec = RA.Spectrum.two_scale(ts["delta2_lo"], ts["delta2_hi"], ts["frac_hi"],
                                     signal_frac_hi=sfrac)
        for dF in dFs:
            out = solve_one(p, spec, dF, cfg["solver"])
            rows.append(dict(family="signal_angle", key=sfrac, dF=dF, **out))

    out_dir = data_out_dir(cfg)
    path = os.path.join(out_dir, "spectral_scan.csv")
    cols = ["family", "key", "dF", "status", "residual", "iterations",
            "M", "Q", "q", "R", "r", "rho", "rho_tilde", "accuracy",
            "Dminus2", "Dplus2"]
    write_csv(path, cols, rows)
    print(f"[E8] wrote {path} ({len(rows)} rows)")


def run_gauss_fgsm(cfg, p):
    gf = cfg["gauss_fgsm"]
    dF = 2.0
    rows = []
    # representative spectra: isotropic + powerlaw(gamma=1) + spike_signal(c=1)
    specs = {
        "isotropic": RA.Spectrum.isotropic(0.36),
        "powerlaw_g1": RA.Spectrum.powerlaw(0.36, 1.0, n=800),
        "spike_signal_c1": RA.Spectrum.spike_signal(0.36, 1.0, frac=1e-4),
    }
    for name, spec in specs.items():
        out = solve_one(p, spec, dF, cfg["solver"])
        if out["status"] != "converged":
            print(f"[E8] gauss_fgsm {name} failed: {out['status']}")
            continue
        M, Q, R = out["M"], out["Q"], out["R"]
        for sigma in gf["sigma_grid"]:
            accg = RA.gaussian_accuracy(M, Q, R, p.m, sigma)
            rows.append(dict(case=name, attack="gaussian", budget=sigma,
                             M=M, Q=Q, R=R, accuracy=accg))
        for eps in gf["eps_grid"]:
            accf = RA.fgsm_accuracy(M, Q, R, p.m, eps)
            rows.append(dict(case=name, attack="fgsm", budget=eps,
                             M=M, Q=Q, R=R, accuracy=accf))

    out_dir = data_out_dir(cfg)
    path = os.path.join(out_dir, "gauss_fgsm.csv")
    cols = ["case", "attack", "budget", "M", "Q", "R", "accuracy"]
    write_csv(path, cols, rows)
    print(f"[E8] wrote {path} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    p = make_params(cfg)
    run_special_cases(cfg, p)
    run_spectral_scan(cfg, p)
    run_gauss_fgsm(cfg, p)


if __name__ == "__main__":
    main()
