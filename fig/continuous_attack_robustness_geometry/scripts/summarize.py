#!/usr/bin/env python3
"""Aggregate raw per-model sweeps into summary (mean/sd/sem/n over 10 repeats).

Gaussian:  120 raw files -> arrays indexed [alpha, Delta, N, dF, strength] for
           empirical (fgsm/gauss) and conditional-analytic (fgsm/gauss), plus a
           figure-B normalised t-scan [alpha, margin, t].
Image:     600 raw files -> arrays indexed [dataset, dF, condition, strength].
RS layer:  read from data/theory/gaussian_rs_lines.npz (single theory curve).

sd is sample std over the 10 training repeats (ddof=1); sem = sd/sqrt(n).
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, out_path, load_config

RAW_G = out_path("data", "raw", "gaussian")
RAW_I = out_path("data", "raw", "image")
SUM = out_path("data", "summary")
TH = out_path("data", "theory", "gaussian_rs_lines.npz")

GAUSS_F_METRICS = ("Acc", "Dplus2", "Dminus2", "gap", "mu", "nu", "signed_field",
                   "signed_embedding")
GAUSS_E_F_METRICS = ("Acc", "Dplus2", "Dminus2", "gap", "signed_embedding",
                     "signed_field", "mu_plus", "mu_minus", "field_plus",
                     "field_minus", "field_var")
GAUSS_E_G_METRICS = ("Acc", "Dplus2", "Dminus2", "gap", "signed_embedding",
                     "signed_field", "field_var")


def _mean_sd(vals, axis=0):
    vals = np.asarray(vals, dtype=np.float64)
    n = vals.shape[axis]
    mean = vals.mean(axis=axis)
    sd = vals.std(axis=axis, ddof=1) if n > 1 else np.zeros_like(mean)
    sem = sd / np.sqrt(n) if n > 1 else np.zeros_like(mean)
    return mean, sd, sem, n


def gaussian_summary(cfg):
    g = cfg["gaussian"]
    alphas = g["alphas"]; deltas = g["deltas"]; Ns = g["Ns"]
    repeats = g["repeats"]; margins = g["margins"]
    na, nd, nn, nr = len(alphas), len(deltas), len(Ns), len(repeats)
    nf = len(margins)
    # discover grid lengths from first file
    f0 = np.load(os.path.join(RAW_G, f"a{alphas[0]}_D{deltas[0]}_N{Ns[0]}_r0.npz"),
                 allow_pickle=False)
    ne = len(f0["eps"]); ns = len(f0["sigma"])

    # accumulate (repeat, alpha, Delta, N, dF, strength)
    acc = {m: np.full((nr, na, nd, nn, nf, ne), np.nan) for m in GAUSS_E_F_METRICS}
    acc_g = {m: np.full((nr, na, nd, nn, nf, ns), np.nan) for m in GAUSS_E_G_METRICS}
    ana = {m: np.full((nr, na, nd, nn, nf, ne), np.nan) for m in
           ("Acc", "mu", "nu", "Dplus2", "Dminus2", "gap", "signed_field")}
    ana_g = {m: np.full((nr, na, nd, nn, nf, ns), np.nan) for m in
             ("Acc", "mu", "nu", "Dplus2", "Dminus2", "gap", "signed_field")}
    order = {m: np.full((nr, na, nd, nn, nf), np.nan) for m in
             ("M", "Q", "R1", "eps_c", "clean_Acc", "clean_Dplus2", "clean_Dminus2")}

    ai = {a: i for i, a in enumerate(alphas)}
    di = {d: i for i, d in enumerate(deltas)}
    ni = {N: i for i, N in enumerate(Ns)}
    ri = {r: i for i, r in enumerate(repeats)}

    for a in alphas:
        for d in deltas:
            for N in Ns:
                for r in repeats:
                    fp = os.path.join(RAW_G, f"a{a}_D{d}_N{N}_r{r}.npz")
                    z = np.load(fp, allow_pickle=False)
                    i, j, k, l = ai[a], di[d], ni[N], ri[r]
                    for m in GAUSS_E_F_METRICS:
                        acc[m][l, i, j, k] = z[f"fgsm_emp_{m}"]
                    for m in GAUSS_E_G_METRICS:
                        acc_g[m][l, i, j, k] = z[f"gauss_emp_{m}"]
                    for m in ana:
                        ana[m][l, i, j, k] = z[f"fgsm_ana_{m}"]
                    for m in ana_g:
                        ana_g[m][l, i, j, k] = z[f"gauss_ana_{m}"]
                    for m in order:
                        order[m][l, i, j, k] = z[m]

    # K=20 noise escalation (7.3): override the Gaussian-noise empirical curves
    # for the triggered combos with the K=20 mean (K=5 base kept separately).
    K20_DIR = out_path("data", "raw", "gaussian_K20")
    n_k20 = 0
    for a in alphas:
        for d in deltas:
            for N in Ns:
                for r in repeats:
                    kp = os.path.join(K20_DIR, f"a{a}_D{d}_N{N}_r{r}.npz")
                    if not os.path.exists(kp):
                        continue
                    zk = np.load(kp, allow_pickle=False)
                    i, j, k, l = ai[a], di[d], ni[N], ri[r]
                    for m, kk in (("Acc", "acc"), ("Dplus2", "Dplus2"),
                                   ("Dminus2", "Dminus2"), ("gap", "gap")):
                        acc_g[m][l, i, j, k] = zk[kk]
                    n_k20 += 1
    if n_k20:
        print(f"[summarize] K20 escalation applied to {n_k20} combos", flush=True)

    out = dict(alphas=np.array(alphas), deltas=np.array(deltas), Ns=np.array(Ns),
               dF=np.array(margins), eps=f0["eps"], sigma=f0["sigma"],
               repeats=np.array(repeats))
    for name, arr in (("fgsm_emp", acc), ("gauss_emp", acc_g)):
        for m, a in arr.items():
            mean, sd, sem, n = _mean_sd(a, axis=0)
            out[f"{name}_{m}_mean"] = mean
            out[f"{name}_{m}_sd"] = sd
            out[f"{name}_{m}_sem"] = sem
    for name, arr in (("fgsm_ana", ana), ("gauss_ana", ana_g)):
        for m, a in arr.items():
            mean, sd, sem, n = _mean_sd(a, axis=0)
            out[f"{name}_{m}_mean"] = mean
            out[f"{name}_{m}_sd"] = sd
    for m, a in order.items():
        mean, sd, sem, n = _mean_sd(a, axis=0)
        out[f"order_{m}_mean"] = mean
        out[f"order_{m}_sd"] = sd

    # figure B
    fb_metrics = ("emp_Acc", "emp_mu", "emp_gap", "ana_Acc", "ana_mu", "ana_gap")
    figB_margins = g["figureB"]["margins"]
    nt = len(f0["figB_t"]) if "figB_t" in f0.files else None
    if nt is None:
        nt = 41
    fb = {m: np.full((nr, na, len(figB_margins), nt), np.nan) for m in fb_metrics}
    fb_app = np.zeros((nr, na, len(figB_margins)), dtype=bool)
    for a in alphas:
        for r in repeats:
            fp = os.path.join(RAW_G, f"a{a}_D{g['figureB']['Delta']}_N{g['figureB']['N']}_r{r}.npz")
            z = np.load(fp, allow_pickle=False)
            i, l = ai[a], ri[r]
            for m in fb_metrics:
                fb[m][l, i] = z[f"figB_{m}"]
            fb_app[l, i] = z["figB_applicable"]
    out["figB_t"] = f0["figB_t"] if "figB_t" in f0.files else np.arange(0, 2.01, 0.05)
    out["figB_margins"] = np.array(figB_margins)
    for m in fb_metrics:
        mean, sd, sem, n = _mean_sd(fb[m], axis=0)
        out[f"figB_{m}_mean"] = mean
        out[f"figB_{m}_sd"] = sd
    out["figB_applicable"] = fb_app.astype(np.float64).mean(axis=0)  # fraction over repeats

    np.savez_compressed(os.path.join(SUM, "gaussian_summary.npz"), **out)
    # CSV of order parameters + clean
    cols = ["alpha", "Delta", "N", "dF", "M_mean", "M_sd", "Q_mean", "Q_sd",
            "R1_mean", "R1_sd", "eps_c_mean", "eps_c_sd",
            "clean_Acc_mean", "clean_Acc_sd"]
    with open(os.path.join(SUM, "gaussian_order.csv"), "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(cols)
        for i, a in enumerate(alphas):
            for j, d in enumerate(deltas):
                for k, N in enumerate(Ns):
                    for f, dF in enumerate(margins):
                        row = [a, d, N, dF]
                        for m in ("M", "Q", "R1", "eps_c", "clean_Acc"):
                            row += [float(out[f"order_{m}_mean"][i, j, k, f]),
                                    float(out[f"order_{m}_sd"][i, j, k, f])]
                        wr.writerow(row)
    print("[summarize] wrote gaussian_summary.npz + gaussian_order.csv", flush=True)
    return out


def image_summary(cfg):
    datasets = cfg["image"]["datasets"]
    margins = cfg["image"]["margins"]
    repeats = cfg["image"]["repeats"]
    conditions = ["fgsm", "gaussian", "pgd"]
    nds, nf, nr, nc = len(datasets), len(margins), len(repeats), len(conditions)
    f0 = np.load(os.path.join(RAW_I, f"fgsm_{datasets[0]}_r0_m0.npz"), allow_pickle=False)
    nstr = len(f0["strengths"])
    metrics = ("acc", "Dplus2", "Dminus2", "margin_mean", "margin_p10",
               "margin_p50", "margin_p90")
    arrs = {m: np.full((nr, nds, nf, nc, nstr), np.nan) for m in metrics}
    arrs["gap"] = np.full((nr, nds, nf, nc, nstr), np.nan)
    diag = {m: np.full((nr, nds, nf, nc, nstr), np.nan) for m in
            ("linf", "l2", "clip_frac", "zero_grad_frac")}
    dsi = {d: i for i, d in enumerate(datasets)}
    ci = {c: i for i, c in enumerate(conditions)}

    for ds in datasets:
        for r in repeats:
            for f, dF in enumerate(margins):
                for c in conditions:
                    fp = os.path.join(RAW_I, f"{c}_{ds}_r{r}_m{f}.npz")
                    if not os.path.exists(fp):
                        continue
                    z = np.load(fp, allow_pickle=False)
                    for m in metrics:
                        arrs[m][r, dsi[ds], f, ci[c]] = z[m]
                    arrs["gap"][r, dsi[ds], f, ci[c]] = z["Dminus2"] - z["Dplus2"]
                    for m in diag:
                        if m in z.files:
                            diag[m][r, dsi[ds], f, ci[c]] = z[m]

    out = dict(datasets=np.array(datasets), dF=np.array(margins),
               conditions=np.array(conditions), strengths=f0["strengths"])
    # acc / distances / gap get a _mean/_sd suffix; the margin metrics already
    # carry their own names, so their across-repeat mean/sd use _sd/_sem suffix
    for m in ("acc", "Dplus2", "Dminus2", "gap"):
        mean, sd, sem, n = _mean_sd(arrs[m], axis=0)
        out[f"{m}_mean"] = mean
        out[f"{m}_sd"] = sd
        out[f"{m}_sem"] = sem
    for m in ("margin_mean", "margin_p10", "margin_p50", "margin_p90"):
        mean, sd, sem, n = _mean_sd(arrs[m], axis=0)
        out[m] = mean
        out[f"{m}_sd"] = sd
    for m in diag:
        mean, sd, sem, n = _mean_sd(np.nan_to_num(diag[m], nan=0.0), axis=0)
        out[f"{m}_mean"] = mean
        out[f"{m}_sd"] = sd
    # record the actual adopted PGD protocol per dataset (from raw meta, so the
    # figure label matches the escalation outcome; default 40/5 if pgd absent)
    pgd_steps = np.zeros(nds, dtype=int); pgd_restarts = np.zeros(nds, dtype=int)
    for i, ds in enumerate(datasets):
        fp = os.path.join(RAW_I, f"pgd_{ds}_r0_m0.npz")
        if os.path.exists(fp):
            z = np.load(fp, allow_pickle=False)
            meta = json.loads(z["meta"].item())
            pgd_steps[i] = int(meta["steps"]); pgd_restarts[i] = int(meta["restarts"])
        else:
            pgd_steps[i] = int(cfg["image"]["pgd"]["steps"])
            pgd_restarts[i] = int(cfg["image"]["pgd"]["restarts"])
    out["pgd_steps"] = pgd_steps
    out["pgd_restarts"] = pgd_restarts
    # 7.2 resolution escalation: FGSM combined grid (base + midpoints) per dataset.
    # Gaussian had no triggered jumps; PGD is handled after its scan.  Store the
    # combined FGSM grid per dataset (NaN-padded to the max length) so figures can
    # plot the refined FGSM curve without spurious gaps for non-triggered points.
    RES_DIR = out_path("data", "raw", "image", "resolution")
    fgsm_strengths = []
    for ds in datasets:
        rf = os.path.join(RES_DIR, f"fgsm_{ds}_r0_m0.npz")
        if os.path.exists(rf):
            zr = np.load(rf, allow_pickle=False)
            combined = np.sort(np.unique(np.concatenate([f0["strengths"], zr["strengths"]])))
        else:
            combined = f0["strengths"].astype(np.float64)
        fgsm_strengths.append(combined)
    max_nf = max(len(c) for c in fgsm_strengths)
    FS = np.full((nds, max_nf), np.nan)
    for i, c in enumerate(fgsm_strengths):
        FS[i, :len(c)] = c
    out["fgsm_strengths"] = FS
    out["fgsm_nstrengths"] = np.array([len(c) for c in fgsm_strengths], dtype=np.int64)
    fmetrics = ("acc", "Dplus2", "Dminus2", "gap", "margin_mean",
                "margin_p10", "margin_p50", "margin_p90")
    for metric in fmetrics:
        arr = np.full((nds, nf, max_nf), np.nan)
        sd_arr = np.full((nds, nf, max_nf), np.nan)
        for i, ds in enumerate(datasets):
            n = len(fgsm_strengths[i])
            per_rep = np.full((nr, nf, n), np.nan)
            for r in repeats:
                for f in range(nf):
                    bz = np.load(os.path.join(RAW_I, f"fgsm_{ds}_r{r}_m{f}.npz"), allow_pickle=False)
                    bs = bz["strengths"].astype(np.float64)
                    bv = (bz["Dminus2"] - bz["Dplus2"]) if metric == "gap" else bz[metric]
                    rf = os.path.join(RES_DIR, f"fgsm_{ds}_r{r}_m{f}.npz")
                    if os.path.exists(rf):
                        rz = np.load(rf, allow_pickle=False)
                        rs = rz["strengths"].astype(np.float64)
                        rv = (rz["Dminus2"] - rz["Dplus2"]) if metric == "gap" else rz[metric]
                        s = np.concatenate([bs, rs]); v = np.concatenate([bv, rv])
                        o = np.argsort(s); s = s[o]; v = v[o]
                    else:
                        s = bs; v = bv
                    per_rep[r, f, :len(s)] = v
            mean, sd, _sem, _n = _mean_sd(per_rep, axis=0)
            arr[i, :, :n] = mean
            sd_arr[i, :, :n] = sd
        out[f"fgsm_{metric}_mean"] = arr
        out[f"fgsm_{metric}_sd"] = sd_arr
    np.savez_compressed(os.path.join(SUM, "image_summary.npz"), **out)

    # CSV of image summary
    cols = ["dataset", "condition", "dF", "strength",
            "acc_mean", "acc_sd", "Dplus2_mean", "Dplus2_sd",
            "Dminus2_mean", "Dminus2_sd", "gap_mean", "gap_sd",
            "margin_mean", "margin_p10", "margin_p50", "margin_p90"]
    with open(os.path.join(SUM, "image_summary.csv"), "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(cols)
        for i, ds in enumerate(datasets):
            for k, c in enumerate(conditions):
                for f, dF in enumerate(margins):
                    for s in range(nstr):
                        row = [ds, c, dF, float(f0["strengths"][s])]
                        row += [float(out["acc_mean"][i, f, k, s]),
                                float(out["acc_sd"][i, f, k, s]),
                                float(out["Dplus2_mean"][i, f, k, s]),
                                float(out["Dplus2_sd"][i, f, k, s]),
                                float(out["Dminus2_mean"][i, f, k, s]),
                                float(out["Dminus2_sd"][i, f, k, s]),
                                float(out["gap_mean"][i, f, k, s]),
                                float(out["gap_sd"][i, f, k, s]),
                                float(out["margin_mean"][i, f, k, s]),
                                float(out["margin_p10"][i, f, k, s]),
                                float(out["margin_p50"][i, f, k, s]),
                                float(out["margin_p90"][i, f, k, s])]
                        wr.writerow(row)
    print("[summarize] wrote image_summary.npz + image_summary.csv", flush=True)
    return out


def main():
    cfg = load_config()
    gaussian_summary(cfg)
    image_summary(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
