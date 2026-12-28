#!/usr/bin/env python3
"""E6 summariser: aggregate (subset, repeat) run files into tables.

Reads  data/processed/E6_multiclass_geometry/<tag>/*.npz   (written by e6_subset_experiment.py)
       fig/mnist_fashionmnist_robustness_geometry/data/summary/summary.csv  (K=10, read-only reuse)
Writes data/processed/E6_multiclass_geometry/<tag>/summary.csv
       data/processed/E6_multiclass_geometry/<tag>/predictions.csv
       data/processed/E6_multiclass_geometry/<tag>/meta.json

Pre-registered definitions (README.md Sec. 6, config.json "criteria"):
  plateau      = mean clean accuracy over dF in {0, 1};
  dF*          = first grid point with dF >= 1.5 where clean acc <= plateau - 0.05
                 and all later grid points stay <= plateau - 0.05  ("no breakdown" if never);
  FGSM window  = margins whose mean FGSM accuracy is within 1 sd of the maximum;
  merge event  = mmin < 0.25 (class centres within Euclidean distance 0.5);
  hinge cross  = first margin whose mean hinge-active fraction >= 0.5.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
PR_ROOT = os.path.abspath(os.path.join(PKG, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(PR_ROOT, ".."))

with open(os.path.join(PKG, "config", "config.json")) as _fh:
    CFG = json.load(_fh)

DATA_ROOT = os.environ.get("E6_DATA_ROOT") or os.path.join(PR_ROOT, "data", "processed", "E6_multiclass_geometry")


def bK(K):
    return 2.0 * K / (K - 1)


def load_runs(run_dir):
    files = sorted(glob.glob(os.path.join(run_dir, "MNIST_*_r*.npz")))
    runs = [np.load(f, allow_pickle=True) for f in files]
    return runs


def breakdown_margin(acc, margins, criteria):
    plateau = float(np.mean([acc[int(np.argmin(np.abs(margins - p)))] for p in criteria["H2_plateau_margins"]]))
    thr = plateau - criteria["H2_breakdown_drop"]
    idx = np.where((margins >= criteria["H2_min_margin_for_breakdown"]) & (acc <= thr))[0]
    if len(idx) == 0:
        return np.nan
    first = int(idx[0])
    if np.all(acc[first:] <= thr):
        return float(margins[first])
    # allow one later non-triggering point; scan for the last contiguous run
    for j in idx:
        if np.all(acc[j:] <= thr):
            return float(margins[j])
    return np.nan


def aggregate_subset(runs, subset_id):
    K = int(runs[0]["K"])
    margins = runs[0]["dF"]
    n = len(runs)
    b = bK(K)

    def stack(key):
        return np.stack([r[key] for r in runs])          # (n_repeats, n_margin[, ...])

    out = []
    for j, dF in enumerate(margins):
        row = {"dataset": "MNIST", "subset_id": subset_id, "K": K,
               "subset_label": CFG["subsets"]["MNIST"][subset_id]["label"],
               "classes": " ".join(str(c) for c in runs[0]["classes"]),
               "dF": float(dF), "bK": b, "dF_over_bK": float(dF) / b,
               "n_repeats": n}
        for key, col in [
            ("Acc_clean", "Acc_clean"), ("Acc_gaussian", "Acc_gaussian"), ("Acc_fgsm", "Acc_fgsm"),
            ("Dminus2_clean", "Dminus2_clean"), ("Dplus2_clean", "Dplus2_clean"),
            ("Dminus2_gaussian", "Dminus2_gaussian"), ("Dplus2_fgsm", "Dplus2_fgsm"),
            ("mu2_clean", "mu2_clean"), ("mmin_clean", "mmin_clean"),
            ("hinge_active_clean", "hinge_active_clean"), ("train_loss_final", "train_loss_final"),
        ]:
            v = stack(key)[:, j].astype(float)
            row[col + "_mean"] = float(np.mean(v))
            row[col + "_sd"] = float(np.std(v, ddof=1)) if n > 1 else np.nan
        row["Dm2_over_bK_mean"] = row["Dminus2_clean_mean"] / b
        row["Dm2_over_bK_sd"] = row["Dminus2_clean_sd"] / b
        row["merge_frac"] = float(np.mean(stack("mmin_clean")[:, j] < CFG["diagnostics"]["merge_mmin_threshold"]))
        row["hinge_active_frac"] = float(np.mean(stack("hinge_active_clean")[:, j] >= 0.5))
        out.append(row)

    # per-repeat derived quantities
    df = pd.DataFrame(out)
    crit = CFG["criteria"]
    df_stars = []
    for r in runs:
        df_stars.append(breakdown_margin(np.asarray(r["Acc_clean"], dtype=float), margins, crit))
    df_stars = np.array(df_stars, dtype=float)
    df["dF_star"] = np.nanmean(df_stars) if np.isfinite(df_stars).any() else np.nan
    df["dF_star_sd"] = np.nanstd(df_stars, ddof=1) if np.isfinite(df_stars).any() and n > 1 else np.nan
    df["dF_star_no_breakdown_frac"] = float(np.mean(~np.isfinite(df_stars)))

    # FGSM window (on mean curve)
    acc_f = df["Acc_fgsm_mean"].values
    sd_f = df["Acc_fgsm_sd"].values
    jmax = int(np.argmax(acc_f))
    win = df["dF"].values[acc_f >= acc_f[jmax] - sd_f[jmax]]
    df["fgsm_argmax"] = float(df["dF"].values[jmax])
    df["fgsm_window"] = " ".join(f"{w:g}" for w in win)

    # hinge crossing
    ha = df["hinge_active_clean_mean"].values
    cross = df["dF"].values[ha >= 0.5]
    df["hinge_cross"] = float(cross[0]) if len(cross) else np.nan
    return df


def k10_row():
    """Reuse the original K=10 MNIST summary (read-only)."""
    src = os.path.join(REPO_ROOT, CFG["reuse_k10_summary"])
    if not os.path.exists(src):
        print(f"[warn] K=10 reuse file missing: {src}", file=sys.stderr)
        return pd.DataFrame()
    orig = pd.read_csv(src)
    orig = orig[orig["dataset"] == "MNIST"].copy()
    K = 10
    rows = []
    for _, r in orig.iterrows():
        rows.append({
            "dataset": "MNIST", "subset_id": "K10", "K": K, "subset_label": "full",
            "classes": " ".join(str(c) for c in range(10)),
            "dF": float(r["dF"]), "bK": bK(K), "dF_over_bK": float(r["dF"]) / bK(K),
            "n_repeats": int(r["n"]),
            "Acc_clean_mean": float(r["Acc_clean_mean"]), "Acc_clean_sd": float(r["Acc_clean_sd"]),
            "Acc_gaussian_mean": float(r["Acc_gaussian_mean"]), "Acc_gaussian_sd": float(r["Acc_gaussian_sd"]),
            "Acc_fgsm_mean": float(r["Acc_fgsm_mean"]), "Acc_fgsm_sd": float(r["Acc_fgsm_sd"]),
            "Dminus2_clean_mean": float(r["Dminus2_clean_mean"]), "Dminus2_clean_sd": float(r["Dminus2_clean_sd"]),
            "Dplus2_clean_mean": float(r["Dplus2_clean_mean"]), "Dplus2_clean_sd": float(r["Dplus2_clean_sd"]),
            "Dminus2_gaussian_mean": float(r["Dminus2_gaussian_mean"]), "Dminus2_gaussian_sd": float(r["Dminus2_gaussian_sd"]),
            "Dplus2_fgsm_mean": float(r["Dplus2_fgsm_mean"]), "Dplus2_fgsm_sd": float(r["Dplus2_fgsm_sd"]),
            "Dm2_over_bK_mean": float(r["Dminus2_clean_mean"]) / bK(K),
            "Dm2_over_bK_sd": float(r["Dminus2_clean_sd"]) / bK(K),
            "train_loss_final_mean": float(r.get("train_loss_final_mean", np.nan)),
            "train_loss_final_sd": np.nan,
            "mu2_clean_mean": np.nan, "mu2_clean_sd": np.nan,
            "mmin_clean_mean": np.nan, "mmin_clean_sd": np.nan,
            "merge_frac": np.nan, "hinge_active_frac": np.nan,
            "hinge_active_clean_mean": np.nan, "hinge_active_clean_sd": np.nan,
            "hinge_cross": np.nan,
            "fgsm_argmax": np.nan, "fgsm_window": "",
            "dF_star": np.nan, "dF_star_sd": np.nan, "dF_star_no_breakdown_frac": np.nan,
        })
    df = pd.DataFrame(rows)
    # dF* / FGSM window computed from the reused mean curve (10 seeds)
    crit = CFG["criteria"]
    df["dF_star"] = breakdown_margin(df["Acc_clean_mean"].values, df["dF"].values, crit)
    jmax = int(np.argmax(df["Acc_fgsm_mean"].values))
    acc_f, sd_f = df["Acc_fgsm_mean"].values, df["Acc_fgsm_sd"].values
    win = df["dF"].values[acc_f >= acc_f[jmax] - sd_f[jmax]]
    df["fgsm_argmax"] = float(df["dF"].values[jmax])
    df["fgsm_window"] = " ".join(f"{w:g}" for w in win)
    return df


def predictions_table(summary):
    """Predicted values (config) vs observed values (summary)."""
    rows = []
    for K in (2, 3, 5, 10):
        pred = CFG["predictions"][f"K{K}"]
        sub = summary[summary["K"] == K]
        for sid, g in sub.groupby("subset_id"):
            rows.append({
                "K": K, "bK_pred": pred["bK"], "subset_id": sid,
                "dF_star_pred": pred["dF_star"], "dF_star_obs": float(g["dF_star"].iloc[0]),
                "dF_star_sd": float(g["dF_star_sd"].iloc[0]) if "dF_star_sd" in g else np.nan,
                "fgsm_window_pred": " ".join(f"{w:g}" for w in pred["fgsm_window"]),
                "fgsm_argmax_obs": float(g["fgsm_argmax"].iloc[0]),
                "fgsm_window_obs": str(g["fgsm_window"].iloc[0]),
                "hinge_cross_pred": pred["hinge_cross"],
                "hinge_cross_obs": float(g["hinge_cross"].iloc[0]) if pd.notna(g["hinge_cross"].iloc[0]) else np.nan,
                "Dm2_over_bK_mean": float(g["Dm2_over_bK_mean"].mean()),
                "Dm2_over_bK_min": float(g["Dm2_over_bK_mean"].min()),
            })
    return pd.DataFrame(rows)


def main():
    run_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA_ROOT, "2026-11-18_main")
    print(f"[input] {run_dir}")
    runs = load_runs(run_dir)
    print(f"[runs] {len(runs)} run files")
    if not runs:
        print("[error] no run files", file=sys.stderr)
        return 1
    subset_ids = sorted({str(r["subset_id"]) for r in runs})
    frames = []
    for sid in subset_ids:
        sub = [r for r in runs if str(r["subset_id"]) == sid]
        frames.append(aggregate_subset(sub, sid))
    summary = pd.concat(frames, ignore_index=True)
    k10 = k10_row()
    if len(k10):
        # merge the K=10 diagnostics recomputed from the stored encoder weights
        k10d = os.path.join(run_dir, "k10_hinge.csv")
        if os.path.exists(k10d):
            d10 = pd.read_csv(k10d)
            for _, r in d10.iterrows():
                mask = np.isclose(k10["dF"], r["dF"])
                if not mask.any():
                    continue
                k10.loc[mask, "hinge_active_clean_mean"] = r["hinge_active_mean"]
                k10.loc[mask, "hinge_active_clean_sd"] = r["hinge_active_sd"]
                k10.loc[mask, "hinge_active_frac"] = 1.0 if r["hinge_active_mean"] >= 0.5 else 0.0
                k10.loc[mask, "mu2_clean_mean"] = r["mu2_mean"]
                k10.loc[mask, "mmin_clean_mean"] = r["mmin_mean"]
                k10.loc[mask, "merge_frac"] = 1.0 if r["mmin_mean"] < CFG["diagnostics"]["merge_mmin_threshold"] else 0.0
            cross = k10.loc[k10["hinge_active_clean_mean"] >= 0.5, "dF"]
            if len(cross):
                k10["hinge_cross"] = float(cross.iloc[0])
            else:
                k10["hinge_cross"] = np.nan
        summary = pd.concat([summary, k10], ignore_index=True)
    out_dir = run_dir
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    preds = predictions_table(summary)
    preds.to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
    meta = {
        "run_dir": os.path.relpath(run_dir, REPO_ROOT),
        "n_run_files": len(runs),
        "subsets": subset_ids,
        "criteria": CFG["criteria"],
        "diagnostics": CFG["diagnostics"],
        "k10_reuse": CFG["reuse_k10_summary"],
        "note": "dF* and FGSM windows follow the pre-registered definitions in README.md Sec. 6",
        "generated_by": "code/E6_multiclass_geometry/scripts/e6_summarize.py",
    }
    # margins per subset from the files
    margins = {}
    for sid in subset_ids:
        sub = [r for r in runs if str(r["subset_id"]) == sid]
        margins[sid] = [float(v) for v in sub[0]["dF"]]
    meta["margins_per_subset"] = margins
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[write] {os.path.join(out_dir, 'summary.csv')}")
    print(f"[write] {os.path.join(out_dir, 'predictions.csv')}")
    print(preds.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
