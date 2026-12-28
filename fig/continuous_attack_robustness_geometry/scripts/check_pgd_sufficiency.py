#!/usr/bin/env python3
"""PGD sufficiency audit (PLAN.md Sec. 7.1) — progressive escalation.

Fixed audit points: 2 datasets x 3 repeats {0,1,2} x 3 margins {0,2,4.5} x
eps {0.1,0.2,0.3} = 54 points, each on a 1000-image subset (first 100 images
per class by official test order).  At every point run the base 40-step/5-restart
PGD and the enhanced 100/10 (step eps/25); the enhanced candidate pool contains
the base pool so its accuracy is <= base.  If any point of a dataset drops > 0.01
to 100/10, that dataset escalates to 200/20 (step eps/50), then a final 400/20
(step eps/100) fixed-point check.  Levels beyond the first comparison are only
computed when an escalation is actually triggered (avoiding redundant compute).

Saves data/diagnostics/pgd_sufficiency.json (resumable).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, out_path, derive_seed, load_config, atomic_write_json
import image_core as ic
import image_attack as ia

REPO = os.path.realpath(os.path.join(ROOT, "..", ".."))
IMAGE_RUNS = os.path.join(REPO, "fig", "mnist_fashionmnist_robustness_geometry", "data", "runs")
DATASETS_DIR = os.path.join(REPO, "fig", "mnist_fashionmnist_robustness_geometry", "data", "datasets")
OUT_JSON = out_path("data", "diagnostics", "pgd_sufficiency.json")

THRESH = 0.01
LEVELS = {"40/5": (40, 5, 10.0), "100/10": (100, 10, 25.0),
          "200/20": (200, 20, 50.0), "400/20": (400, 20, 100.0)}


def subset_indices(test_y, per_class=100):
    idx = []
    for c in range(10):
        idx.append(np.where(test_y.numpy() == c)[0][:per_class])
    return np.sort(np.concatenate(idx))


def run_level_correct(enc, clf, x, y, eps, steps, restarts, step_div, cfg, dataset, repeat, margin_idx):
    """Return per-sample correctness bool array for one PGD level."""
    n = x.shape[0]
    device = x.device
    step_size = eps / step_div
    gens = [torch.Generator().manual_seed(
        derive_seed(cfg["image"]["seed_base"], "pgd_randinit", dataset=dataset,
                    repeat=repeat, restart=r))
        for r in range(restarts)]
    best_logits = torch.empty(n, 10)
    for i in range(0, n, 512):
        xb = x[i:i + 512].to(device); yb = y[i:i + 512].to(device)
        res = ia.pgd_batch(enc, clf, xb, yb, eps, steps, restarts, step_size, gens)
        best_logits[i:i + 512] = res["best_logits"].cpu()
    return (best_logits.argmax(1) == y).numpy().astype(bool)


def load_model_for(dataset, repeat, margin, device):
    fi = load_config()["image"]["margins"].index(margin)
    enc, clf = ic.load_model(IMAGE_RUNS, dataset, repeat, fi, device)
    enc.eval(); clf.eval()
    return enc, clf


def main():
    cfg = load_config()
    torch.set_num_threads(int(cfg["environment"]["torch_threads"]))
    device = torch.device("cpu")
    s = cfg["pgd_sufficiency"]
    result = {"threshold": THRESH, "points": {}, "decisions": {}, "phase": "base"}
    if os.path.exists(OUT_JSON):
        result = json.load(open(OUT_JSON))

    t0 = time.time()
    # Phase 1: base 40/5 and enhanced 100/10 for every point (resumable).
    for ds in s["datasets"]:
        _tx, _ty, test_x, test_y = ic.load_dataset(DATASETS_DIR, ds)
        sub_idx = subset_indices(test_y, s["samples_per_class"])
        xs = test_x[sub_idx]; ys = test_y[sub_idx]
        for r in s["repeats"]:
            for m in s["margins"]:
                enc, clf = load_model_for(ds, r, m, device)
                for eps in s["epsilons"]:
                    key = f"{ds}|{r}|{m}|{eps}"
                    pt = result["points"].setdefault(key, dict(
                        dataset=ds, repeat=r, margin=m, eps=eps))
                    if "100/10" in pt:
                        continue
                    c40 = run_level_correct(enc, clf, xs, ys, eps, 40, 5, 10.0, cfg, ds, r, m)
                    c100 = run_level_correct(enc, clf, xs, ys, eps, 100, 10, 25.0, cfg, ds, r, m)
                    a40 = float(c40.mean())
                    # enhanced pool contains base pool: cumulative correctness
                    a100 = float((c40 & c100).mean())
                    pt["40/5"] = a40; pt["100/10"] = a100
                    result["phase"] = "base"
                    print(f"[pgd_suf] {ds} r{r} dF={m} eps={eps}: 40/5={a40:.4f} "
                          f"100/10={a100:.4f} (drop={a40-a100:.4f})", flush=True)
                    atomic_write_json(OUT_JSON, result)

    # Phase 2: escalation decision (per dataset).
    decisions = {}
    for ds in s["datasets"]:
        pts = [p for k, p in result["points"].items() if p["dataset"] == ds]
        drop1 = max((p["40/5"] - p["100/10"] for p in pts), default=0.0)
        dec = dict(max_drop_100_10_vs_40_5=round(drop1, 5))
        if drop1 <= THRESH:
            dec["escalated"] = False
            dec["final_status"] = "PASS"
        else:
            dec["escalated"] = True
            # compute 200/20 (cumulative: base + 100/10 + 200/20) for the dataset's points
            for p in pts:
                if "200/20" in p:
                    continue
                enc, clf = load_model_for(ds, p["repeat"], p["margin"], device)
                x, y = sub_xy(ds)
                c40 = run_level_correct(enc, clf, x, y, p["eps"], 40, 5, 10.0, cfg, ds, p["repeat"], p["margin"])
                c100 = run_level_correct(enc, clf, x, y, p["eps"], 100, 10, 25.0, cfg, ds, p["repeat"], p["margin"])
                c200 = run_level_correct(enc, clf, x, y, p["eps"], 200, 20, 50.0, cfg, ds, p["repeat"], p["margin"])
                p["200/20"] = float((c40 & c100 & c200).mean())
                atomic_write_json(OUT_JSON, result)
            drop2 = max((p["100/10"] - p["200/20"] for p in pts), default=0.0)
            dec["max_drop_200_20_vs_100_10"] = round(drop2, 5)
            if drop2 <= THRESH:
                dec["final_status"] = "PASS"
            else:
                for p in pts:
                    if "400/20" in p:
                        continue
                    enc, clf = load_model_for(ds, p["repeat"], p["margin"], device)
                    x, y = sub_xy(ds)
                    c40 = run_level_correct(enc, clf, x, y, p["eps"], 40, 5, 10.0, cfg, ds, p["repeat"], p["margin"])
                    c100 = run_level_correct(enc, clf, x, y, p["eps"], 100, 10, 25.0, cfg, ds, p["repeat"], p["margin"])
                    c200 = run_level_correct(enc, clf, x, y, p["eps"], 200, 20, 50.0, cfg, ds, p["repeat"], p["margin"])
                    c400 = run_level_correct(enc, clf, x, y, p["eps"], 400, 20, 100.0, cfg, ds, p["repeat"], p["margin"])
                    p["400/20"] = float((c40 & c100 & c200 & c400).mean())
                    atomic_write_json(OUT_JSON, result)
                drop3 = max((p["200/20"] - p["400/20"] for p in pts), default=0.0)
                dec["max_drop_400_20_vs_200_20"] = round(drop3, 5)
                dec["final_status"] = "FAIL" if drop3 > THRESH else "PASS"
        decisions[ds] = dec
    result["decisions"] = decisions
    result["phase"] = "done"
    result["elapsed_s"] = round(time.time() - t0, 2)
    atomic_write_json(OUT_JSON, result)
    print("[pgd_sufficiency] decisions:", json.dumps(decisions), flush=True)
    return 0


# cached 1000-image subset (per dataset) for the escalation phase
_SUB = {}


def sub_xy(ds):
    if ds not in _SUB:
        _tx, _ty, test_x, test_y = ic.load_dataset(DATASETS_DIR, ds)
        idx = subset_indices(test_y, 100)
        _SUB[ds] = (test_x[idx], test_y[idx])
    return _SUB[ds]


if __name__ == "__main__":
    raise SystemExit(main())
