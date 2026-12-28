#!/usr/bin/env python3
"""Resolution escalation (PLAN.md Sec. 7.2) for the image FGSM grid.

If adjacent base-grid strengths show a model-mean accuracy jump > 0.10 for any
margin, insert the midpoint (union over margins, one round only, min interval
0.01) and evaluate FGSM at those midpoints for every margin and repeat of the
dataset.  Gaussian noise showed no such jumps; PGD is handled after its
(multi-day) scan.  The base grid is always kept.

Saves data/raw/image/resolution/fgsm_{dataset}_r{repeat}_m{margin}.npz and
data/diagnostics/resolution.json (resumable, atomic writes).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, out_path, load_config, atomic_write_json, atomic_write_bytes
import image_core as ic
import run_image as ri

REPO = os.path.realpath(os.path.join(ROOT, "..", ".."))
IMAGE_RUNS = os.path.join(REPO, "fig", "mnist_fashionmnist_robustness_geometry",
                          "data", "runs")
DATASETS_DIR = os.path.join(REPO, "fig", "mnist_fashionmnist_robustness_geometry",
                            "data", "datasets")
RAW_I = out_path("data", "raw", "image")
RES_DIR = out_path("data", "raw", "image", "resolution")
OUT_JSON = out_path("data", "diagnostics", "resolution.json")

THRESH = 0.10
MIN_INTERVAL = 0.01


def triggered_midpoints(cfg, base, mean_acc):
    """Intervals where ANY margin has |model-mean Acc jump| > THRESH; return midpoints."""
    diff = np.abs(np.diff(mean_acc, axis=1))  # [n_margin, n_strength-1]
    trig = np.where((diff > THRESH).any(axis=0))[0]
    mids = []
    for s in trig:
        m = round(((base[s] + base[s + 1]) / 2.0) / MIN_INTERVAL) * MIN_INTERVAL
        mids.append(round(float(m), 4))
    mids = sorted(set(m for m in mids if not np.isclose(base, m).any()))
    return [int(s) for s in trig], mids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=None,
                    help="torch thread count (default: config value)")
    args = ap.parse_args()
    cfg = load_config()
    torch.set_num_threads(args.threads if args.threads else int(cfg["environment"]["torch_threads"]))
    device = torch.device("cpu")
    base = np.arange(cfg["image"]["strength_grid"]["start"],
                     cfg["image"]["strength_grid"]["stop"] + 1e-12,
                     cfg["image"]["strength_grid"]["step"])
    datasets = cfg["image"]["datasets"]
    margins = cfg["image"]["margins"]
    repeats = cfg["image"]["repeats"]

    os.makedirs(RES_DIR, exist_ok=True)
    result = {"threshold": THRESH, "min_interval": MIN_INTERVAL,
              "datasets": {}, "phase": "running"}
    if os.path.exists(OUT_JSON):
        result = json.load(open(OUT_JSON))

    for ds in datasets:
        # 1. model-mean Acc over repeats: [margin, strength]
        rows = []
        for f, dF in enumerate(margins):
            accs = []
            for r in repeats:
                fp = os.path.join(RAW_I, f"fgsm_{ds}_r{r}_m{f}.npz")
                z = np.load(fp, allow_pickle=False)
                accs.append(z["acc"].astype(np.float64))
            rows.append(np.mean(accs, axis=0))
        mean_acc = np.array(rows)  # [margin, strength]
        trig, mids = triggered_midpoints(cfg, base, mean_acc)
        entry = result["datasets"].setdefault(ds, {})
        entry.update(triggered_intervals=trig, midpoints=mids, n_midpoints=len(mids))
        if not mids:
            entry["done"] = True
            atomic_write_json(OUT_JSON, result)
            print(f"[resolution] {ds}: no triggered intervals (no escalation)", flush=True)
            continue

        # 2. evaluate FGSM at midpoints for every margin x repeat
        _tx, _ty, test_x, test_y = ic.load_dataset(DATASETS_DIR, ds)
        mpts = np.array(mids, dtype=np.float64)
        for r in repeats:
            for f, dF in enumerate(margins):
                out = os.path.join(RES_DIR, f"fgsm_{ds}_r{r}_m{f}.npz")
                if os.path.exists(out):
                    continue
                enc, clf = ic.load_model(IMAGE_RUNS, ds, r, f, device)
                enc.eval(); clf.eval()
                res = ri.run_fgsm(enc, clf, test_x, test_y, mpts, device)
                payload = dict(dataset=ds, repeat=r, condition="fgsm_resolution",
                               margin_idx=f, dF=float(dF), strengths=mpts,
                               K=cfg["image"]["K_gaussian"])
                payload.update(res)
                payload["meta"] = json.dumps(dict(
                    task="continuous_attack_robustness_geometry", steps=1,
                    restarts=1, batch=512, kind="resolution"))
                buf = io.BytesIO()
                np.savez_compressed(buf, **payload)
                atomic_write_bytes(out, buf.getvalue())
                print(f"[resolution] {ds} r{r} m{f} midpoints={mids} done", flush=True)
        entry["done"] = True
        atomic_write_json(OUT_JSON, result)
        print(f"[resolution] {ds} done: intervals={trig} midpoints={mids}", flush=True)

    result["phase"] = "done"
    atomic_write_json(OUT_JSON, result)
    print("[resolution] complete:", json.dumps(result["datasets"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
