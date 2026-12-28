#!/usr/bin/env python3
"""Record SHA-256 of every read-only input (source weights, theory, datasets).

Writes data/provenance/input_manifest.json.  Re-run any time to re-verify the
read-only sources have not changed (S01 / S02 evidence).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, out_path, sha256_file, atomic_write_json

REPO = os.path.realpath(os.path.join(ROOT, "..", ".."))


def main():
    entries = {}
    # gaussian source weights (120 files)
    gdir = os.path.join(REPO, "fig", "gaussian_theory_experiment_comparison", "data", "runs")
    for fn in sorted(os.listdir(gdir)):
        if fn.endswith(".npz"):
            entries["gaussian_runs/" + fn] = sha256_file(os.path.join(gdir, fn))
    # image source weights (20 files, exclude PILOT)
    idir = os.path.join(REPO, "fig", "mnist_fashionmnist_robustness_geometry", "data", "runs")
    for fn in sorted(os.listdir(idir)):
        if fn.endswith(".npz") and "PILOT" not in fn:
            entries["image_runs/" + fn] = sha256_file(os.path.join(idir, fn))
    # theory sources
    entries["rs_scan.npz"] = sha256_file(os.path.join(
        REPO, "fig", "rs_finite_temperature_at_stability", "data",
        "rs_finite_temperature_at_stability_scan.npz"))
    entries["theory_lines.npz"] = sha256_file(os.path.join(
        REPO, "fig", "gaussian_theory_experiment_comparison", "data", "theory",
        "theory_lines.npz"))
    entries["rs_robustness_clean.npz"] = sha256_file(os.path.join(
        REPO, "fig", "rs_robustness_alpha_0p3", "data", "robustness_clean_delta0p6.npz"))
    entries["rs_robustness_fgsm.npz"] = sha256_file(os.path.join(
        REPO, "fig", "rs_robustness_alpha_0p3", "data", "robustness_fgsm_delta0p6.npz"))
    # datasets
    for ds in ("MNIST", "FashionMNIST"):
        base = os.path.join(REPO, "fig", "mnist_fashionmnist_robustness_geometry",
                            "data", "datasets", ds, "raw")
        for fn in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                   "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"):
            entries[f"{ds}/{fn}"] = sha256_file(os.path.join(base, fn))
    # source code reused (provenance for copied functions)
    for name, rel in (("gaussian_experiment.py", "fig/gaussian_theory_experiment_comparison/scripts/experiment.py"),
                      ("image_experiment.py", "fig/mnist_fashionmnist_robustness_geometry/scripts/experiment.py")):
        entries[name] = sha256_file(os.path.join(REPO, rel))
    manifest = dict(
        repo=REPO,
        generated_at=__import__("datetime").datetime.now().isoformat(),
        entries=entries,
        n_entries=len(entries),
    )
    atomic_write_json(out_path("data", "provenance", "input_manifest.json"), manifest)
    print(f"[provenance] recorded {len(entries)} input hashes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
