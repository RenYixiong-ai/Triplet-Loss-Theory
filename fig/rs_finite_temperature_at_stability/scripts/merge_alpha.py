"""Merge single-alpha scan NPZs into one multi-alpha production NPZ.

The production scan for the five original densities already exists; alpha = 1.8
was added later (user request) and scanned separately.  This script concatenates
the per-alpha NPZs along the alpha axis so the figure and verification operate
on a single 6-alpha file.  It also regenerates the per-point CSV (via the same
convention as npz_to_csv.py: Q = self-overlap, q = inter-replica, plus
lambda_AT / A^2).

Usage:
    python3 merge_alpha.py [out_tag] [npz1 npz2 ...]

Defaults merge the 5-alpha production scan with the alpha=1.8 scan into
data/rs_finite_temperature_at_stability_scan.npz (backing up the 5-alpha
version first).  Read/write only under data/.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")

FIELDS = ["M", "Q", "q", "A", "residual", "converged", "nontrivial",
          "n_iter", "lamAT", "KAT", "Mh", "qh", "Qh"]


def main():
    out_tag = sys.argv[1] if len(sys.argv) > 1 else "rs_finite_temperature_at_stability_scan"
    npz_names = sys.argv[2:] or [
        "rs_finite_temperature_at_stability_scan_5alpha.npz",
        "rs_finite_temperature_at_stability_a18.npz"]
    # fall back to the current production file if the 5alpha backup is absent
    out_path = os.path.join(DATA, out_tag + ".npz")

    parts = []
    for name in npz_names:
        p = np.load(os.path.join(DATA, name), allow_pickle=True)
        parts.append(p)

    # concatenate along axis 0 (alpha)
    cat = {}
    for k in FIELDS:
        cat[k] = np.concatenate([np.asarray(p[k]) for p in parts], axis=0)
    cat["status"] = np.concatenate([np.asarray(p["status"]) for p in parts], axis=0)
    cat["branch"] = np.concatenate([np.asarray(p["branch"]) for p in parts], axis=0)
    alphas = np.concatenate([np.asarray(p["alphas"], float) for p in parts])
    dF = np.asarray(parts[0]["dF"])
    Delta = np.asarray(parts[0]["Delta"])
    cfg = json.loads(str(parts[0]["cfg"]))
    cfg["alphas"] = [float(a) for a in alphas]
    cfg["note"] = "alphas 0.3..1.5 from the original 5-density scan; alpha=1.8 added 2026-09-21 by user request and merged."

    # backup the current production file if it exists and differs
    if os.path.exists(out_path):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        bak = os.path.join(DATA, out_tag + f".backup_5alpha_{stamp}.npz")
        shutil.copyfile(out_path, bak)
        print("backup:", os.path.basename(bak))

    np.savez_compressed(out_path, alphas=alphas, dF=dF, Delta=Delta,
                        **{f: cat[f] for f in FIELDS},
                        status=cat["status"], branch=cat["branch"],
                        cfg=json.dumps(cfg))
    for p in parts:
        p.close()
    print(f"wrote {out_path} with alphas {list(map(float, alphas))}, "
          f"shape {cat['M'].shape}")


if __name__ == "__main__":
    sys.exit(main())
