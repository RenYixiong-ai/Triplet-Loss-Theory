#!/usr/bin/env python3
"""Record the beta=20 finite-temperature RS theory reference curves used by the
report comparison, without recomputing them.

The theory data are already converged in the sibling fig tasks and are reused
read-only here (AGENTS.md Sec. 9 / PLAN.md Sec. 9.1):

  * clean beta=20 RS, alpha=0.3, m=1, lambda=0.8, tau=0.25
        ../rs_alpha_0p3/data/rs_alpha_0p3_scan_final.npz
        (Delta cross-sections 0.3 and 0.6)
  * perturbed beta=20 RS at Delta=0.6 (Gaussian sigma grid / FGSM eps grid)
        ../rs_robustness_alpha_0p3/data/robustness_*_delta0p6.npz

This script writes data/theory_reference/theory_reference.{csv,npz,json} with
the source paths, sha256 hashes, parameters and the sigma=0.2 / eps=0.2 slices
(on the binary Gaussian model's own units, NOT image pixel units).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.dirname(ROOT)
OUT_DIR = os.path.join(ROOT, "data", "theory_reference")

CLEAN = os.path.join(FIG, "rs_alpha_0p3", "data", "rs_alpha_0p3_scan_final.npz")
GAUSS = os.path.join(FIG, "rs_robustness_alpha_0p3", "data", "robustness_gaussian_delta0p6.npz")
FGSM = os.path.join(FIG, "rs_robustness_alpha_0p3", "data", "robustness_fgsm_delta0p6.npz")

MARGINS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    meta = {
        "reference_beta": 20.0, "tau": 0.25, "m": 1.0, "lambda": 0.8, "alpha": 0.3,
        "delta_sections": [0.3, 0.6],
        "note": ("binary Gaussian model finite-T RS reference. Q = self-overlap, q = "
                 "replica overlap; test field uses Q. sigma/eps are theory input units "
                 "(sigma/sqrt(N) and eps/N), NOT image pixel units (sigma_image/eps_image)."),
    }
    sources = {}
    for name, p in (("clean", CLEAN), ("gaussian", GAUSS), ("fgsm", FGSM)):
        sources[name] = {"path": p, "sha256": sha256(p)}

    d = np.load(CLEAN, allow_pickle=False)
    Delta = d["Delta"]
    dF = d["dF"]
    rows = []
    # clean theory at Delta=0.3 and 0.6, on the experimental margin grid
    for target in (0.3, 0.6):
        di = int(np.argmin(np.abs(Delta - target)))
        for m in MARGINS:
            fi = int(np.argmin(np.abs(dF - m)))
            rows.append({
                "kind": "clean", "Delta": float(Delta[di]), "dF": m,
                "Acc": float(d["Acc"][di, fi]), "Dm2": float(d["Dm2"][di, fi]),
                "Dp2": float(d["Dp2"][di, fi]), "Q": float(d["Q"][di, fi]),
                "q": float(d["q"][di, fi]),
                "converged": int(d["converged"][di, fi]),
            })

    # perturbed theory at Delta=0.6, sigma=0.2 / eps=0.2 slices
    for name, p, key, target in (("gaussian", GAUSS, "sigma", 0.2),
                                 ("fgsm", FGSM, "eps", 0.2)):
        dd = np.load(p, allow_pickle=True)
        grid = dd[key]
        dF2 = dd["dF"]
        si = int(np.argmin(np.abs(grid - target)))
        for m in MARGINS:
            fi = int(np.argmin(np.abs(dF2 - m)))
            rows.append({
                "kind": name, "Delta": 0.6, "dF": m,
                "perturb_param": f"{key}={float(grid[si]):g}",
                "Acc": float(dd["Acc"][fi, si]), "Dm2": float(dd["Dm2"][fi, si]),
                "Dp2": float(dd["Dp2"][fi, si]),
                "Q": np.nan, "q": np.nan, "converged": -1,
            })

    cols = ["kind", "Delta", "dF", "perturb_param", "Acc", "Dm2", "Dp2", "Q", "q", "converged"]
    import csv
    csv_path = os.path.join(OUT_DIR, "theory_reference.csv")
    with open(csv_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow(r)

    # npz: clean arrays for the report (Delta x margin)
    clean_delta = [0.3, 0.6]
    arr = {k: np.full((2, len(MARGINS)), np.nan) for k in ("Acc", "Dm2", "Dp2", "Q", "q")}
    for r in rows:
        if r["kind"] != "clean":
            continue
        i = clean_delta.index(r["Delta"])
        j = MARGINS.index(r["dF"])
        for k in ("Acc", "Dm2", "Dp2", "Q", "q"):
            arr[k][i, j] = r[k]
    np.savez_compressed(os.path.join(OUT_DIR, "theory_reference.npz"),
                        Delta=np.array(clean_delta), dF=np.array(MARGINS), **arr)

    with open(os.path.join(OUT_DIR, "theory_reference.json"), "w") as fh:
        json.dump({"meta": meta, "sources": sources,
                   "sigma_slice": 0.2, "eps_slice": 0.2}, fh, indent=2)

    print(f"[extract_theory] wrote {csv_path}", flush=True)
    print(f"[extract_theory] wrote theory_reference.npz / .json", flush=True)
    for name, s in sources.items():
        print(f"[extract_theory] {name}: sha256={s['sha256'][:16]}... path={s['path']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
