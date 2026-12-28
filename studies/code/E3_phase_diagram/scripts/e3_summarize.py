"""e3_summarize.py -- digest of W1/W2/W3 into key numbers (for the reply letter).

Reads the retrieved CSVs and writes data/processed/E3_phase_diagram/<tag>/digest.json
plus a human-readable digest.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

import e3_io as IO


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load(tag):
    _, rows = IO.read_csv(IO.data_path(tag + ".csv"))
    return rows


def m0_threshold(rows):
    """For each (alpha, dF), find the Delta where lambda_align crosses 1."""
    out = []
    groups = {}
    for r in rows:
        if r.get("converged") not in ("1", 1, True):
            continue
        groups.setdefault((_f(r["alpha"]), _f(r["dF"])), []).append(
            (_f(r["Delta"]), _f(r["lambda_align"])))
    for (a, f), pts in sorted(groups.items()):
        pts = sorted(pts)
        # find the first Delta (ascending) where la drops below 1
        cross = None
        for (d1, l1), (d2, l2) in zip(pts, pts[1:]):
            if np.isfinite(l1) and np.isfinite(l2) and l1 > 1.0 >= l2:
                cross = (d1 + d2) / 2.0
                break
        out.append(dict(alpha=a, dF=f, threshold_Delta=cross,
                        la_range=(min(p[1] for p in pts), max(p[1] for p in pts))))
    return out


def phase_dominance(rows):
    """Per (alpha, Delta, dF): e0(m0), e0(aligned min), dominance, n_aligned."""
    pts = {}
    for r in rows:
        key = (_f(r["alpha"]), _f(r["Delta"]), _f(r["dF"]))
        pts.setdefault(key, {"m0": np.nan, "aligned": []})
        b = r.get("branch", "")
        if b == "m0" and np.isfinite(_f(r["e0"])):
            pts[key]["m0"] = _f(r["e0"])
        elif b.startswith("aligned") and np.isfinite(_f(r["e0"])):
            pts[key]["aligned"].append(_f(r["e0"]))
    out = []
    for (a, d, f), v in sorted(pts.items()):
        e0m0 = v["m0"]
        e0al = min(v["aligned"]) if v["aligned"] else np.nan
        dom = None
        if np.isfinite(e0m0) and np.isfinite(e0al):
            dom = "aligned" if e0al < e0m0 else "m0"
        out.append(dict(alpha=a, Delta=d, dF=f, e0_m0=e0m0, e0_aligned=e0al,
                        dominance=dom, n_aligned=len(v["aligned"])))
    return out


def reachability(rows):
    """Per point and init: fraction landing on the aligned branch."""
    out = []
    for r in rows:
        M = _f(r["M_emp"])
        out.append(dict(alpha=_f(r["alpha"]), Delta=_f(r["Delta"]),
                        init=r["init"], repeat=_f(r["repeat"]),
                        M_emp=M, Acc=_f(r["Acc"]), branch=r.get("branch")))
    agg = {}
    for r in out:
        key = (r["alpha"], r["Delta"], r["init"])
        agg.setdefault(key, []).append(r)
    res = []
    for (a, d, it), rs in sorted(agg.items()):
        aligned = sum(1 for x in rs if x["branch"] == "aligned")
        M = [x["M_emp"] for x in rs]
        res.append(dict(alpha=a, Delta=d, init=it, n=len(rs),
                        aligned_frac=aligned / len(rs),
                        M_mean=float(np.mean(M)), M_min=float(np.min(M)),
                        M_max=float(np.max(M))))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m0", default="2026-12-02_m0")
    ap.add_argument("--phase-ad", default="2026-12-02_phase_ad")
    ap.add_argument("--phase-adf", default="2026-12-02_phase_adf")
    ap.add_argument("--lambda", default="2026-12-02_lambda")
    ap.add_argument("--reach", default="2026-12-02_reach")
    ap.add_argument("--out-tag", default="2026-12-02_digest")
    args = ap.parse_args()

    digest = dict(created=IO.now_iso())
    digest["m0_thresholds"] = m0_threshold(load(args.m0))
    digest["phase_dominance"] = phase_dominance(load(args.phase_ad) + load(args.phase_adf))
    digest["reachability"] = reachability(load(args.reach))

    out = IO.data_path(args.out_tag + ".json")
    IO.write_json(out, digest)
    print("[e3-summarize] wrote", IO.rel(out))
    print(json.dumps(digest, indent=2)[:4000])


if __name__ == "__main__":
    sys.exit(main())
