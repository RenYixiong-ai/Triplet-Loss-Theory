"""Concatenate single-process shard CSVs into one production table.

The execution sandbox of this machine forbids the named pipes that Python's
multiprocessing uses, so the scan is split into independent single-process
shards (one per beta) that are merged here.  The merged table is sorted by
(point, beta, restart) and is what scripts/analyze.py consumes.

Usage (from the task directory):
    python scripts/merge_shards.py --out finite_runs \
        --inputs finite_runs_beta5.csv finite_runs_beta10.csv ...
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime

import numpy as np

import zt_common as Z


def parse():
    ap = argparse.ArgumentParser(description="merge shard CSVs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--kind", default="finite",
                    choices=["finite", "zeroT", "precision"])
    ap.add_argument("--dedupe-keys", default=None,
                    help="comma-separated columns; rows repeating a key are kept once")
    return ap.parse_args()


def main():
    args = parse()
    if args.kind == "precision":
        fields = ["point_id", "kind", "condition", "level", "n_v", "n_u", "n_gh",
                  "start_mode", "beta", "status", "iterations", "res_final",
                  "M", "Qself", "qinter", "chi", "accuracy", "kappa", "lamAT",
                  "wall_s"]
    elif args.kind == "finite":
        fields = Z.FINITE_FIELDS
    else:
        fields = Z.ZEROT_FIELDS
    rows = []
    for name in args.inputs:
        rows += Z.read_csv(Z.DATA / name)
    if args.dedupe_keys:
        cols = [c.strip() for c in args.dedupe_keys.split(",")]
        seen, uniq = set(), []
        for r in rows:
            k = tuple(r.get(c, "") for c in cols)
            if k in seen:
                continue
            seen.add(k)
            uniq.append(r)
        rows = uniq
    def key(r):
        beta = r.get("beta", "")
        bkey = float(beta) if beta not in ("", "inf") else 1e18
        rid = r.get("restart_id", "")
        rkey = int(float(rid)) if rid not in ("", None) else 0
        return (str(r.get("point_id", "")), bkey, rkey,
                int(float(r.get("level", 0) or 0)))
    rows.sort(key=key)
    csv = Z.write_csv(Z.DATA / (args.out + ".csv"), rows, fields)
    meta = dict(
        script="scripts/merge_shards.py",
        command=" ".join(sys.argv),
        created=datetime.now().isoformat(timespec="seconds"),
        merged_from=args.inputs,
        n_rows=len(rows),
        columns=fields,
        notes="one row per independent restart; every row carries its initial "
              "state, solver status, attempt protocol, final state and the "
              "residual recomputed at that final state (res_final)")
    Z.dump_json(meta, Z.DATA / (args.out + ".meta.json"))
    Z.write_meta_md(Z.DATA / (args.out + ".csv.meta.md"), meta,
                    title=f"Metadata for data/{args.out}.csv")
    arr = {}
    for f in fields:
        vals = [r.get(f, np.nan) for r in rows]
        try:
            arr[f] = np.array(vals, dtype=float)
        except (TypeError, ValueError):
            arr[f] = np.array([str(v) for v in vals], dtype=object)
    np.savez_compressed(Z.within(Z.DATA / (args.out + ".npz")), **arr)
    nacc = sum(1 for r in rows if str(r.get("accepted", "")).lower() in ("true", "1"))
    print(f"[merge] wrote {csv} with {len(rows)} rows, {nacc} accepted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
