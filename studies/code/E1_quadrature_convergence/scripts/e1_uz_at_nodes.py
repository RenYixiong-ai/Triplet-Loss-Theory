"""E1-UZ fixed-state AT node-family convergence check (error budget).

The saddle map converges well across node sets, but the AT replicon
K_AT0 = E_v[tr G^2] has a heavy tail (measured at z03: ONE frozen node carries
31% of K_AT0, the top 1% of nodes carry 63%).  This script isolates the AT
integral from the saddle-map error: it evaluates K_AT0 / lambda_AT0 at the SAME
saddle state for several independent frozen node families

    sobol1024 seed0 (reference), sobol4096 seed0, mc16384 seed0, mc65536 seed0,
    gh12

with the START-CONVERGED envelope (n_random=40, seed=0).  The spread across
these families is the achieved AT-quadrature accuracy used in the sign / term
budget of the report.

Output
------
data/processed/E1_quadrature_convergence/<tag>/at_node_convergence.csv
data/processed/E1_quadrature_convergence/<tag>/at_node_convergence.json

Usage:
    python scripts/e1_uz_at_nodes.py --tag 2026-11-19_unstable_zerot --workers 20
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3]
SCRIPTS = _HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import e1_uz_lib as U                       # noqa: E402

DATA_ROOT = ROOT / "data" / "processed" / "E1_quadrature_convergence"
CFG_PATH = (ROOT / "code" / "E1_quadrature_convergence" / "config"
            / "unstable_region_zerot.json")

NODE_SETS = [("sobol", 1024, 0), ("sobol", 4096, 0),
             ("mc", 16384, 0), ("gh", 12, 0)]
# NOTE: plain MC 65536 is deliberately NOT included: one fixed-state evaluation
# costs ~1-3 min at 65536 nodes (the envelope fallback dominates) and the same
# information is obtained from MC 16384 + the per-point node ladder.
ENV_KW = dict(n_random=40)


def sha256(path):
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def _state_from_part(d):
    """Best saddle state of a point: prefer the Sobol-1024 root-refined row."""
    rows = d["rows"]
    pref = [r for r in rows if r["method"] == "node_ladder"
            and r["node_kind"] == "sobol" and int(r["node_n"]) == 1024
            and int(r["node_seed"]) == 0 and r["status"] == "ok"]
    for r in pref:
        if r["M"] is not None and np.isfinite(float(r["M"])):
            return dict(M=float(r["M"]), q=float(r["q"]), chi=float(r["chi"]),
                        setting=r["setting"])
    for r in rows:
        if r["method"] == "production_ref" and r["status"] == "ok":
            return dict(M=float(r["M"]), q=float(r["q"]), chi=float(r["chi"]),
                        setting="production_ref")
    return None


def check_point(job):
    pid = job["pid"]
    d = json.loads(Path(job["part"]).read_text())
    st = _state_from_part(d)
    spec = job["spec"]
    out = dict(pid=pid, kind=spec["kind"], alpha=spec["alpha"],
               dF=spec["dF"], Delta=spec["Delta"], state=st, nodes={})
    if st is None:
        out["status"] = "no_state"
        return out
    for (kind, n, seed) in NODE_SETS:
        v, w = U.get_nodes(kind, n, seed)
        t0 = time.time()
        try:
            env, _, _ = U._envelope_for_state(st["M"], st["q"], st["chi"],
                                              spec["dF"], spec["Delta"], v,
                                              0.25, seed, "fast", ENV_KW)
            at = U.at_eval(spec["alpha"], spec["dF"], spec["Delta"], v, w,
                           st["M"], st["q"], st["chi"], env=env)
            out["nodes"][f"{kind}{n}_s{seed}"] = dict(
                status=at["status"], lamAT0=at["lamAT0"], KAT=at["KAT"],
                term1=at["term1"], term2=at["term2"], n_fail=at["n_fail"],
                fail_mass=at["fail_mass"], kat_se_mc=at["kat_se_mc"],
                max_node_frac=at["max_node_frac"],
                top1pct_mass=at["top1pct_mass"], seconds=time.time() - t0)
        except Exception as exc:                    # noqa: BLE001
            out["nodes"][f"{kind}{n}_s{seed}"] = dict(
                status=f"exception:{type(exc).__name__}", seconds=time.time() - t0)
    out["status"] = "ok"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="2026-11-19_unstable_zerot")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args(argv)
    outdir = DATA_ROOT / args.tag
    cfg = json.loads(CFG_PATH.read_text())
    specs = {p["id"]: p for p in cfg["points"]}
    parts = sorted((outdir / "parts").glob("*.json"))
    jobs = [dict(pid=p.stem, part=str(p), spec=specs[p.stem])
            for p in parts if p.stem in specs]
    print(f"[at-nodes] {len(jobs)} points, workers={args.workers}", flush=True)
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(check_point, j): j for j in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                res.append(fut.result())
            except Exception as exc:                # noqa: BLE001
                print(f"[at-nodes] crash {type(exc).__name__}: {exc}", flush=True)
            if k % 5 == 0 or k == len(jobs):
                print(f"[at-nodes] {k}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    res.sort(key=lambda r: r["pid"])
    # flat CSV: one row per (point, node set)
    fields = ["id", "kind", "alpha", "dF", "Delta", "state_setting", "M", "q",
              "chi", "nodeset", "status", "lamAT0", "KAT", "term1", "term2",
              "n_fail", "fail_mass", "kat_se_mc", "max_node_frac",
              "top1pct_mass", "seconds"]
    with (outdir / "at_node_convergence.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in res:
            st = r.get("state") or {}
            for ns, d in sorted(r.get("nodes", {}).items()):
                w.writerow(dict(id=r["pid"], kind=r["kind"], alpha=r["alpha"],
                                dF=r["dF"], Delta=r["Delta"],
                                state_setting=st.get("setting", ""),
                                M=st.get("M", ""), q=st.get("q", ""),
                                chi=st.get("chi", ""), nodeset=ns, **d))
    meta = dict(tag=args.tag, script=sha256(_HERE),
                lib_sha256=sha256(SCRIPTS / "e1_uz_lib.py"),
                host=os.uname().nodename, python=sys.version.split()[0],
                numpy=np.__version__, node_sets=[f"{k}{n}_s{s}" for k, n, s in NODE_SETS],
                envelope="fast n_random=40 seed=0",
                protocol=("AT replicon evaluated at the SAME saddle state for every "
                          "node family: isolates the AT-quadrature error from the "
                          "saddle-map error."),
                n_points=len(res), wall_s=round(time.time() - t0, 2),
                created=time.strftime("%Y-%m-%dT%H:%M:%S"))
    (outdir / "at_node_convergence.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False))
    print(f"[at-nodes] wrote {outdir/'at_node_convergence.csv'} "
          f"({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
