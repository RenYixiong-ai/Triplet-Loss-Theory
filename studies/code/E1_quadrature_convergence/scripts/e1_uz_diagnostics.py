"""E1-UZ traceability diagnostics for the zero-T unstable-region findings.

Runs AFTER the battery and stores the numbers quoted in
``report/unstable_zerot_findings.md`` that are not per-point table rows:

  * the finite-difference Jacobian of the zero-T map F at
    (i) the stale production state under the production envelope (n20s0) and
    under the start-converged envelope (n40s0), and
    (ii) the rescued state -- to document the stiff direction that defeats the
    damped fixed-point iteration;
  * the envelope start-set spread of F at the stale state (n20s0 vs n20s1 /
    n40s0 / n40s1 / n80s0), to document the under-sampling of the production
    start set.

Output: ``data/processed/E1_quadrature_convergence/<tag>/jacobian_diagnostics.json``

Usage:
    python scripts/e1_uz_diagnostics.py --tag 2026-11-19_unstable_zerot \
        --points z11,z12,z14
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
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3]
SCRIPTS = _HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import e1_uz_lib as U                       # noqa: E402

DATA_ROOT = ROOT / "data" / "processed" / "E1_quadrature_convergence"
REF_CSV = (DATA_ROOT / "2026-11-18_zerot_at_tau025_sobol1024"
           / "zerot_at_grid.csv")
CFG_PATH = (ROOT / "code" / "E1_quadrature_convergence" / "config"
            / "unstable_region_zerot.json")


def sha256(path):
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def jacobian(alpha, dF, delta, M, q, chi, v, w, env_kw, env_seed=0, h=1e-6):
    from zt_core import ZeroTSolver
    s = ZeroTSolver(m=1.0, delta=delta, alpha=alpha, dF=dF, lam=0.8, tau=0.25,
                    v=v, w=w, env_kw=dict(env_kw), env_seed=env_seed)
    x = np.array([M, q, chi], dtype=float)
    J = np.empty((3, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        Fp, _ = s.saddle_map(x + e)
        Fm, _ = s.saddle_map(x - e)
        J[:, j] = (Fp - Fm) / (2.0 * h)
    ev = np.linalg.eigvals(J)
    return dict(J=J.tolist(),
                eig_re=[float(z.real) for z in ev],
                eig_im=[float(z.imag) for z in ev],
                abs_eig=[float(abs(z)) for z in ev],
                max_abs_eig=float(np.max(np.abs(ev))))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="2026-11-19_unstable_zerot")
    ap.add_argument("--points", default="z11,z12,z14")
    args = ap.parse_args(argv)
    outdir = DATA_ROOT / args.tag
    cfg = json.loads(CFG_PATH.read_text())
    specs = {p["id"]: p for p in cfg["points"]}
    ref = {}
    with REF_CSV.open() as fh:
        for r in csv.DictReader(fh):
            key = (round(float(r["alpha"]), 3), round(float(r["dF"]), 3),
                   round(float(r["Delta"]), 3))
            ref[key] = r
    v, w = U.get_nodes("sobol", 1024, 0)
    out = dict(tag=args.tag, script=sha256(_HERE),
               host=os.uname().nodename, python=sys.version.split()[0],
               numpy=np.__version__,
               created=time.strftime("%Y-%m-%dT%H:%M:%S"),
               note=("F = zero-T saddle map; Jacobian by central differences of "
                     "F(x), h=1e-6; envelope variants declared per entry"),
               points={})
    for pid in [s.strip() for s in args.points.split(",") if s.strip()]:
        p = specs[pid]
        a, dF, D = p["alpha"], p["dF"], p["Delta"]
        key = (round(a, 3), round(dF, 3), round(D, 3))
        r = ref.get(key)
        rec = dict(alpha=a, dF=dF, Delta=D, kind=p["kind"])
        if r is not None:
            rec["stale_state"] = dict(M=float(r["M"]), q=float(r["q"]),
                                      chi=float(r["chi"]),
                                      residual=float(r["residual"]),
                                      status=r["status"])
            try:
                rec["envelope_start_spread_stale"] = U.envelope_start_spread(
                    a, dF, D, float(r["M"]), float(r["q"]), float(r["chi"]),
                    v, w)
                rec["jacobian_stale_n20s0"] = jacobian(
                    a, dF, D, float(r["M"]), float(r["q"]), float(r["chi"]),
                    v, w, dict(n_random=20), env_seed=0)
            except Exception as exc:                # noqa: BLE001
                rec["stale_error"] = f"{type(exc).__name__}: {exc}"
        # rescued state from the part file (first node_ladder/root_polish ok row)
        part = outdir / "parts" / f"{pid}.json"
        if part.exists():
            d = json.loads(part.read_text())
            cand = []
            for row in d["rows"]:
                rw = row if "M" in row else row.get("row", {})
                try:
                    mval = float(rw.get("M"))
                except (TypeError, ValueError):
                    continue
                if rw.get("status") == "ok" and np.isfinite(mval):
                    cand.append((row.get("method"), row.get("setting"), rw))
            # prefer the Sobol-1024 Newton-refined ladder state
            pref = [c for c in cand if c[0] == "node_ladder" and c[1].startswith("sobol1024")]
            rw = (pref[0][2] if pref else cand[0][2]) if cand else None
            if rw is not None:
                Ms, qs, chis = float(rw["M"]), float(rw["q"]), float(rw["chi"])
                rec["rescued_state"] = dict(M=Ms, q=qs, chi=chis,
                                            residual=float(rw["residual"]))
                try:
                    rec["jacobian_rescued_n40s0"] = jacobian(
                        a, dF, D, Ms, qs, chis, v, w, dict(n_random=40),
                        env_seed=0)
                    # the production envelope (n20s0) at the RESCUED state: the
                    # start-set spread and the n20s0 Jacobian are what the
                    # production fixed-point iteration actually sees.
                    rec["envelope_start_spread_rescued"] = \
                        U.envelope_start_spread(a, dF, D, Ms, qs, chis, v, w)
                    rec["jacobian_rescued_n20s0"] = jacobian(
                        a, dF, D, Ms, qs, chis, v, w, dict(n_random=20),
                        env_seed=0)
                except Exception as exc:            # noqa: BLE001
                    rec["rescued_error"] = f"{type(exc).__name__}: {exc}"
        out["points"][pid] = rec
        print(f"[diag] {pid} done", flush=True)
    path = outdir / "jacobian_diagnostics.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"[diag] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
