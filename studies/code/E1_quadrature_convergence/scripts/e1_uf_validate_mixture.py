"""e1_uf_validate_mixture.py -- independent cross-check of the multi-proposal
mixture IS-MC (method M4 of e1_unstable_finiteT.py) at frozen saddles.

The battery found that at large Delta the mixture estimator (which includes ALL
certified local minima of psi) gives a much larger K_AT than every single-well
rule (matched GH / matched-GH-with-Sobol-outer / Gauss-Legendre).  Because the
mixture is the only multi-well estimator, this script checks it against two
estimators that make NO Laplace/mixture assumption at all:

  (1) direct_inner : inner proposal u ~ N(0, chi I) with weight exp(-beta H),
      outer v on the production GH(9) set.  Unbiased for the inner average;
      heavy-tailed (the same proposal as C1's MCdirect) but sees every well.
  (2) full6d_direct: plain 6-D Monte Carlo over (v, u) with
      v ~ N(0, I), u ~ N(0, chi I) and weight exp(-beta H): no Laplace centre,
      no mixture, no matching.  Frozen scrambled Sobol, unbiased.
  (3) mixture_wide : the mixture estimator with a WIDER multistart set
      (|w0| up to 6, 30 starts) to see whether additional wells change K_AT.

Frozen saddles are the ones used by the battery (read from the battery's
run.json / methods.csv on the local disk, passed by id).

Usage (on the GPU node, after rsync of this file):
  python scripts/e1_uf_validate_mixture.py --ids b01,b04,c02,d01 --workers 4
Writes data/processed/E1_quadrature_convergence/<tag>/validation.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3]
_COMMON = _HERE.parents[2] / "common"
_SCRIPTS = _HERE.parent
for _p in (str(_COMMON), str(_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ft_core as ft                                   # noqa: E402
from ft_core import Params, local_quantities, gh_nodes3               # noqa: E402
import zt_quad                                          # noqa: E402
import e1_finiteT_indep as c1                           # noqa: E402
import e1_unstable_finiteT as uf                        # noqa: E402

Y3 = uf.Y3


def direct_inner_stats(p, M, q, Q, outer_nv, S, seed):
    """Inner u ~ N(0, chi I), weight exp(-beta H); outer GH(outer_nv)."""
    v, vw = gh_nodes3(int(outer_nv))
    chi = p.delta ** 2 * (q - Q)
    zbar = p.m * Y3[None, :] * M + p.delta * math.sqrt(max(Q, 0.0)) * v
    x, qw = uf.c1.load_nodes("sobol", int(S), int(seed))
    ag, ah, ago, diag = c1.eval_inner(p, zbar, chi, x, qw, w0=None,
                                      chunk=32, proposal="direct")
    st = c1.assemble(p, vw, ag, ah, ago)
    if st.get("status") == "ok":
        st.update(uf.ld_budget(p, st["termQh"], st["termQ"], st["KAT"]))
        st["ess_min"] = diag.get("ess_min", float("nan"))
    return st


def full6d_direct(p, M, q, Q, n_v, n_u, seed):
    """Plain 6-D MC: v ~ N(0,1)^3, u ~ N(0, chi I); weight exp(-beta H).
    Unbiased for the exact 6-D average (no Laplace centre at all)."""
    chi = p.delta ** 2 * (q - Q)
    v, vw = uf.c1.load_nodes("sobol", int(n_v), int(seed))
    x, xw = uf.c1.load_nodes("sobol", int(n_u), int(seed) + 7)
    nv = v.shape[0]
    S = x.shape[0]
    ag = np.zeros((nv, 3))
    ah = np.zeros((nv, 3, 3))
    ago = np.zeros((nv, 3, 3))
    sq = math.sqrt(chi)
    for s in range(0, nv, 16):
        sl = slice(s, min(s + 16, nv))
        m_ = sl.stop - sl.start
        zbar = p.m * Y3[None, :] * M + p.delta * math.sqrt(max(Q, 0.0)) * v[sl]
        u = sq * x[None, :, :]                                # (m, S, 3)
        zz = zbar[:, None, :] + u
        h, hg, hh = local_quantities(zz.reshape(-1, 3), p.dF, p.tau)
        h = h.reshape(m_, S)
        hg = hg.reshape(m_, S, 3)
        hh = hh.reshape(m_, S, 3, 3)
        w = np.exp(-p.beta * h)
        nrm = np.sum(w, axis=1)
        good = (nrm > 0) & np.isfinite(nrm)
        nrm = np.where(good, nrm, 1.0)
        wn = w / nrm[:, None]
        ag[sl] = np.einsum("ns,nsi->ni", wn, hg)
        ah[sl] = np.einsum("ns,nsij->nij", wn, hh)
        outer = hg[:, :, :, None] * hg[:, :, None, :]
        ago[sl] = np.einsum("ns,nsij->nij", wn, outer)
        if np.any(~good):
            ag[sl][~good] = np.nan
    st = c1.assemble(p, vw, ag, ah, ago)
    if st.get("status") == "ok":
        st.update(uf.ld_budget(p, st["termQh"], st["termQ"], st["KAT"]))
    return st


def mixture_wide(p, M, q, Q, S=8192, cov_c=3.0, seed=0):
    """Mixture IS with a wider multistart set (scales up to 6)."""
    orig = uf.mixture_starts

    def wider(zbar):
        nv = zbar.shape[0]
        out = [np.zeros_like(zbar)]
        dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        for s in (0.5, 1.5, 3.0, 6.0):
            for d in dirs:
                out.append(s * np.broadcast_to(np.array(d, float), (nv, 3)).copy())
        for s in (1.0, 2.5, 5.0):
            for d in [(1, 1, 1), (1, -1, 1), (-1, 1, 1), (1, 1, -1)]:
                out.append(s * np.broadcast_to(np.array(d, float) / math.sqrt(3.0),
                                               (nv, 3)).copy())
        return out

    uf.mixture_starts = wider
    try:
        return uf.mixture_stats_fixed(p, M, q, Q, outer_nv=9, S=S, cov_c=cov_c,
                                      seeds=(seed, seed + 1, seed + 2))
    finally:
        uf.mixture_starts = orig


def run_point(job):
    pt = job["pt"]
    cfg = job["cfg"]
    sadd = job["saddle"]
    p = Params(m=float(cfg["model"]["m"]), beta=float(cfg["model"]["beta"]),
               lam=float(cfg["model"]["lam"]), tau=float(cfg["model"]["tau"]),
               alpha=float(pt["alpha"]), dF=float(pt["dF"]),
               delta=float(pt["Delta"]))
    M, q, Q = sadd["M"], sadd["q"], sadd["Q"]
    rows = []
    t0 = time.time()
    for seed in (0, 1, 2):
        st = direct_inner_stats(p, M, q, Q, 9, 16384, seed)
        rows.append(dict(**job["meta"], method="direct_inner_GNone",
                         setting=f"u~N(0,chiI),S=16384,seed={seed}",
                         status="ok" if (st and st.get("status") == "ok") else "failed",
                         seed=seed, **{k: (st or {}).get(k, float("nan"))
                                       for k in ("A", "KAT", "lamAT", "termQh",
                                                 "termQ", "ess_min")}))
    for seed in (11, 22):
        st = full6d_direct(p, M, q, Q, 2048, 4096, seed)
        rows.append(dict(**job["meta"], method="full6d_direct",
                         setting=f"v_Sobol2048 x u_Sobol4096, seed={seed}",
                         status="ok" if (st and st.get("status") == "ok") else "failed",
                         seed=seed, **{k: (st or {}).get(k, float("nan"))
                                       for k in ("A", "KAT", "lamAT", "termQh",
                                                 "termQ")}))
    st = mixture_wide(p, M, q, Q, S=8192, cov_c=3.0, seed=0)
    rows.append(dict(**job["meta"], method="mixture_wide_w6",
                     setting="mixture, |w0|<=6, S=8192, c=3",
                     status="ok" if (st and st.get("status") == "ok") else "failed",
                     seed=0, **{k: (st or {}).get(k, float("nan"))
                                for k in ("A", "KAT", "lamAT", "termQh",
                                          "termQ", "ess_min")}))
    for r in rows:
        r["seconds"] = time.time() - t0
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(_HERE.parents[1] / "config"
                                            / "unstable_region_finiteT.json"))
    ap.add_argument("--battery-tag", default="2026-11-19_unstable_finiteT")
    ap.add_argument("--tag", default="2026-11-19_unstable_finiteT_mixval")
    ap.add_argument("--ids", default="b01,b04,c02,d01")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text())
    battery = uf.DATA_ROOT / args.battery_tag
    run = json.loads((battery / "run.json").read_text())
    best = run["best_saddle_per_point"]
    pts = {p["id"]: p for p in cfg["points"]}
    meta_rows = list(csv.DictReader(open(battery / "methods.csv")))
    jobs = []
    for pid in [x.strip() for x in args.ids.split(",") if x.strip()]:
        if best.get(pid) is None:
            print(f"[mixval] {pid}: no best saddle, skipped", flush=True)
            continue
        pt = pts[pid]
        meta = dict(id=pid, alpha=float(pt["alpha"]), dF=float(pt["dF"]),
                    Delta=float(pt["Delta"]), kind=pt.get("kind", ""),
                    saddle_order=f"GH{best[pid]['n_v']}x{best[pid]['n_u']}",
                    M=best[pid]["M"], q=best[pid]["q"], Q=best[pid]["Q"])
        jobs.append(dict(pt=pt, cfg=cfg, saddle=best[pid], meta=meta))
    t0 = time.time()
    print(f"[mixval] {len(jobs)} points, workers={args.workers}", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        res = list(ex.map(run_point, jobs))
    rows = [r for rr in res for r in rr]
    fields = ["id", "alpha", "dF", "Delta", "kind", "saddle_order", "M", "q",
              "Q", "method", "setting", "status", "seed", "A", "KAT", "lamAT",
              "termQh", "termQ", "ess_min", "seconds"]
    outdir = uf.DATA_ROOT / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "validation.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(r.get(k), float)
                            and not np.isfinite(r.get(k)) else r.get(k, ""))
                        for k in fields})
    (outdir / "run.json").write_text(json.dumps(dict(
        item="independent cross-check of the mixture IS-MC at frozen saddles",
        script=str(_HERE.relative_to(ROOT)),
        script_sha256=uf.sha256(_HERE),
        battery_tag=args.battery_tag, ids=args.ids,
        config_sha256=uf.sha256(Path(args.config)),
        host=uf.socket.gethostname(), python=sys.version,
        numpy=np.__version__, scipy=__import__("scipy").__version__,
        wall_s=time.time() - t0, n_rows=len(rows)), indent=2))
    for r in rows:
        print(f"[mixval] {r['id']} {r['method']:20s} {r['setting'][:40]:40s} "
              f"KAT={r['KAT']:12.5g} lam={r['lamAT']:14.6g}", flush=True)
    print(f"[mixval] wrote {outdir.relative_to(ROOT)} ({time.time()-t0:.1f}s)",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
