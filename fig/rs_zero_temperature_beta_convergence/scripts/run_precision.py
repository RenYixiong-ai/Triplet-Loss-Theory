"""Integral-precision (quadrature-convergence) checks, separate from the
fixed-point residual check.

Two independent ladders are run per parameter point (PLAN section 5.1):

* finite beta : tensor-product Gauss-Hermite levels (n_v, n_u), warm-started
                along the ladder so that ONE branch is tracked, plus a cold
                start at the top level as a branch-identity check.  The inner
                (u) integral and the outer (v) integral are varied separately
                in the ladder so that both directions are probed.
* zero T      : tau-envelope v-quadrature orders n_gh.

Acceptance quantity (PLAN section 5.1): the last two levels must satisfy
    |O_high - O_prev| / (1 + |O_high|) <= 1e-3
for M, Q, q and chi.  Iteration residual is NOT used as evidence here.

Usage (from the task directory):
    python scripts/run_precision.py --workers 6
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime

import numpy as np

import zt_common as Z

PREC_FIELDS = [
    "point_id", "kind", "condition", "level", "n_v", "n_u", "n_gh",
    "start_mode", "beta", "status", "iterations", "res_final",
    "M", "Qself", "qinter", "chi", "accuracy", "kappa", "lamAT", "wall_s",
]


# --------------------------------------------------------------------------
# finite-beta ladder
# --------------------------------------------------------------------------
def _finite_chain(job):
    from rs_core import Params, RSCore

    delta, dF, beta = job["delta"], job["dF"], job["beta"]
    rows = []
    x = np.array([job["M0"], job["qself0"], job["qint0"]], dtype=float)
    for lvl, (nv, nu) in enumerate(job["ladder"]):
        p = Params(m=job["m"], beta=beta, lam=job["lam"], tau=job["tau"],
                   alpha=job["alpha"], dF=dF, delta=delta, n_v=int(nv), n_u=int(nu))
        core = RSCore(p)
        t0 = time.time()
        if job.get("root_polish"):
            out = Z.solve_map_root(core, x, n_warm=int(job.get("root_warmup", 30)),
                                   maxfev=int(job.get("root_maxfev", 200)),
                                   tol=job["tol"])
        else:
            out = core._solve_once(x0=x, tol=job["tol"], max_iter=job["max_iter"],
                                   damping=job["damping"], anderson=job["anderson"])
        wall = time.time() - t0
        M, Qs, qi = (float(out.get("M", np.nan)), float(out.get("q", np.nan)),
                     float(out.get("Q", np.nan)))
        r, _ = Z.recheck_finite(core, [M, Qs, qi])
        rows.append(dict(
            point_id=job["point_id"], kind="finite", condition=f"beta={beta:g}",
            level=lvl, n_v=int(nv), n_u=int(nu), n_gh="", start_mode="warm_chain",
            beta=beta, status=out.get("status", "failed"),
            iterations=int(out.get("iterations", 0)), res_final=r,
            M=M, Qself=Qs, qinter=qi, chi=beta * (Qs - qi),
            accuracy=float(out.get("accuracy", np.nan)),
            kappa=float(out.get("kappa", np.nan)),
            lamAT=float(out.get("lamAT", np.nan)), wall_s=wall))
        if np.all(np.isfinite([M, Qs, qi])):
            x = np.array([M, Qs, qi])

    # cold start at the top level (branch-identity check)
    nv, nu = job["ladder"][-1]
    p = Params(m=job["m"], beta=beta, lam=job["lam"], tau=job["tau"],
               alpha=job["alpha"], dF=dF, delta=delta, n_v=int(nv), n_u=int(nu))
    core = RSCore(p)
    t0 = time.time()
    if job.get("root_polish"):
        out = Z.solve_map_root(core, np.array([0.3, 0.8, 0.1]),
                               n_warm=int(job.get("root_warmup", 30)),
                               maxfev=int(job.get("root_maxfev", 200)),
                               tol=job["tol"])
    else:
        out = core._solve_once(x0=np.array([0.3, 0.8, 0.1]), tol=job["tol"],
                               max_iter=job["max_iter"], damping=job["damping"],
                               anderson=job["anderson"])
    wall = time.time() - t0
    M, Qs, qi = (float(out.get("M", np.nan)), float(out.get("q", np.nan)),
                 float(out.get("Q", np.nan)))
    r, _ = Z.recheck_finite(core, [M, Qs, qi])
    rows.append(dict(
        point_id=job["point_id"], kind="finite", condition=f"beta={beta:g}",
        level=len(job["ladder"]), n_v=int(nv), n_u=int(nu), n_gh="",
        start_mode="cold_top", beta=beta, status=out.get("status", "failed"),
        iterations=int(out.get("iterations", 0)), res_final=r,
        M=M, Qself=Qs, qinter=qi, chi=beta * (Qs - qi),
        accuracy=float(out.get("accuracy", np.nan)),
        kappa=float(out.get("kappa", np.nan)),
        lamAT=float(out.get("lamAT", np.nan)), wall_s=wall))
    return rows


# --------------------------------------------------------------------------
# zero-T ladder
# --------------------------------------------------------------------------
def _zeroT_chain(job):
    from scipy.optimize import root as scipy_root
    from zero_T_tau import ZeroTTauSolver
    from zero_T_core import observables

    rows = []
    x = np.array([job["M0"], job["q0"], job["chi0"]], dtype=float)

    def evaluate(n_gh, start_mode, lvl, x0):
        solver = ZeroTTauSolver(m=job["m"], delta=job["delta"], alpha=job["alpha"],
                                dF=job["dF"], lam=job["lam"], tau=job["tau"],
                                use_gh=True, n_gh=int(n_gh))
        t0 = time.time()
        xs, conv, it, res_iter, obs = solver.solve(
            x0=x0, max_iter=job["max_iter"], tol=job["tol_iter"],
            damping=job["damping"], anderson=job["anderson"])
        if np.all(np.isfinite(xs)):
            def G(xv):
                F, _ = solver.saddle_map(np.asarray(xv, float))
                return F - np.asarray(xv, float) if (F is not None and np.all(np.isfinite(F))) \
                    else np.full(3, 1e6)
            sol = scipy_root(G, np.asarray(xs, float), method="hybr",
                             options={"maxfev": 200, "xtol": 1e-13})
            if sol.success and np.all(np.isfinite(sol.x)) and sol.x[1] > 0 and sol.x[2] > 0:
                xs = np.asarray(sol.x, float)
        F, obs2 = solver.saddle_map(np.asarray(xs, float))
        r = float(np.linalg.norm(F - xs) / (1.0 + np.linalg.norm(xs))) \
            if (F is not None and np.all(np.isfinite(F))) else np.inf
        M, q, chi = (float(xs[0]), float(xs[1]), float(xs[2]))
        if np.isfinite(r) and r <= Z.RES_TOL:
            ob = observables(M, q, chi, job["m"], job["delta"], job["dF"],
                             job["alpha"], job["lam"])
        else:
            ob = dict(accuracy=np.nan, kappa=np.nan)
        rows.append(dict(
            point_id=job["point_id"], kind="zeroT", condition="beta=inf",
            level=lvl, n_v="", n_u="", n_gh=int(n_gh), start_mode=start_mode,
            beta=np.inf, status=("converged" if r <= Z.RES_TOL else "unconverged"),
            iterations=int(it), res_final=r, M=M, Qself=q, qinter=q, chi=chi,
            accuracy=ob["accuracy"], kappa=ob["kappa"], lamAT=np.nan,
            wall_s=time.time() - t0))
        return xs

    for lvl, n_gh in enumerate(job["ladder"]):
        x = evaluate(n_gh, "warm_chain", lvl, x)
    evaluate(job["ladder"][-1], "cold_top", len(job["ladder"]),
             np.array([job["M0"] + 0.3, job["q0"] * 0.5, job["chi0"] * 0.5]))
    return rows


def parse():
    ap = argparse.ArgumentParser(description="quadrature-precision ladders")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tag", default="precision")
    ap.add_argument("--points", default=None)
    ap.add_argument("--betas", default=None)
    return ap.parse_args()


def main():
    args = parse()
    cfg = Z.load_config(args.config)
    prec = cfg["precision"]
    fin_ladder = [tuple(int(v) for v in lv) for lv in prec["finite_ladder"]]
    zt_ladder = [int(v) for v in prec["zeroT_ladder"]]
    betas = ([float(b) for b in args.betas.split(",")] if args.betas
             else [float(b) for b in prec["betas"]])
    points = cfg["points"]
    if args.points:
        keep = set(args.points.split(","))
        points = [p for p in points if p["id"] in keep]
    restarts = Z.make_restarts(int(cfg["n_restarts"]), int(cfg["restart_seed"]))
    base = {b["restart_id"]: b for b in restarts}
    anchor = int(prec["anchor_restart"])            # documented anchor restart

    fin_jobs, zt_jobs = [], []
    for pt in points:
        for beta in betas:
            b = base[anchor]
            fin_jobs.append(dict(
                b, point_id=pt["id"], delta=float(pt["delta"]), dF=float(pt["dF"]),
                beta=beta, alpha=float(cfg["fixed"]["alpha"]),
                m=float(cfg["fixed"]["m"]), lam=float(cfg["fixed"]["lam"]),
                tau=float(cfg["fixed"]["tau"]), ladder=fin_ladder,
                tol=float(cfg["solver"]["tol"]),
                max_iter=int(cfg["solver"]["max_iter"]),
                damping=float(cfg["solver"]["damping"]),
                anderson=int(cfg["solver"]["anderson"]),
                root_polish=bool(cfg["solver"].get("root_polish", False)),
                root_warmup=int(cfg["solver"].get("root_warmup", 30)),
                root_maxfev=int(cfg["solver"].get("root_maxfev", 200))))
        b = base[anchor]
        zt_jobs.append(dict(
            b, point_id=pt["id"], delta=float(pt["delta"]), dF=float(pt["dF"]),
            alpha=float(cfg["fixed"]["alpha"]), m=float(cfg["fixed"]["m"]),
            lam=float(cfg["fixed"]["lam"]), tau=float(cfg["fixed"]["tau"]),
            q0=float(b["qself0"]), ladder=zt_ladder,
            tol_iter=float(cfg["solver"]["tol_iter"]),
            max_iter=int(cfg["solver"]["max_iter"]),
            damping=float(cfg["solver"]["damping"]),
            anderson=int(cfg["solver"]["anderson"])))

    print(f"[precision] finite chains: {len(fin_jobs)} (ladder {fin_ladder}), "
          f"zeroT chains: {len(zt_jobs)} (ladder {zt_ladder}), "
          f"workers={args.workers}", flush=True)
    t0 = time.time()
    fin_rows = [r for ch in Z.run_jobs(_finite_chain, fin_jobs, workers=args.workers)
                for r in ch]
    zt_rows = [r for ch in Z.run_jobs(_zeroT_chain, zt_jobs, workers=args.workers)
               for r in ch]
    wall = time.time() - t0

    rows = fin_rows + zt_rows
    csv = Z.write_csv(Z.DATA / f"{args.tag}.csv", rows, PREC_FIELDS)
    print(f"[precision] wrote {csv} ({len(rows)} rows) in {wall:.1f}s", flush=True)

    # ---- convergence verdicts -------------------------------------------
    tol = float(prec["order_stability_tol"])
    lines = ["# Integral-precision (quadrature-order) check", "",
             f"script: scripts/run_precision.py   command: {' '.join(sys.argv)}",
             f"date: {datetime.now().isoformat(timespec='seconds')}",
             f"config: {args.config} (sha256 {Z.sha256_file(Z.CONFIG / args.config)})",
             f"acceptance: |O_high - O_prev| / (1 + |O_high|) <= {tol:g} "
             f"between the two highest ladder levels", ""]
    verdicts = []
    for pt in points:
        for cond in [f"beta={b:g}" for b in betas] + ["beta=inf"]:
            sub = [r for r in rows if r["point_id"] == pt["id"] and r["condition"] == cond]
            chain = sorted([r for r in sub if r["start_mode"] == "warm_chain"],
                           key=lambda r: r["level"])
            cold = [r for r in sub if r["start_mode"] == "cold_top"]
            if len(chain) < 2:
                continue
            a, b2 = chain[-2], chain[-1]
            worst, worst_obs = 0.0, ""
            for ob in ("M", "Qself", "qinter", "chi"):
                d = abs(b2[ob] - a[ob]) / (1.0 + abs(b2[ob]))
                if d > worst:
                    worst, worst_obs = d, ob
            ok = worst <= tol
            cold_d = (abs(cold[0]["M"] - b2["M"]) / (1.0 + abs(b2["M"]))) if cold else np.nan
            verdicts.append(dict(point_id=pt["id"], condition=cond,
                                 level_prev=f"{a['n_v']},{a['n_u']}" if a["kind"] == "finite" else f"n_gh={a['n_gh']}",
                                 level_high=f"{b2['n_v']},{b2['n_u']}" if b2["kind"] == "finite" else f"n_gh={b2['n_gh']}",
                                 worst_rel=worst, worst_obs=worst_obs, passed=ok,
                                 M_high=b2["M"], Q_high=b2["Qself"], q_high=b2["qinter"],
                                 chi_high=b2["chi"], res_high=b2["res_final"],
                                 cold_M_rel=cold_d))
            lines.append(f"* {pt['id']} {cond}: prev=({verdicts[-1]['level_prev']}) "
                         f"high=({verdicts[-1]['level_high']})  worst relative change "
                         f"{worst:.3e} in {worst_obs}  -> {'PASS' if ok else 'FAIL'}; "
                         f"cold-start top-level |dM|/(1+|M|)={cold_d:.2e}; "
                         f"res_final={b2['res_final']:.2e}")
    Z.dump_json(verdicts, Z.DATA / f"{args.tag}_verdicts.json")
    (Z.LOGS / ("precision_check_" + args.tag + ".md")).write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
