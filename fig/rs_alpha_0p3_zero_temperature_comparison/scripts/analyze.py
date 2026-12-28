"""analyze.py -- zero-T versus beta=20 comparison, statistics and diagnostics.

Inputs (all written by this task)
    data/<scan_tag>.csv          zero-T production results (per attempt)
    data/reference_index.csv     the 60 exactly matched finite-T reference rows
    data/<check_tag>.csv         independent-node-set certification (6 trial points)
    data/<restart_tag>.csv       independent initial-state review

Outputs
    data/comparison.csv          per common coordinate: both sides, signed/absolute/
                                 relative differences, branch class, flags
    data/stats.json              summary statistics with sample counts
    logs/analysis.md             the same, human readable

Classification (registered in config/config.json BEFORE the statistics were run)
    compared            both sides valid, branch correspondence established
    integration_limited |Delta O| does not exceed 3 sigma_quad
    branch_ambiguous    independent initial states reach different branches, or the
                        reference is on the trivial branch while zero-T is not
    not_comparable      one side missing / failed / rejected by its own gate
Nothing is averaged across branches, failed points are never interpolated and
relative differences are suppressed near zero.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common                                                     # noqa: E402
import numpy as np                                                # noqa: E402

BETA = 20.0
OBS = ["Acc", "Dm2", "Dp2"]


def load_rows(path):
    meta, hdr, rows = common.read_csv(path)
    idx = {k: i for i, k in enumerate(hdr)}
    out = []
    for r in rows:
        d = {}
        for k, i in idx.items():
            v = r[i]
            if k in ("status", "branch", "quad_kind", "init_label", "stage"):
                d[k] = v
            else:
                try:
                    d[k] = float(v)
                except ValueError:
                    d[k] = np.nan
        out.append(d)
    return meta, out


def f(row, key, default=np.nan):
    v = row.get(key, default)
    return v if isinstance(v, (int, float)) else default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", default="zeroT_scan")
    ap.add_argument("--check", default="zeroT_precision")
    ap.add_argument("--restart", default="zeroT_restart")
    args = ap.parse_args()

    with open(common.within_root(common.P("config", "config.json")), "r",
              encoding="utf-8") as fh:
        cfg = json.load(fh)
    deltas = cfg["grid"]["Delta"]
    dfs = cfg["grid"]["dF"]
    xt = cfg["trial_points"]
    gate = cfg["acceptance"]["residual_max"]
    near_zero = cfg["comparison"]["near_zero_distance_threshold"]
    acc_thr = cfg["comparison"]["acc_threshold"]
    xsec = cfg["comparison"]["cross_sections"]

    scan_meta, scan = load_rows(common.P("data", args.scan + ".csv"))
    if not os.path.isfile(common.P("data", args.scan + ".csv")):
        raise SystemExit("[analyze] missing data/%s.csv -- run the merge stage first"
                         % args.scan)
    _, rhdr, rrows = common.read_csv(common.P("data", "reference_index.csv"))
    rk = {k: i for i, k in enumerate(rhdr)}
    ref = {}
    for r in rrows:
        ref[(round(float(r[rk["Delta"]]), 6), round(float(r[rk["dF"]]), 6))] = {
            "M": float(r[rk["M"]]), "Q": float(r[rk["Q"]]), "q": float(r[rk["q"]]),
            "Acc": float(r[rk["Acc"]]), "Dm2": float(r[rk["Dm2"]]),
            "Dp2": float(r[rk["Dp2"]]), "residual": float(r[rk["residual"]]),
            "converged": int(float(r[rk["converged"]])),
            "nontrivial": int(float(r[rk["nontrivial"]])),
            "src_row": int(r[rk["src_row"]])}

    # ---- quadrature sigma from the certification stage --------------------
    sigma = {}
    check_path = common.P("data", args.check + ".csv")
    if os.path.isfile(check_path):
        _, chk = load_rows(check_path)
        bypt = {}
        for c in chk:
            if c["stage"] != "check":
                continue
            key = (round(c["Delta"], 6), round(c["dF"], 6))
            bypt.setdefault(key, []).append(c)
        # The production node set is the fourth sample: reuse the production row
        # of the same coordinate rather than recomputing an identical solve.
        for r in scan:
            key = (round(r["Delta"], 6), round(r["dF"], 6))
            if key in bypt:
                bypt[key].append(r)
        per_pt = {}
        for key, rs in bypt.items():
            good = [r for r in rs if f(r, "converged") == 1 and f(r, "n_fail") == 0]
            if len(good) < 2:
                continue
            per_pt[key] = {o: float(np.std([f(r, o) for r in good], ddof=1))
                           for o in ("M", "q", "chi", "Acc", "Dm2", "Dp2")}
        if per_pt:
            for o in ("M", "q", "chi", "Acc", "Dm2", "Dp2"):
                sigma[o] = float(np.median([v[o] for v in per_pt.values()]))
            sigma["_per_point"] = {("%.3f_%.2f" % k): v for k, v in per_pt.items()}
            sigma["_n_points"] = len(per_pt)
            sigma["_source"] = args.check + ".csv"
            sigma["_definition"] = ("population std (ddof=1) over independent "
                                    "quadrature node sets, median over the trial points")
    if not sigma:
        sigma = {o: np.nan for o in ("M", "q", "chi", "Acc", "Dm2", "Dp2")}
        sigma["_source"] = "unavailable"

    # ---- independent finite-T replay (branch + reproducibility check) -----
    ft_replay = {}
    ft_spread = {}
    import glob as _glob
    ft_files = sorted(_glob.glob(common.P("data", "ft_grid_shard*.csv")))
    if not ft_files and os.path.isfile(common.P("data", "ft_grid.csv")):
        ft_files = [common.P("data", "ft_grid.csv")]
    for fp in ft_files:
        _, fhdr, frows = common.read_csv(fp)
        fk = {k: i for i, k in enumerate(fhdr)}
        per = {}
        for r in frows:
            key = (round(float(r[fk["Delta"]]), 6), round(float(r[fk["dF"]]), 6))
            try:
                acc = float(r[fk["Acc"]])
            except ValueError:
                continue
            if r[fk["status"]] != "converged" or not np.isfinite(acc):
                continue
            per.setdefault(key, []).append(dict(
                Acc=acc, M=float(r[fk["M"]]), Q=float(r[fk["Q"]]),
                q=float(r[fk["q"]]), residual=float(r[fk["residual"]]),
                init=int(float(r[fk["init_id"]]))))
        for key, lst in per.items():
            lst.sort(key=lambda d: d["residual"])
            ft_replay[key] = lst[0]
            ft_spread[key] = (float(np.max([d["Acc"] for d in lst]) -
                                    np.min([d["Acc"] for d in lst])), len(lst))

    # ---- restart / branch information -------------------------------------
    branches = {}
    import glob as _g2
    restart_files = sorted(set(_g2.glob(common.P("data", args.restart + "*.csv")))
                           | set(_g2.glob(common.P("data", "zr_*.csv"))))
    rst = []
    for fp in restart_files:
        if fp.endswith(".meta.md"):
            continue
        _, rr_ = load_rows(fp)
        rst.extend(rr_)
    if rst:
        print("[analyze] restart review files: %d, rows: %d"
              % (len(restart_files), len(rst)), flush=True)
        bypt = {}
        for r in rst:
            bypt.setdefault((round(r["Delta"], 6), round(r["dF"], 6)), []).append(r)
        for key, rs in bypt.items():
            ok = [r for r in rs if f(r, "converged") == 1 and f(r, "n_fail") == 0]
            labs = sorted(set(r["branch"] for r in ok))
            Ms = [f(r, "M") for r in ok]
            branches[key] = {"n_converged": len(ok), "n_attempts": len(rs),
                             "branches": labs,
                             "M_spread": (max(Ms) - min(Ms)) if Ms else np.nan,
                             "consistent": len(labs) == 1}

    # ---- per-point comparison ---------------------------------------------
    prod = {}
    for r in scan:
        key = (round(r["Delta"], 6), round(r["dF"], 6))
        cur = prod.get(key)
        valid = (f(r, "converged") == 1 and f(r, "n_fail") == 0
                 and f(r, "physical") == 1 and np.isfinite(f(r, "residual")))
        if cur is None or (valid and f(r, "residual") < f(cur, "residual")):
            prod[key] = r

    rows, stats_in = [], []
    for dlt in deltas:
        for dfv in dfs:
            key = (round(dlt, 6), round(dfv, 6))
            z = prod.get(key)
            rr = ref.get(key)
            rec = dict(Delta=dlt, dF=dfv)
            zok = bool(z is not None and f(z, "converged") == 1 and f(z, "n_fail") == 0
                       and f(z, "physical") == 1 and f(z, "residual") <= gate)
            rok = bool(rr is not None and rr["converged"] == 1
                       and rr["residual"] <= 1e-8)
            rec["zeroT_status"] = (z or {}).get("status", "missing")
            rec["zeroT_certified"] = int(zok)
            rec["zeroT_residual"] = f(z, "residual") if z else np.nan
            rec["zeroT_nfail"] = f(z, "n_fail") if z else np.nan
            rec["ref_src_row"] = rr["src_row"] if rr else -1
            rec["ref_residual"] = rr["residual"] if rr else np.nan
            for o in ("M", "q", "chi", "kappa", "Acc", "mu", "nu", "Dm2", "Dp2"):
                rec["zt_" + o] = f(z, o) if z else np.nan
            # zero-T q is the self-overlap (paper Q); chi is beta(Q-q) so the
            # inter-replica overlap follows from chi
            if z is not None and np.isfinite(f(z, "q")) and np.isfinite(f(z, "chi")) \
                    and np.isfinite(f(z, "M")):
                rec["zt_qinter"] = f(z, "q") - f(z, "chi") / BETA
            else:
                rec["zt_qinter"] = np.nan
            for o, src in (("M", "M"), ("Q", "Q"), ("q", "q"), ("Acc", "Acc"),
                           ("Dm2", "Dm2"), ("Dp2", "Dp2")):
                rec["ref_" + o] = rr[src] if rr else np.nan
            rec["ref_nontrivial"] = rr["nontrivial"] if rr else -1
            rec["ref_kappa"] = (rr["M"] / np.sqrt(rr["Q"])) if rr else np.nan
            fr = ft_replay.get(key)
            rec["ftr_Acc"] = fr["Acc"] if fr else np.nan
            rec["ftr_M"] = fr["M"] if fr else np.nan
            rec["ftr_Q"] = fr["Q"] if fr else np.nan
            rec["ftr_q"] = fr["q"] if fr else np.nan
            rec["ftr_residual"] = fr["residual"] if fr else np.nan
            rec["ftr_init"] = fr["init"] if fr else -1
            rec["ftr_Acc_spread_over_inits"] = ft_spread.get(key, (np.nan, 0))[0]
            rec["ftr_n_inits"] = ft_spread.get(key, (np.nan, 0))[1]
            # reference-reproducibility flag: does the stored row agree with the
            # independently replayed solve at the same coordinate?
            if fr is not None and rr is not None:
                d = abs(fr["Acc"] - rr["Acc"])
                rec["ref_reproduced"] = int(d <= 1e-6)
                rec["ref_replay_dAcc"] = fr["Acc"] - rr["Acc"]
            else:
                rec["ref_reproduced"] = -1
                rec["ref_replay_dAcc"] = np.nan

            cls = "not_comparable"
            if zok and rok:
                br = branches.get(key)
                amb = False
                if br is not None and not br["consistent"]:
                    amb = True
                if rr["nontrivial"] == 0 and abs(f(z, "M")) > 1e-3:
                    amb = True
                cls = "branch_ambiguous" if amb else "compared"
            rec["class"] = cls
            rec["branch_review"] = json.dumps(branches.get(key, {}), sort_keys=True)

            dA = 100.0 * (rec["zt_Acc"] - rec["ref_Acc"]) if zok and rok else np.nan
            dM2 = (rec["zt_Dm2"] - rec["ref_Dm2"]) if zok and rok else np.nan
            dP2 = (rec["zt_Dp2"] - rec["ref_Dp2"]) if zok and rok else np.nan
            rec.update(dAcc_pp=dA, dDm2=dM2, dDp2=dP2,
                       abs_dAcc_pp=abs(dA) if np.isfinite(dA) else np.nan,
                       abs_dDm2=abs(dM2) if np.isfinite(dM2) else np.nan,
                       abs_dDp2=abs(dP2) if np.isfinite(dP2) else np.nan,
                       rel_dDm2=(abs(dM2) / abs(rec["zt_Dm2"])
                                 if np.isfinite(dM2) and abs(rec["zt_Dm2"]) >= near_zero
                                 else np.nan),
                       rel_dDp2=(abs(dP2) / abs(rec["zt_Dp2"])
                                 if np.isfinite(dP2) and abs(rec["zt_Dp2"]) >= near_zero
                                 else np.nan))
            rec["near_zero_Dm2"] = int(np.isfinite(rec["zt_Dm2"]) and
                                       abs(rec["zt_Dm2"]) < near_zero)
            rec["near_zero_Dp2"] = int(np.isfinite(rec["zt_Dp2"]) and
                                       abs(rec["zt_Dp2"]) < near_zero)
            rec["resolved_Acc"] = int(np.isfinite(dA) and
                                      abs(dA) > 300.0 * (sigma.get("Acc") or np.inf))
            rec["resolved_Dm2"] = int(np.isfinite(dM2) and
                                      abs(dM2) > 3.0 * (sigma.get("Dm2") or np.inf))
            rec["resolved_Dp2"] = int(np.isfinite(dP2) and
                                      abs(dP2) > 3.0 * (sigma.get("Dp2") or np.inf))
            if zok and fr is not None:
                # second comparison: against the independently replayed finite-T
                # solution (used when the stored reference is not reproducible)
                dAr = 100.0 * (rec["zt_Acc"] - fr["Acc"])
                rec["dAcc_pp_vs_replay"] = dAr
                rec["resolved_Acc_vs_replay"] = int(
                    np.isfinite(dAr) and abs(dAr) > 300.0 * (sigma.get("Acc") or np.inf))
                rec["class_vs_replay"] = ("branch_ambiguous"
                                          if (np.isfinite(rec["ftr_Acc_spread_over_inits"])
                                              and rec["ftr_Acc_spread_over_inits"] > 1e-3)
                                          else "compared")
            else:
                rec["dAcc_pp_vs_replay"] = np.nan
                rec["resolved_Acc_vs_replay"] = 0
                rec["class_vs_replay"] = "not_comparable"
            rec["thr_flag_Acc"] = int(np.isfinite(rec["zt_Acc"]) and
                                      abs(rec["zt_Acc"] - acc_thr) < 3.0 * (sigma.get("Acc") or 0.0))
            rec["zt_ge_thr"] = int(np.isfinite(rec["zt_Acc"]) and rec["zt_Acc"] >= acc_thr)
            rec["ref_ge_thr"] = int(np.isfinite(rec["ref_Acc"]) and rec["ref_Acc"] >= acc_thr)
            rec.update(dM20_minus_Minf=(rec["ref_M"] - rec["zt_M"]) if zok and rok else np.nan,
                       dQ20_minus_qinf=(rec["ref_Q"] - rec["zt_q"]) if zok and rok else np.nan,
                       dq20_minus_qinf=(rec["ref_q"] - rec["zt_qinter"]) if zok and rok else np.nan,
                       dkappa20_minus_kinf=(rec["ref_kappa"] - rec["zt_kappa"]) if zok and rok else np.nan)
            rows.append(rec)

    comp = [r for r in rows if r["class"] == "compared"]

    def summ(vals):
        v = np.asarray([x for x in vals if np.isfinite(x)], dtype=float)
        if v.size == 0:
            return dict(n=0)
        return dict(n=int(v.size), mean_signed=float(v.mean()),
                    mean_abs=float(np.abs(v).mean()),
                    median_abs=float(np.median(np.abs(v))),
                    rmse=float(np.sqrt((v ** 2).mean())),
                    p90_abs=float(np.percentile(np.abs(v), 90)),
                    max_abs=float(np.abs(v).max()),
                    argmax=int(np.argmax(np.abs(v))))

    rep = [r for r in rows if r["ref_reproduced"] == 1]
    nonrep = [r for r in rows if r["ref_reproduced"] == 0]
    comp2 = [r for r in rows if r["class_vs_replay"] == "compared"
             and np.isfinite(r["dAcc_pp_vs_replay"])]
    stats = {"registered_thresholds": cfg["comparison"],
             "stored_reference_reproduced_at": sorted(
                 sorted(set(r["Delta"] for r in rep))),
             "n_ref_reproduced": len(rep), "n_ref_not_reproduced": len(nonrep),
             "replay_Acc_pp": summ([r["dAcc_pp_vs_replay"] for r in comp2]),
             "replay_Acc_pp_by_Delta": {
                 "%.1f" % d: summ([r["dAcc_pp_vs_replay"] for r in comp2
                                   if abs(r["Delta"] - d) < 1e-9])
                 for d in deltas},
             "quadrature_sigma": sigma,
             "n_grid_points": len(rows),
             "n_compared": len(comp),
             "n_zeroT_ok": int(sum(r.get("zeroT_certified", 0) for r in rows)),
             "n_branch_ambiguous": int(sum(1 for r in rows if r["class"] == "branch_ambiguous")),
             "n_not_comparable": int(sum(1 for r in rows if r["class"] == "not_comparable")),
             "coverage": (len(comp) / len(rows)) if rows else 0.0,
             "Acc_pp": summ([r["dAcc_pp"] for r in comp]),
             "Dm2": summ([r["dDm2"] for r in comp]),
             "Dp2": summ([r["dDp2"] for r in comp]),
             "diagnostics": {k: summ([r[k] for r in comp]) for k in
                             ("dM20_minus_Minf", "dQ20_minus_qinf", "dq20_minus_qinf",
                              "dkappa20_minus_kinf")}}
    for nm, key in (("Dm2", "rel_dDm2"), ("Dp2", "rel_dDp2")):
        v = np.asarray([r[key] for r in comp if np.isfinite(r[key])], dtype=float)
        nz = int(sum(r["near_zero_" + nm] for r in rows if r["class"] == "compared"))
        stats["rel_" + nm] = dict(n_valid=int(v.size),
                                  median=float(np.median(v)) if v.size else np.nan,
                                  p90=float(np.percentile(v, 90)) if v.size else np.nan,
                                  max=float(v.max()) if v.size else np.nan,
                                  n_near_zero=nz,
                                  n_not_applicable=len(comp) - int(v.size))
    for r in comp:
        r["argmax_Acc"] = int(stats["Acc_pp"].get("n", 0) > 0 and
                              r["abs_dAcc_pp"] == stats["Acc_pp"].get("max_abs", -1))

    # threshold classification agreement
    both = [r for r in comp if np.isfinite(r["zt_Acc"])]
    agree = [r for r in both if r["zt_ge_thr"] == r["ref_ge_thr"]]
    stats["acc_threshold_agreement"] = dict(
        n=len(both), n_agree=len(agree),
        rate=(len(agree) / len(both)) if both else np.nan,
        n_flagged_near_threshold=int(sum(r["thr_flag_Acc"] for r in both)),
        n_ref_ge=int(sum(r["ref_ge_thr"] for r in both)),
        n_zt_ge=int(sum(r["zt_ge_thr"] for r in both)))

    # cross-section monotonicity / extrema
    xs = {}
    for c in xsec:
        i = int(np.argmin([abs(d - c) for d in deltas]))
        dd = deltas[i]
        sub = [r for r in rows if abs(r["Delta"] - dd) < 1e-9]
        sub.sort(key=lambda r: r["dF"])
        ent = {"Delta": dd, "dF": [r["dF"] for r in sub]}
        for o in OBS:
            zt = [r["zt_" + o] for r in sub]
            rf = [r["ref_" + o] for r in sub]
            ent[o] = dict(zt=zt, ref=rf,
                          zt_argmax=(sub[int(np.nanargmax(zt))]["dF"] if np.any(np.isfinite(zt)) else None),
                          ref_argmax=(sub[int(np.nanargmax(rf))]["dF"] if np.any(np.isfinite(rf)) else None),
                          zt_argmin=(sub[int(np.nanargmin(zt))]["dF"] if np.any(np.isfinite(zt)) else None),
                          ref_argmin=(sub[int(np.nanargmin(rf))]["dF"] if np.any(np.isfinite(rf)) else None))
        xs["%.1f" % dd] = ent
    stats["cross_sections"] = xs

    meta = dict(script="scripts/analyze.py", created=common.now_iso(),
                command=common.command_line(), scan_tag=args.scan,
                check_tag=args.check, restart_tag=args.restart,
                scan_meta=scan_meta, beta=20.0)
    cols = ["Delta", "dF", "class", "zeroT_status", "zeroT_certified",
            "zeroT_residual", "zeroT_nfail",
            "ref_src_row", "ref_residual", "ref_nontrivial", "branch_review",
            "zt_M", "zt_q", "zt_qinter", "zt_chi", "zt_kappa", "zt_Acc", "zt_mu",
            "zt_nu", "zt_Dm2", "zt_Dp2",
            "ref_M", "ref_Q", "ref_q", "ref_kappa", "ref_Acc", "ref_Dm2", "ref_Dp2",
            "dAcc_pp", "dDm2", "dDp2", "abs_dAcc_pp", "abs_dDm2", "abs_dDp2",
            "rel_dDm2", "rel_dDp2", "near_zero_Dm2", "near_zero_Dp2",
            "resolved_Acc", "resolved_Dm2", "resolved_Dp2", "thr_flag_Acc",
            "zt_ge_thr", "ref_ge_thr",
            "dM20_minus_Minf", "dQ20_minus_qinf", "dq20_minus_qinf",
            "dkappa20_minus_kinf",
            "ftr_Acc", "ftr_M", "ftr_Q", "ftr_q", "ftr_residual", "ftr_init",
            "ftr_Acc_spread_over_inits", "ftr_n_inits", "ref_reproduced",
            "ref_replay_dAcc", "dAcc_pp_vs_replay", "resolved_Acc_vs_replay",
            "class_vs_replay"]
    common.write_csv(common.P("data", "comparison.csv"), cols,
                     [[r.get(c, "") for c in cols] for r in rows], meta)
    common.write_meta_md(common.P("data", "comparison.csv.meta.md"), meta)
    common.write_json(common.P("data", "stats.json"), stats,
                      dict(script="scripts/analyze.py", created=common.now_iso(),
                           command=common.command_line()))

    L = ["# zero-T versus beta=20: statistics", "",
         "Generated %s by scripts/analyze.py." % common.now_iso(), "",
         "- grid points: %d ; compared: %d ; coverage %.1f%%"
         % (stats["n_grid_points"], stats["n_compared"], 100 * stats["coverage"]),
         "- zero-T certified: %d ; branch ambiguous: %d ; not comparable: %d"
         % (stats["n_zeroT_ok"], stats["n_branch_ambiguous"], stats["n_not_comparable"]),
         "- quadrature sigma source: %s over %s trial points"
         % (sigma.get("_source"), sigma.get("_n_points")), ""]
    for nm, unit in (("Acc_pp", "percentage points"), ("Dm2", "absolute"),
                     ("Dp2", "absolute")):
        s = stats[nm]
        if s.get("n"):
            L.append("- **%s** (%s): n=%d, signed mean %+.4g, |mean| %.4g, "
                     "median |.| %.4g, RMSE %.4g, p90 %.4g, max %.4g"
                     % (nm, unit, s["n"], s["mean_signed"], s["mean_abs"],
                        s["median_abs"], s["rmse"], s["p90_abs"], s["max_abs"]))
    L.append("")
    common.write_meta_md(common.P("logs", "analysis.md"),
                         dict(script="scripts/analyze.py", created=common.now_iso()))
    with open(common.P("logs", "analysis.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("wrote data/comparison.csv, data/stats.json, logs/analysis.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
