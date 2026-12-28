"""Analysis of the finite-beta / zero-temperature RS scan.

Reads ONLY saved data (data/finite_runs.csv, data/zeroT_runs.csv,
data/precision.csv) and writes

    data/branch_stats.csv     per (point, beta, branch) counts and statistics
    data/beta20_vs_zeroT.csv  beta = 20 deviations against the independently
                              solved zero-T reference
    data/precision_summary.csv quadrature-order changes vs the 1e-3 criterion
    data/figure_data.npz      everything make_figure.py needs (the figure is
                              then reproducible without re-running any solve)
    logs/analysis.md          human-readable summary

Conventions (main.tex): Q = self-overlap, q = inter-replica overlap,
chi = beta (Q - q).  Restarts are clustered in (M, Q, q, chi); because the
fixed-point map is deterministic, two restarts on the same branch agree to
solver precision, so any separation above CLUSTER_TOL is a distinct branch.

Representative values quoted for the temperature comparison come from ONE
accepted saddle (the cluster member with the smallest re-checked residual), not
from the restart mean; the restart mean and sample standard deviation are
reported alongside as descriptive statistics of the initialisation ensemble.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime

import numpy as np

import zt_common as Z

CLUSTER_TOL = 1e-6      # relative separation in (M, Q, q, chi) -> same branch
ZERO_REF_TOL = 0.05     # |reference| below this -> report absolute deviation
OBS = ("M", "Q", "q", "chi")
REP = {"M": "M", "Q": "Qself", "q": "qinter", "chi": "chi"}


def _f(row, key, default=np.nan):
    try:
        v = row[key]
    except (KeyError, TypeError):
        return default
    if v is None or v == "" or v == "nan":
        return default
    try:
        return float(v)
    except ValueError:
        return default


def _b(row, key):
    return str(row.get(key, "")).strip() in ("True", "true", "1", "1.0")


def load_runs(path, fields, text_fields=("run_id", "point_id", "status", "failure",
                                         "branch_raw")):
    rows = Z.read_csv(path)
    out = []
    for r in rows:
        d = {k: _f(r, k) for k in fields if k not in text_fields}
        for k in text_fields:
            d[k] = r.get(k, "")
        d["accepted"] = _b(r, "accepted")
        d["physical"] = _b(r, "physical")
        # zero-T rows: Q -> q at T = 0, so both overlaps carry the same value
        if "Qself" not in d:
            d["Qself"] = d.get("q", np.nan)
        if "qinter" not in d:
            d["qinter"] = d.get("q", np.nan)
        out.append(d)
    return out


def cluster(points, tol=CLUSTER_TOL):
    """Single-linkage clustering on normalised (M, Q, q, chi) separation."""
    n = len(points)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            a = np.array([points[i][REP[k]] for k in OBS])
            b = np.array([points[j][REP[k]] for k in OBS])
            denom = 1.0 + np.maximum(np.abs(a), np.abs(b))
            if np.max(np.abs(a - b) / denom) <= tol:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra
    labels, out = {}, []
    for i in range(n):
        r = find(i)
        labels.setdefault(r, len(labels))
        out.append(labels[r])
    return out


def branch_stats(runs, pid, beta, kind):
    """Cluster accepted runs of one (point, beta) and describe each branch."""
    acc = [r for r in runs if r["accepted"]]
    labs = cluster(acc) if acc else []
    fails = {}
    for r in runs:
        if not r["accepted"]:
            key = r["failure"] or r["status"] or "unknown"
            fails[key] = fails.get(key, 0) + 1
    rows = []
    for lab in sorted(set(labs)):
        grp = [r for r, l in zip(acc, labs) if l == lab]
        rep = min(grp, key=lambda r: r["res_final"])
        rec = dict(point_id=pid, kind=kind, beta=beta, branch=int(lab),
                   n_attempted=len(runs),
                   n_converged=sum(1 for r in runs if r["status"] == "converged"),
                   n_accepted=len(grp), n_failed=len(runs) - len(acc),
                   fail_types=";".join(f"{k}:{v}" for k, v in sorted(fails.items())),
                   rep_run_id=rep["run_id"], rep_res_final=rep["res_final"])
        for k in OBS:
            v = np.array([r[REP[k]] for r in grp])
            rec[f"rep_{k}"] = rep[REP[k]]
            rec[f"{k}_mean"] = float(v.mean())
            rec[f"{k}_std"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
            rec[f"{k}_min"] = float(v.min())
            rec[f"{k}_max"] = float(v.max())
        rec["accuracy"] = rep.get("accuracy", np.nan)
        rec["e0"] = rep.get("e0", np.nan)
        rec["kappa"] = rep.get("kappa", np.nan)
        rec["lamAT"] = rep.get("lamAT", np.nan)
        rows.append(rec)
    return rows, fails, len(acc), labs


def main():
    ap = argparse.ArgumentParser(description="analyse the RS beta / zero-T scan")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--finite", default="finite_runs.csv")
    ap.add_argument("--zerot", default="zeroT_runs.csv")
    ap.add_argument("--precision", default="precision.csv")
    ap.add_argument("--prefix", default="",
                    help="suffix for the output files (keeps parallel studies apart)")
    return ap.parse_args()


def run(args):
    cfg = Z.load_config(args.config)
    betas = [float(b) for b in cfg["betas"]]
    points = cfg["points"]
    fin = load_runs(Z.DATA / args.finite, Z.FINITE_FIELDS)
    zt = load_runs(Z.DATA / args.zerot, Z.ZEROT_FIELDS)
    prec = Z.read_csv(Z.DATA / args.precision)

    log = ["# Analysis of the RS temperature-convergence scan", "",
           f"script: scripts/analyze.py   date: {datetime.now().isoformat(timespec='seconds')}",
           f"inputs: data/{args.finite}, data/{args.zerot}, data/{args.precision}",
           f"cluster tolerance (relative, max over M/Q/q/chi): {CLUSTER_TOL:g}",
           f"acceptance threshold res_final <= {Z.RES_TOL:g}",
           f"deviation rule: relative when |reference| > {ZERO_REF_TOL}, else absolute",
           f"representative state: cluster member with smallest re-checked residual", ""]

    stats_rows = []
    for pt in points:
        pid = pt["id"]
        for beta in betas:
            runs = [r for r in fin if r["point_id"] == pid and abs(r["beta"] - beta) < 1e-9]
            rows, fails, nacc, labs = branch_stats(runs, pid, beta, "finite")
            stats_rows += rows
            log.append(f"* {pid} beta={beta:g}: attempted {len(runs)}, "
                       f"solver-converged {sum(1 for r in runs if r['status'] == 'converged')}, "
                       f"accepted {nacc}, branches {len(set(labs))}, "
                       f"failures {fails if fails else '{}'}")
            for r in rows:
                log.append(f"    - branch {r['branch']}: n={r['n_accepted']} "
                           f"rep={r['rep_run_id']} (res={r['rep_res_final']:.1e}) "
                           f"M={r['rep_M']:.10f} Q={r['rep_Q']:.10f} q={r['rep_q']:.10f} "
                           f"chi={r['rep_chi']:.10f}  sd(M)={r['M_std']:.2e} "
                           f"Acc={r['accuracy']:.6f} lamAT={r['lamAT']:.4g}")
    zt_rows = []
    for pt in points:
        pid = pt["id"]
        runs = [r for r in zt if r["point_id"] == pid]
        rows, fails, nacc, labs = branch_stats(runs, pid, float("inf"), "zeroT")
        zt_rows += rows
        log.append(f"* {pid} beta=inf: attempted {len(runs)}, accepted {nacc}, "
                   f"branches {len(set(labs))}, failures {fails if fails else '{}'}")
        for r in rows:
            log.append(f"    - branch {r['branch']}: n={r['n_accepted']} "
                       f"rep={r['rep_run_id']} (res={r['rep_res_final']:.1e}) "
                       f"M={r['rep_M']:.10f} q={r['rep_q']:.10f} chi={r['rep_chi']:.10f} "
                       f"Acc={r['accuracy']:.6f} kappa={r['kappa']:.6f}")
    all_stats = stats_rows + zt_rows
    Z.write_csv(Z.DATA / ("branch_stats" + args.prefix + ".csv"), all_stats,
                list(all_stats[0].keys()))

    # ---------------- beta = 20 against zero T ----------------
    b20 = float(cfg["beta_report"])
    dev_rows = []
    for pt in points:
        pid = pt["id"]
        s20 = [r for r in stats_rows if r["point_id"] == pid
               and abs(r["beta"] - b20) < 1e-9 and abs(r["rep_M"]) > 1e-3]
        s0 = [r for r in zt_rows if r["point_id"] == pid and abs(r["rep_M"]) > 1e-3]
        if not s20 or not s0:
            log.append(f"* {pid}: beta=20 vs zero-T comparison SKIPPED "
                       f"(no accepted nontrivial branch)")
            continue
        # Branch pairing: the beta = 20 branches are compared one at a time with
        # the SAME-temperature branch they are closest to in (M, q, chi).  With a
        # single branch at each temperature (the main study) this reduces to the
        # only possible pairing; where several branches coexist the distance is
        # recorded so that the reader can see how close the pair is, and branch
        # identity across temperature is NOT claimed (no continuation is used).
        n_br20 = len(s20)
        n_br0 = len(s0)
        for b in sorted(s0, key=lambda r: -r["n_accepted"]):
            def _dist(r, b=b):
                v = np.array([r["rep_M"], r["rep_q"], r["rep_chi"]])
                w = np.array([b["rep_M"], b["rep_q"], b["rep_chi"]])
                return float(np.max(np.abs(v - w) / (1.0 + np.maximum(np.abs(v),
                                                                     np.abs(w)))))
            a = min(s20, key=_dist)
            pair_d = _dist(a)
        rel = {}
        absdev = {}
        for k in OBS:
            ref, val = b[f"rep_{k}"], a[f"rep_{k}"]
            absdev[k] = abs(val - ref)
            rel[k] = absdev[k] / abs(ref) if abs(ref) > ZERO_REF_TOL else np.nan
        dacc = (a["accuracy"] - b["accuracy"]) * 100.0
        dev_rows.append(dict(
            point_id=pid, delta=pt["delta"], dF=pt["dF"], beta_report=b20,
            ref_run_beta20=a["rep_run_id"], ref_run_zeroT=b["rep_run_id"],
            pair_distance=pair_d, n_branches_beta20=n_br20, n_branches_zeroT=n_br0,
            M20=a["rep_M"], M0=b["rep_M"], dM=a["rep_M"] - b["rep_M"],
            relM=rel["M"], absM=absdev["M"],
            Q20=a["rep_Q"], Q0=b["rep_Q"], dQ=a["rep_Q"] - b["rep_Q"],
            relQ=rel["Q"], absQ=absdev["Q"],
            q20=a["rep_q"], q0=b["rep_q"], dq=a["rep_q"] - b["rep_q"],
            relq=rel["q"], absq=absdev["q"],
            chi20=a["rep_chi"], chi0=b["rep_chi"], dchi=a["rep_chi"] - b["rep_chi"],
            relchi=rel["chi"], abschi=absdev["chi"],
            Qminusq_beta20=a["rep_Q"] - a["rep_q"],
            chi_from_scaling=b20 * (a["rep_Q"] - a["rep_q"]),
            kappa20=a["kappa"], kappa0=b["kappa"], dkappa=a["kappa"] - b["kappa"],
            acc20=a["accuracy"], acc0=b["accuracy"], dacc_pp=dacc,
            n_accepted_beta20=a["n_accepted"], n_accepted_zeroT=b["n_accepted"],
            sd_M_beta20=a["M_std"], sd_q_beta20=a["q_std"],
            res_final_beta20=a["rep_res_final"], res_final_zeroT=b["rep_res_final"]))
        log.append(
            f"* {pid}: beta=20 vs zero T (representative saddles "
            f"{a['rep_run_id']} / {b['rep_run_id']}): "
            f"M {a['rep_M']:.8f} vs {b['rep_M']:.8f} (rel {rel['M']:.3e}); "
            f"Q {a['rep_Q']:.8f} vs q0 {b['rep_Q']:.8f} (rel {rel['Q']:.3e}); "
            f"q {a['rep_q']:.8f} (rel {rel['q']:.3e}); "
            f"chi {a['rep_chi']:.8f} vs {b['rep_chi']:.8f} (rel {rel['chi']:.3e}); "
            f"kappa {a['kappa']:.6f} vs {b['kappa']:.6f} (d={a['kappa']-b['kappa']:+.3e}); "
            f"Acc {a['accuracy']:.6f} vs {b['accuracy']:.6f} ({dacc:+.3f} pp); "
            f"pair distance {pair_d:.2e}; branches beta=20 / zero-T: "


        f"{n_br20} / {n_br0}")

    Z.write_csv(Z.DATA / ("beta20_vs_zeroT" + args.prefix + ".csv"), dev_rows,
                list(dev_rows[0].keys()) if dev_rows else ["point_id"])

    # ---------------- integral precision ----------------
    prec_rows = []
    for pt in points:
        pid = pt["id"]
        for cond in [f"beta={b:g}" for b in betas] + ["beta=inf"]:
            sub = [r for r in prec if r["point_id"] == pid and r["condition"] == cond
                   and r["start_mode"] == "warm_chain"]
            sub = sorted(sub, key=lambda r: float(r["level"]))
            if len(sub) < 2:
                continue
            a, b = sub[-2], sub[-1]
            def lvl(r):
                return f"n_v={r['n_v']},n_u={r['n_u']}" if r["n_v"] else f"n_gh={r['n_gh']}"
            worst, worst_obs = 0.0, ""
            per_obs = {}
            for k in OBS:
                va, vb = _f(a, REP[k]), _f(b, REP[k])
                d = abs(vb - va) / (1.0 + abs(vb))
                per_obs[k] = d
                if d > worst:
                    worst, worst_obs = d, k
            prec_rows.append(dict(point_id=pid, condition=cond,
                                  level_prev=lvl(a), level_high=lvl(b),
                                  worst_rel_change=worst, worst_observable=worst_obs,
                                  pass_1e3=bool(worst <= 1e-3),
                                  rel_M=per_obs["M"], rel_Q=per_obs["Q"],
                                  rel_q=per_obs["q"], rel_chi=per_obs["chi"],
                                  M_high=_f(b, "M"), Q_high=_f(b, "Qself"),
                                  q_high=_f(b, "qinter"), chi_high=_f(b, "chi"),
                                  res_final_high=_f(b, "res_final")))
    Z.write_csv(Z.DATA / ("precision_summary" + args.prefix + ".csv"), prec_rows,
                list(prec_rows[0].keys()) if prec_rows else ["point_id"])
    for r in prec_rows:
        dev = next((d for d in dev_rows if d["point_id"] == r["point_id"]), None)
        extra = ""
        if dev is not None and r["worst_rel_change"] > 0:
            ratios = {k: dev[f"rel{k}"] / r["worst_rel_change"]
                      for k in ("M", "Q", "q", "chi")}
            demanding = min(ratios, key=ratios.get)
            extra = ("; temperature deviation / quadrature change: "
                     + ", ".join(f"{k} {ratios[k]:.0f}x" for k in ("M", "Q", "q", "chi"))
                     + f" (most demanding: {demanding}, quadrature error is "
                     + f"{100.0 / ratios[demanding]:.1f}% of that deviation)")
        log.append(f"* {r['point_id']} {r['condition']}: {r['level_prev']} -> "
                   f"{r['level_high']} worst relative change "
                   f"{r['worst_rel_change']:.3e} ({r['worst_observable']}) -> "
                   f"{'PASS' if r['pass_1e3'] else 'FAIL'} at 1e-3{extra}")

    # ---------------- figure data ----------------
    data = dict(betas=np.array(betas), n_points=len(points),
                point_ids=np.array([p["id"] for p in points]),
                point_delta=np.array([float(p["delta"]) for p in points]),
                point_dF=np.array([float(p["dF"]) for p in points]))
    for i, pt in enumerate(points):
        pid = pt["id"]
        fin_pid = [r for r in fin if r["point_id"] == pid]
        M_all, Q_all, q_all, chi_all, bidx, ridx, res_all = [], [], [], [], [], [], []
        oM, oQ, oq, ochi, obidx, obranch = [], [], [], [], [], []
        oedges = [0]
        edges = [0]
        means = {k: [] for k in OBS}
        stds = {k: [] for k in OBS}
        n_att, n_acc, n_fail, n_triv = [], [], [], []
        for bi, beta in enumerate(betas):
            runs = [r for r in fin_pid if abs(r["beta"] - beta) < 1e-9]
            acc = [r for r in runs if r["accepted"]]
            labs = cluster(acc) if acc else []
            counts = {}
            for l in labs:
                counts[l] = counts.get(l, 0) + 1
            nontriv = [l for l in counts
                       if any(abs(r["M"]) > 1e-3 for r, ll in zip(acc, labs)
                              if ll == l)]
            # documented rule: the tracked branch is the most populated
            # nontrivial branch (ties broken by the lower cluster id)
            if nontriv:
                main_lab = max(nontriv, key=lambda l: (counts[l], -l))
            elif counts:
                main_lab = max(counts, key=lambda l: (counts[l], -l))
            else:
                main_lab = None
            grp = [r for r, l in zip(acc, labs) if l == main_lab] if labs else []
            n_att.append(len(runs)); n_acc.append(len(grp))
            n_fail.append(len(runs) - len(acc))
            n_triv.append(sum(1 for l, r in zip(labs, acc)
                              if abs(r["M"]) < 1e-3))
            for r in grp:
                M_all.append(r["M"]); Q_all.append(r["Qself"]); q_all.append(r["qinter"])
                chi_all.append(r["chi"]); bidx.append(bi)
                ridx.append(int(r.get("restart_id", -1)) if np.isfinite(r.get("restart_id", np.nan)) else -1)
                res_all.append(r["res_final"])
            edges.append(len(M_all))
            for r, l in zip(acc, labs):
                if l == main_lab:
                    continue
                oM.append(r["M"]); oQ.append(r["Qself"]); oq.append(r["qinter"])
                ochi.append(r["chi"]); obidx.append(bi); obranch.append(int(l))
            oedges.append(len(oM))
            for k in OBS:
                v = np.array([r[REP[k]] for r in grp])
                means[k].append(float(v.mean()) if len(v) else np.nan)
                stds[k].append(float(v.std(ddof=1)) if len(v) > 1 else np.nan)
        data[f"edges_{i}"] = np.array(edges)
        data[f"M_pts_{i}"] = np.array(M_all); data[f"Q_pts_{i}"] = np.array(Q_all)
        data[f"q_pts_{i}"] = np.array(q_all); data[f"chi_pts_{i}"] = np.array(chi_all)
        data[f"res_pts_{i}"] = np.array(res_all)
        data[f"beta_idx_{i}"] = np.array(bidx); data[f"restart_idx_{i}"] = np.array(ridx)
        # every accepted state of the point, regardless of branch: the plotting
        # script clusters these jointly across beta so that one branch can be
        # followed in temperature (per-beta labels are NOT comparable).
        aM, aQ, aq, achi, ab, ar, ares = [], [], [], [], [], [], []
        for bi, beta in enumerate(betas):
            runs = [r for r in fin_pid if abs(r["beta"] - beta) < 1e-9 and r["accepted"]]
            for r in runs:
                aM.append(r["M"]); aQ.append(r["Qself"]); aq.append(r["qinter"])
                achi.append(r["chi"]); ab.append(bi)
                ar.append(int(r.get("restart_id", -1))
                          if np.isfinite(r.get("restart_id", np.nan)) else -1)
                ares.append(r["res_final"])
        data[f"all_M_{i}"] = np.array(aM); data[f"all_Q_{i}"] = np.array(aQ)
        data[f"all_q_{i}"] = np.array(aq); data[f"all_chi_{i}"] = np.array(achi)
        data[f"all_beta_{i}"] = np.array(ab); data[f"all_restart_{i}"] = np.array(ar)
        data[f"all_res_{i}"] = np.array(ares)
        # zero-temperature branches (one entry per accepted branch)
        zall = [r for r in zt_rows if r["point_id"] == pid]
        data[f"zt_M_{i}"] = np.array([r["rep_M"] for r in zall])
        data[f"zt_q_{i}"] = np.array([r["rep_q"] for r in zall])
        data[f"zt_chi_{i}"] = np.array([r["rep_chi"] for r in zall])
        data[f"zt_n_{i}"] = np.array([r["n_accepted"] for r in zall])
        data[f"zt_e0_{i}"] = np.array([float(r["e0"]) if r.get("e0") not in ("", "nan")
                                       else np.nan for r in zall])
        data[f"edges_other_{i}"] = np.array(oedges)
        data[f"M_pts_other_{i}"] = np.array(oM); data[f"Q_pts_other_{i}"] = np.array(oQ)
        data[f"q_pts_other_{i}"] = np.array(oq); data[f"chi_pts_other_{i}"] = np.array(ochi)
        data[f"beta_idx_other_{i}"] = np.array(obidx)
        data[f"branch_other_{i}"] = np.array(obranch)
        for k in OBS:
            data[f"{k}_mean_{i}"] = np.array(means[k])
            data[f"{k}_std_{i}"] = np.array(stds[k])
        data[f"n_attempted_{i}"] = np.array(n_att)
        data[f"n_accepted_{i}"] = np.array(n_acc)
        data[f"n_failed_{i}"] = np.array(n_fail)
        data[f"n_trivial_{i}"] = np.array(n_triv)
        zr = [r for r in zt_rows if r["point_id"] == pid and abs(r["rep_M"]) > 1e-3]
        z = max(zr, key=lambda r: r["n_accepted"]) if zr else None
        for k in OBS:
            data[f"{k}0_{i}"] = np.array([z[f"rep_{k}"] if z else np.nan])
            data[f"{k}0_std_{i}"] = np.array([z[f"{k}_std"] if z else np.nan])
        dev = next((d for d in dev_rows if d["point_id"] == pid), None)
        # beta = 20 accuracy of the tracked branch even when no zero-T
        # counterpart exists (the deviation row is then absent)
        s20_rows = [r for r in stats_rows if r["point_id"] == pid
                    and abs(r["beta"] - b20) < 1e-9 and abs(r["rep_M"]) > 1e-3]
        acc20_fb = (max(s20_rows, key=lambda r: r["n_accepted"])["accuracy"]
                    if s20_rows else np.nan)
        if dev is None:
            for name, val in (("acc20", acc20_fb), ("acc0", np.nan),
                              ("kappa20", np.nan), ("kappa0", np.nan),
                              ("relM20", np.nan), ("relQ20", np.nan),
                              ("relq20", np.nan), ("relchi20", np.nan),
                              ("dacc20", np.nan), ("dkappa20", np.nan)):
                data[name + "_" + str(i)] = np.array([val])
        if dev is not None:
            for name, key in (("acc20", "acc20"), ("acc0", "acc0"),
                              ("kappa20", "kappa20"), ("kappa0", "kappa0"),
                              ("relM20", "relM"), ("relQ20", "relQ"),
                              ("relq20", "relq"), ("relchi20", "relchi"),
                              ("dacc20", "dacc_pp"), ("dkappa20", "dkappa")):
                data[f"{name}_{i}"] = np.array([dev[key]])
        data[f"prec_worst_{i}"] = np.array([
            next((r["worst_rel_change"] for r in prec_rows if r["point_id"] == pid
                  and r["condition"] == f"beta={b:g}"), np.nan) for b in betas]
            + [next((r["worst_rel_change"] for r in prec_rows if r["point_id"] == pid
                     and r["condition"] == "beta=inf"), np.nan)])
        data[f"chi_beta_{i}"] = np.array(
            [means["chi"][j] for j in range(len(betas))])
    # per-point integral-precision verdict (worst over the checked conditions)
    data["prec_point_worst"] = np.array([
        max([r["worst_rel_change"] for r in prec_rows if r["point_id"] == p["id"]]
            or [np.nan]) for p in points], dtype=float)
    data["prec_point_resolved"] = data["prec_point_worst"] <= 1e-3
    np.savez_compressed(Z.within(Z.DATA / ("figure_data" + args.prefix + ".npz")), **data)

    (Z.LOGS / ("analysis" + args.prefix + ".md")).write_text("\n".join(log) + "\n")
    print("\n".join(log))
    print("\nwrote data/branch_stats.csv, data/beta20_vs_zeroT.csv, "
          "data/precision_summary.csv, data/figure_data.npz")
    return 0


if __name__ == "__main__":
    sys.exit(run(main()))
