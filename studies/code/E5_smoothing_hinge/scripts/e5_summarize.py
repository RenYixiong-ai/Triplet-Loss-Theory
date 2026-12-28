"""e5_summarize.py -- E5 (R2-Q8) derived tables from the production runs.

Reads (only existing files):
  data/processed/E5_smoothing_hinge/2026-11-19_main.csv      tau scan (merged)
  data/processed/E5_smoothing_hinge/2026-11-19_exact.csv     exact hinge (merged)
  data/processed/E5_smoothing_hinge/2026-11-19_certify.csv   certification (merged)
  data/processed/E5_smoothing_hinge/2026-11-19_btsplit.csv   beta/tau split (merged)
  data/processed/E2_zero_temperature/comparison_recomputed.csv   (anchors)
  data/processed/E2_zero_temperature/ladder_summary_2026-11-18.csv (tau=0.25 beta rows)

Writes into data/processed/E5_smoothing_hinge/2026-11-19_summary/:
  tau_sensitivity.csv, exact_vs_smalltau.csv, certify_summary.csv,
  btsplit_summary.csv, anchor_report.csv, dF0_report.csv, digest.json

Usage:
  python scripts/e5_summarize.py
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import sys

import numpy as np

import e5_io as IO

TAG = "2026-11-19"
OUT = IO.data_path("2026-11-19_summary")
OBS = ["M", "q", "chi", "kappa", "Acc", "Dm2", "Dp2"]


def _f(x):
    try:
        v = float(x)
        return v if v == v else np.nan
    except Exception:
        return np.nan


def read_merged(name):
    p = IO.data_path(name + ".csv")
    if not os.path.exists(p):
        return None, []
    _, rows = IO.read_csv(p)
    return p, rows


def read_all(name, extra_names):
    """merged file + optional rescue files (same FIELDS layout)."""
    p, rows = read_merged(name)
    for extra in extra_names:
        ep = IO.data_path(extra + ".csv")
        if os.path.exists(ep):
            _, erows = IO.read_csv(ep)
            rows = rows + erows
    return p, rows


def main():
    IO.ensure_dir(OUT)
    digest = {}

    main_p, main = read_all(TAG + "_main", [TAG + "_rescue"])
    ex_p, ex = read_all(TAG + "_exact", [TAG + "_exact_rescue"])
    cr_p, cr = read_merged(TAG + "_certify")
    bt_p, bt = read_merged(TAG + "_btsplit")
    digest["inputs"] = {k: (IO.rel(v) if v else None)
                        for k, v in (("main", main_p), ("exact", ex_p),
                                     ("certify", cr_p), ("btsplit", bt_p))}
    digest["note_anchor"] = ("anchor report recomputed from merged rows against "
                             "comparison_recomputed.csv with the corrected "
                             "per-row alpha keying; the anchor_ok/anchor_d* "
                             "columns inside the raw shard CSVs were computed by "
                             "a pre-fix loader (wrong alpha keying) and are NOT "
                             "used anywhere.")

    # ---- converged production rows (one per (Delta,dF,tau)) ----------------
    conv = {}
    for r in main:
        if r.get("converged") != "1":
            continue
        key = (r["Delta"], r["dF"], r["tau"])
        if key not in conv or _f(r["residual"]) < _f(conv[key]["residual"]):
            conv[key] = r
    digest["n_converged_main"] = len(conv)
    digest["n_rows_main"] = len(main)

    # ---- tau sensitivity table ----------------------------------------------
    tau_rows = []
    for (D, f) in sorted({(k[0], k[1]) for k in conv}):
        row = dict(Delta=D, dF=f)
        for tau in ("0.5", "0.25", "0.1", "0.05", "0.02"):
            r = conv.get((D, f, tau))
            for o in OBS:
                row["%s_t%s" % (o, tau)] = _f(r[o]) if r else np.nan
            row["conv_t%s" % tau] = (r["converged"] if r else "")
            row["res_t%s" % tau] = (_f(r["residual"]) if r else np.nan)
        for o in OBS:
            a, b = row["%s_t0.25" % o], row["%s_t0.02" % o]
            if a == a and b == b and abs(b) > 0:
                row["rel_%s_025_002" % o] = (a - b) / abs(b)
            else:
                row["rel_%s_025_002" % o] = np.nan
        tau_rows.append(row)
    hdr = ["Delta", "dF"]
    for tau in ("0.5", "0.25", "0.1", "0.05", "0.02"):
        hdr += ["%s_t%s" % (o, tau) for o in OBS]
        hdr += ["conv_t%s" % tau, "res_t%s" % tau]
    hdr += ["rel_%s_025_002" % o for o in OBS]
    IO.write_csv(os.path.join(OUT, "tau_sensitivity.csv"), hdr, tau_rows, None)
    digest["tau_sensitivity_rows"] = len(tau_rows)

    # ---- anchor report (recomputed from scratch: the per-row anchor columns
    # in the raw shard CSVs were computed by the buggy pre-fix loader for some
    # shards and are NOT trusted) -----------------------------------------------
    anch = {}
    a_p = IO.repo_path("studies",
                       "data", "processed", "E2_zero_temperature",
                       "comparison_recomputed.csv")
    if os.path.exists(a_p):
        _, a_rows = IO.read_csv(a_p)
        cols = {"M": "M_inf", "q": "q_inf", "Acc": "Acc_inf"}
        for r in a_rows:
            try:
                k = (round(float(r["alpha"]), 4), round(float(r["Delta"]), 4),
                     round(float(r["dF"]), 4))
                tag = "E2" if str(r.get("source", "")).startswith("E2") else "legacy"
                anch[k] = (float(r[cols["M"]]), float(r[cols["q"]]),
                           float(r[cols["Acc"]]), tag)
            except Exception:
                continue
    anch_rows = []
    for r in main:
        if r.get("converged") != "1" or r["tau"] != "0.25":
            continue
        k = (round(float(r["alpha"]), 4), round(float(r["Delta"]), 4),
             round(float(r["dF"]), 4))
        a = anch.get(k)
        if a is None:
            continue
        aM, aq, aA, atag = a
        dM, dq, dA = _f(r["M"]) - aM, _f(r["q"]) - aq, _f(r["Acc"]) - aA
        if atag != "E2":
            ok = "legacy_ref"
        else:
            worst = max(abs(dM), abs(dq), abs(dA))
            ok = "PASS" if worst <= 1e-6 else ("LOOSE" if worst <= 1e-4 else "FAIL")
        anch_rows.append(dict(Delta=r["Delta"], dF=r["dF"], anchor_ok=ok,
                              dM=dM, dq=dq, dAcc=dA))
    IO.write_csv(os.path.join(OUT, "anchor_report.csv"),
                 ["Delta", "dF", "anchor_ok", "dM", "dq", "dAcc"], anch_rows, None)
    digest["anchor"] = {("%s,%s" % (r["Delta"], r["dF"])): dict(ok=r["anchor_ok"],
                                                                dM=r["dM"], dq=r["dq"],
                                                                dAcc=r["dAcc"])
                        for r in anch_rows}

    # ---- dF=0 bound report (Lemma 2 diagnostic) ------------------------------
    d0_rows = []
    for r in main:
        if r.get("converged") != "1" or r["dF"] != "0.0":
            continue
        d0_rows.append(dict(Delta=r["Delta"], tau=r["tau"], q=_f(r["q"]),
                            M=_f(r["M"]), kappa=_f(r["kappa"]), Acc=_f(r["Acc"]),
                            bound_ratio=_f(r["dF0_bound_ratio"]),
                            P_g_pos=_f(r["P_g_pos"]), mean_sig=_f(r["mean_sig"]),
                            P_absg_le_tau=_f(r["P_absg_le_tau"])))
    IO.write_csv(os.path.join(OUT, "dF0_report.csv"),
                 ["Delta", "tau", "q", "M", "kappa", "Acc", "bound_ratio",
                  "P_g_pos", "mean_sig", "P_absg_le_tau"], d0_rows, None)
    digest["dF0"] = {("%s,%s" % (r["Delta"], r["tau"])): r for r in d0_rows}

    # ---- exact vs small tau ---------------------------------------------------
    ex_conv = {}
    for r in ex:
        if r.get("converged") != "1":
            continue
        key = (r["Delta"], r["dF"])
        if key not in ex_conv or _f(r["residual"]) < _f(ex_conv[key]["residual"]):
            ex_conv[key] = r
    ev_rows = []
    for (D, f) in sorted(ex_conv):
        r0 = ex_conv[(D, f)]
        r002 = conv.get((D, f, "0.02"))
        r005 = conv.get((D, f, "0.05"))
        ev_rows.append(dict(
            Delta=D, dF=f, tau="0.0",
            M=_f(r0["M"]), q=_f(r0["q"]), chi=_f(r0["chi"]),
            kappa=_f(r0["kappa"]), Acc=_f(r0["Acc"]), Dm2=_f(r0["Dm2"]),
            Dp2=_f(r0["Dp2"]), residual=_f(r0["residual"]),
            flag_frac_sat=_f(r0["flag_frac_sat"]),
            flag_frac_int=_f(r0["flag_frac_int"]),
            flag_frac_bnd=_f(r0["flag_frac_bnd"]),
            kkt_max=_f(r0["kkt_max"]),
            M_t002=_f(r002["M"]) if r002 else np.nan,
            Acc_t002=_f(r002["Acc"]) if r002 else np.nan,
            M_t005=_f(r005["M"]) if r005 else np.nan,
            Acc_t005=_f(r005["Acc"]) if r005 else np.nan,
            dM_exact_vs_t002=(_f(r0["M"]) - _f(r002["M"])) if r002 else np.nan,
            dAcc_exact_vs_t002=(_f(r0["Acc"]) - _f(r002["Acc"])) if r002 else np.nan,
        ))
    hdr_ev = ["Delta", "dF", "tau", "M", "q", "chi", "kappa", "Acc", "Dm2", "Dp2",
              "residual", "flag_frac_sat", "flag_frac_int", "flag_frac_bnd",
              "kkt_max", "M_t005", "Acc_t005", "M_t002", "Acc_t002",
              "dM_exact_vs_t002", "dAcc_exact_vs_t002"]
    IO.write_csv(os.path.join(OUT, "exact_vs_smalltau.csv"), hdr_ev, ev_rows, None)
    digest["exact"] = {"n_converged": len(ex_conv), "n_rows": len(ex),
                       "n_fail_rows": sum(1 for r in ex if r.get("converged") != "1")}

    # ---- certification spread --------------------------------------------------
    cr_rows = []
    for r in cr:
        if r.get("converged") != "1":
            cr_rows.append(dict(Delta=r["Delta"], dF=r["dF"], tau=r["tau"],
                                quad="%s-%s" % (r["quad_kind"], r["quad_n"]),
                                converged=0, residual=_f(r["residual"])))
            continue
        cr_rows.append(dict(Delta=r["Delta"], dF=r["dF"], tau=r["tau"],
                            quad="%s-%s" % (r["quad_kind"], r["quad_n"]),
                            converged=1, M=_f(r["M"]), q=_f(r["q"]),
                            chi=_f(r["chi"]), Acc=_f(r["Acc"]),
                            Dm2=_f(r["Dm2"]), residual=_f(r["residual"])))
    grp = {}
    for r in cr_rows:
        if r["converged"] != 1:
            continue
        k = (r["Delta"], r["dF"], r["tau"])
        grp.setdefault(k, []).append(r)
    spread = []
    for k in sorted(grp):
        g = grp[k]
        accs = [x["Acc"] for x in g]
        ms = [x["M"] for x in g]
        spread.append(dict(Delta=k[0], dF=k[1], tau=k[2], n_sets=len(g),
                           Acc_range=max(accs) - min(accs),
                           M_range=max(ms) - min(ms)))
    hdr_sp = ["Delta", "dF", "tau", "n_sets", "Acc_range", "M_range"]
    IO.write_csv(os.path.join(OUT, "certify_spread.csv"), hdr_sp, spread, None)
    IO.write_csv(os.path.join(OUT, "certify_detail.csv"),
                 ["Delta", "dF", "tau", "quad", "converged", "M", "q", "chi",
                  "Acc", "Dm2", "residual"], cr_rows, None)
    digest["certify"] = {"n_rows": len(cr), "n_spread_groups": len(spread)}

    # ---- beta/tau split ---------------------------------------------------------
    bt_rows = []
    for r in bt:
        if r.get("accepted") != "1":
            continue
        bt_rows.append(dict(Delta=r["Delta"], dF=r["dF"], tau=r["tau"],
                            beta=r["beta"], restart_id=r["restart_id"],
                            M=_f(r["M"]), Q=_f(r["Q"]), q=_f(r["q"]),
                            chi=_f(r["chi"]), Acc=_f(r["Acc"]),
                            residual_final=_f(r["residual_final"])))
    bt_sum = []
    grp = {}
    for r in bt_rows:
        grp.setdefault((r["Delta"], r["dF"], r["tau"]), []).append(r)
    for k in sorted(grp):
        g = grp[k]
        accs = [x["Acc"] for x in g]
        ms = [x["M"] for x in g]
        # join the zero-T value at the SAME tau from the tau scan
        zt = conv.get((k[0], k[1], k[2]))
        zt_acc = _f(zt["Acc"]) if zt else np.nan
        zt_M = _f(zt["M"]) if zt else np.nan
        acc_mean = float(np.mean(accs))
        bt_sum.append(dict(Delta=k[0], dF=k[1], tau=k[2], n_accepted=len(g),
                           Acc_mean=acc_mean, Acc_sd=float(np.std(accs)),
                           M_mean=float(np.mean(ms)), M_sd=float(np.std(ms)),
                           Acc_inf_same_tau=zt_acc, M_inf_same_tau=zt_M,
                           dAcc_vs_inf_pp=(acc_mean - zt_acc) * 100.0
                           if zt_acc == zt_acc else np.nan))
    hdr_bt = ["Delta", "dF", "tau", "n_accepted", "Acc_mean", "Acc_sd",
              "M_mean", "M_sd", "Acc_inf_same_tau", "M_inf_same_tau",
              "dAcc_vs_inf_pp"]
    IO.write_csv(os.path.join(OUT, "btsplit_summary.csv"), hdr_bt, bt_sum, None)
    IO.write_csv(os.path.join(OUT, "btsplit_detail.csv"),
                 ["Delta", "dF", "tau", "beta", "restart_id", "M", "Q", "q",
                  "chi", "Acc", "residual_final"], bt_rows, None)
    digest["btsplit"] = {"n_accepted_rows": len(bt_rows), "n_groups": len(bt_sum)}

    IO.write_json(os.path.join(OUT, "digest.json"), digest)
    print(json.dumps(digest, indent=2, default=str))
    print("wrote summary tables to", IO.rel(OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
