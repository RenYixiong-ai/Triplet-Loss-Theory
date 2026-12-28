"""Human-readable numerical tables for the manuscript (output/tables.md).

Reads only saved data; every number is written with enough digits to be
checked against the CSV files in data/.
"""
from __future__ import annotations

import sys

import numpy as np

import zt_common as Z


def fnum(x, nd=6):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(v):
        return "n/a"
    return f"{v:.{nd}f}"


def main():
    import argparse, os
    ap = argparse.ArgumentParser(description="markdown tables from saved data")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--prefix", default="", help="suffix of the input/output files")
    ap.add_argument("--m0", default="M0_branch.csv")
    args = ap.parse_args()
    cfg = Z.load_config(args.config)
    betas = [float(b) for b in cfg["betas"]]
    stats = Z.read_csv(Z.DATA / ("branch_stats" + args.prefix + ".csv"))
    dev = Z.read_csv(Z.DATA / ("beta20_vs_zeroT" + args.prefix + ".csv"))
    prec = Z.read_csv(Z.DATA / ("precision_summary" + args.prefix + ".csv"))
    m0 = (Z.read_csv(Z.DATA / args.m0)
          if (Z.DATA / args.m0).is_file() else [])
    L = ["# Numerical tables", "",
         "Conventions: Q is the self-overlap, q the inter-replica overlap, "
         "chi = beta (Q - q); at zero temperature Q = q = q_inf.  Every listed "
         "state is a saddle accepted by the final-state residual test "
         "(res_final <= 1e-10, Q >= q >= M^2, chi > 0).", ""]

    L += ["## Table 1 - accepted finite-beta saddles (one row per branch; "
           "n_acc/n_att gives the restarts accepted at that point)", "",
          "| point | beta | branch | n_acc/n_att | M | Q | q | chi | Acc | kappa | lamAT | sd(M) | rep run |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in sorted([r for r in stats if r["kind"] == "finite"],
                    key=lambda r: (r["point_id"], float(r["beta"]))):
        L.append("| {p} | {b:g} | {br} | {na}/{nt} | {M} | {Q} | {q} | {c} | {a} | {k} | {l} | {sd} | {rid} |".format(
            p=r["point_id"], b=float(r["beta"]), br=r["branch"],
            na=int(float(r["n_accepted"])), nt=int(float(r["n_attempted"])),
            M=fnum(r["rep_M"], 8), Q=fnum(r["rep_Q"], 8), q=fnum(r["rep_q"], 8),
            c=fnum(r["rep_chi"], 8), a=fnum(r["accuracy"], 6),
            k=fnum(r["kappa"], 6), l=fnum(r["lamAT"], 4),
            sd="{:.1e}".format(float(r["M_std"])) if r["M_std"] not in ("", "nan")
               else "n/a", rid=r["rep_run_id"]))
    L += ["", "## Table 2 - zero-temperature reference (same tau = 0.25, solved independently)", "",
          "| point | branch | n_acc/n_att | M | q | chi | Acc | kappa | e0 | sd(M) | rep run |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in sorted([r for r in stats if r["kind"] == "zeroT"],
                    key=lambda r: (r["point_id"], r["branch"])):
        L.append("| {p} | {br} | {na}/{nt} | {M} | {q} | {c} | {a} | {k} | {e} | {sd} | {rid} |".format(
            p=r["point_id"], br=r["branch"],
            na=int(float(r["n_accepted"])), nt=int(float(r["n_attempted"])),
            M=fnum(r["rep_M"], 8), q=fnum(r["rep_q"], 8), c=fnum(r["rep_chi"], 8),
            a=fnum(r["accuracy"], 6), k=fnum(r["kappa"], 6), e=fnum(r.get("e0"), 8),
            sd="{:.1e}".format(float(r["M_std"])) if r["M_std"] not in ("", "nan")
               else "n/a", rid=r["rep_run_id"]))
    L += ["", "Explicit M = 0 branch survey (data/M0_branch.csv).  The P_hi zero-T row "
          "is a degenerate q -> 0 candidate that did not pass the final-state check "
          "(res_final = inf); it documents that no clean M = 0 zero-T saddle was "
          "established at P_hi by this protocol:", "",
          "| point | kind | beta | M | Q | q | chi | e0 | res_final |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in m0:
        L.append("| {p} | {k} | {b} | {M} | {Q} | {q} | {c} | {e} | {res} |".format(
            p=r["point_id"], k=r["kind"],
            b=("inf" if r["beta"] in ("inf", "") else f"{float(r['beta']):g}"),
            M=fnum(r["M"], 8), Q=fnum(r["Qself"], 8), q=fnum(r["qinter"], 8),
            c=fnum(r["chi"], 8), e=fnum(r["e0"], 8),
            res=("{:.2e}".format(float(r["res_final"])) if r["res_final"] not in ("", "inf") else "inf")))
    L += ["",
          "At zero temperature the M = 0 saddle of P_lo has e0 = 0.495409 while the "
          "nontrivial saddle has e0 = 0.337187 (Table 2 / data/zeroT_runs.csv), so the "
          "tracked branch is also the lower-energy one.  No free-energy comparison is "
          "made at finite beta.", ""]

    L += ["## Table 3 - beta = 20 against the zero-temperature reference", "",
          "| point | Delta | dF | M(beta=20) | M_inf | rel dM | Q(beta=20) | q_inf | rel dQ | q(beta=20) | rel dq | chi(beta=20) | chi_inf | rel dchi | beta(Q-q) | kappa20 | kappa_inf | Acc20 | Acc_inf | dAcc [pp] |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in dev:
        L.append("| {p} | {d} | {f} | {M20} | {M0} | {rM} | {Q20} | {q0} | {rQ} | {q20} | {rq} | {c20} | {c0} | {rc} | {sc} | {k20} | {k0} | {a20} | {a0} | {da} |".format(
            p=r["point_id"], d=fnum(r["delta"], 2), f=fnum(r["dF"], 1),
            M20=fnum(r["M20"], 8), M0=fnum(r["M0"], 8), rM="{:.3e}".format(float(r["relM"])),
            Q20=fnum(r["Q20"], 8), q0=fnum(r["q0"], 8), rQ="{:.3e}".format(float(r["relQ"])),
            q20=fnum(r["q20"], 8), rq="{:.3e}".format(float(r["relq"])),
            c20=fnum(r["chi20"], 8), c0=fnum(r["chi0"], 8), rc="{:.3e}".format(float(r["relchi"])),
            sc=fnum(r["chi_from_scaling"], 8),
            k20=fnum(r["kappa20"], 6), k0=fnum(r["kappa0"], 6),
            a20=fnum(r["acc20"], 6), a0=fnum(r["acc0"], 6),
            da="{:+.3f}".format(float(r["dacc_pp"]))))
    L += ["",
          "The Q deviation is the expected finite-size-in-beta scaling: Q - q = chi/beta, "
          "so rel dQ = chi/(beta q_inf) (9.5e-02 and 9.2e-02 at beta = 20 for the two points). "
          "M, q and chi are already within 1e-03 of their zero-temperature values at beta = 20 "
          "at both points.", ""]

    L += ["## Table 4 - integral precision (quadrature-order change between the two highest levels)", "",
          "| point | condition | levels | rel change M | rel change Q | rel change q | rel change chi | worst | criterion 1e-3 | quadrature error / M deviation |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    dmap = {r["point_id"]: r for r in dev}
    for r in prec:
        d = dmap.get(r["point_id"])
        ratio = "n/a"
        if d is not None:
            w = max(float(r["rel_M"]), float(r["rel_Q"]), float(r["rel_q"]),
                    float(r["rel_chi"]))
            ratio = "{:.1f}%".format(100.0 * w / float(d["relM"]))
        L.append("| {p} | {c} | {l} -> {h} | {rM} | {rQ} | {rq} | {rc} | {w} | {p_} | {ra} |".format(
            p=r["point_id"], c=r["condition"], l=r["level_prev"], h=r["level_high"],
            rM="{:.2e}".format(float(r["rel_M"])), rQ="{:.2e}".format(float(r["rel_Q"])),
            rq="{:.2e}".format(float(r["rel_q"])), rc="{:.2e}".format(float(r["rel_chi"])),
            w="{:.2e}".format(float(r["worst_rel_change"])),
            p_=("PASS" if r["pass_1e3"] == "True" else "FAIL"), ra=ratio))
    L += ["",
          "The last column is the quadrature-order change of the worst observable divided "
          "by the smallest reported beta = 20 temperature deviation (M); PLAN section 5.1 "
          "asks for this to stay below 20%.", ""]

    p = Z.within(Z.OUT / ("tables" + args.prefix + ".md"))
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
