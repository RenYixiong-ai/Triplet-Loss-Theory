"""e2_summarize.py -- build all derived tables for R1-M1 (E2) from the raw runs.

Inputs (read-only): the E2 raw CSVs in data/processed/E2_zero_temperature/ and the
project's stored scans (beta=20 order parameters, trained Gaussian models, the
legacy zero-T comparison).  Outputs (new files only):

  comparison_recomputed.csv : zero-T vs CURRENT beta=20 reference, point by point,
                              with an explicit source column and no legacy cache
  temperature_error.csv     : per-observable beta=20 vs beta->inf differences
  fig7_three_way.csv        : optimized / beta=20 / beta->inf on the Fig. 7 grid
  fig8_zeroT_response.csv   : zero-T independent Gaussian/FGSM curves (Fig. 8)
  ladder_summary.csv        : per (point, beta) finite-beta ladder aggregates
  certify_summary.csv       : independent-node-set quadrature certification
  digest.json               : every headline number used by the report

Usage: python scripts/e2_summarize.py --date 2026-11-18
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np

import e2_io as IO

TASKS = {
    "fig2": "{d}_fig2",
    "alpha12": "{d}_alpha12",
    "fig7grid": "{d}_fig7grid",
    "certify": "{d}_certify",
    "ladder": "{d}_ladder",
}

ZT_FIELDS = ["alpha", "Delta", "dF", "M", "q", "chi", "kappa", "Acc",
             "Dm2", "Dp2", "residual", "converged", "quad_kind", "quad_seed",
             "init_label", "source"]


def load_zt(date):
    """Load every zero-T CSV that exists; a later source overrides earlier ones.

    Includes the rescue-chain CSVs (`<date>_chain_*.csv` and `<date>_r_*.csv`),
    which fill coordinates where the parallel grid scan hit the iteration cap.
    """
    rows = {}
    provenance = {}
    order = ["fig7grid", "fig2", "alpha12"]
    paths = [IO.data_path(TASKS[name].format(d=date) + ".csv") for name in order]
    # every zero-T result CSV produced under this date (grid, chain, fill, fast...)
    need = {"alpha", "Delta", "dF", "M", "q", "chi", "converged", "residual",
            "kappa", "Acc", "Dm2", "Dp2"}
    for f in sorted(glob.glob(IO.data_path(date + "*.csv"))):
        if "anchor_seed" in os.path.basename(f):
            continue
        try:
            with open(f, "r", encoding="utf-8") as fh:
                first = fh.readline()
                if first.startswith("# "):
                    first = fh.readline()
            hdr = {h.strip() for h in first.strip().split(",")}
            if need.issubset(hdr) and f not in paths:
                paths.append(f)
        except Exception:
            continue
    for idx, path in enumerate(paths):
        name = ("chain_%02d" % idx) if idx >= len(order) else order[idx]
        if not os.path.exists(path):
            print("[sum] missing (skipped): %s" % IO.rel(path))
            continue
        _, rr = IO.read_csv(path)
        provenance[name] = IO.rel(path)
        for r in rr:
            if str(r["converged"]) != "1" and int(float(r["converged"])) != 1:
                continue
            k = (round(float(r["alpha"]), 4), round(float(r["Delta"]), 4),
                 round(float(r["dF"]), 4))
            rows[k] = dict(alpha=float(r["alpha"]), Delta=float(r["Delta"]),
                           dF=float(r["dF"]), M=float(r["M"]), q=float(r["q"]),
                           chi=float(r["chi"]), kappa=float(r["kappa"]),
                           Acc=float(r["Acc"]), Dm2=float(r["Dm2"]),
                           Dp2=float(r["Dp2"]), residual=float(r["residual"]),
                           converged=1, quad_kind=r.get("quad_kind", "sobol"),
                           quad_seed=r.get("quad_seed", "20260921"), init_label=r.get("init_label", "solve"),
                           source="E2/" + name)
    return rows, provenance


def load_legacy_zeroT():
    """Validated zero-T values stored by the legacy task (zero-T side is fine;
    only its beta=20 reference cache was stale)."""
    path = IO.repo_path("fig", "rs_alpha_0p3_zero_temperature_comparison",
                        "data", "comparison.csv")
    if not os.path.exists(path):
        return {}
    _, rr = IO.read_csv(path)
    out = {}
    for r in rr:
        if str(r.get("zeroT_status", "")) != "ok":
            continue
        # only fully certified zero-T rows (the dF=1.0 point of Delta=0.6 failed its gate)
        if "zeroT_certified" in r and str(r["zeroT_certified"]) not in ("1", "1.0"):
            continue
        try:
            k = (0.3, round(float(r["Delta"]), 4), round(float(r["dF"]), 4))
            if k in out:
                continue
            out[k] = dict(alpha=0.3, Delta=float(r["Delta"]), dF=float(r["dF"]),
                          M=float(r["zt_M"]), q=float(r["zt_q"]),
                          chi=float(r["zt_chi"]), kappa=float(r["zt_kappa"]),
                          Acc=float(r["zt_Acc"]), Dm2=float(r["zt_Dm2"]),
                          Dp2=float(r["zt_Dp2"]),
                          residual=float(r["zeroT_residual"]),
                          converged=1, quad_kind="sobol", quad_seed="20260921",
                          init_label="legacy", source="legacy comparison.csv")
        except Exception:
            continue
    return out


def load_beta20():
    """Current beta=20 order parameters: alpha=0.3 from the scan npz (2-D),
    alpha != 0.3 from the Fig. 7 theory lines."""
    out, meta = {}, {}
    p = IO.repo_path("fig", "rs_alpha_0p3", "data", "rs_alpha_0p3_scan_final.npz")
    if os.path.exists(p):
        d = np.load(p, allow_pickle=True)
        D = np.asarray(d["Delta"], float).ravel()
        F = np.asarray(d["dF"], float).ravel()
        arr = {name: np.asarray(d[name], float)
               for name in ("M", "Q", "q", "Acc", "Dm2", "Dp2")}
        for i in range(len(D)):
            for j in range(len(F)):
                out[(0.3, round(D[i], 4), round(F[j], 4))] = dict(
                    alpha=0.3, Delta=float(D[i]), dF=float(F[j]),
                    M=float(arr["M"][i, j]), Q=float(arr["Q"][i, j]),
                    q=float(arr["q"][i, j]), Acc=float(arr["Acc"][i, j]),
                    Dm2=float(arr["Dm2"][i, j]), Dp2=float(arr["Dp2"][i, j]))
        meta["alpha03"] = IO.rel(p)
    p2 = IO.repo_path("fig", "gaussian_theory_experiment_comparison",
                      "data", "theory", "theory_lines.csv")
    if os.path.exists(p2):
        _, rr = IO.read_csv(p2)
        for r in rr:
            try:
                a = round(float(r["alpha"]), 4)
                if a == 0.3:
                    continue
                out[(a, round(float(r["Delta"]), 4), round(float(r["dF"]), 4))] = dict(
                    alpha=a, Delta=float(r["Delta"]), dF=float(r["dF"]),
                    M=float(r["M"]), Q=float(r["Q"]), q=float(r["q"]),
                    Acc=float(r["Acc"]), Dm2=float(r["Dm2"]), Dp2=float(r["Dp2"]))
            except Exception:
                continue
        meta["theory_lines"] = IO.rel(p2)
    return out, meta


def rel(a, b):
    if not (np.isfinite(a) and np.isfinite(b)) or b == 0:
        return float("nan")
    return (a - b) / b


def build_comparison(zt, legacy, b20):
    """Merge zero-T and beta=20 on the exact same coordinates (no interpolation)."""
    merged = {}
    for k, v in legacy.items():
        merged[k] = dict(v)
    for k, v in zt.items():
        merged[k] = dict(v)      # recomputed values take precedence
    rows = []
    for k, z in sorted(merged.items(), key=lambda kv: (kv[0][1], kv[0][2])):
        b = b20.get(k)
        if b is None:
            continue
        rho_inf = z["M"] / math.sqrt(z["q"]) if z["q"] > 0 else float("nan")
        rho_20 = b["M"] / math.sqrt(b["Q"]) if b["Q"] > 0 else float("nan")
        rows.append(dict(
            alpha=k[0], Delta=k[1], dF=k[2], source=z["source"],
            M_inf=z["M"], q_inf=z["q"], chi_inf=z["chi"], Acc_inf=z["Acc"],
            Dm2_inf=z["Dm2"], Dp2_inf=z["Dp2"], rho_inf=rho_inf,
            M_20=b["M"], Q_20=b["Q"], q_20=b["q"], Acc_20=b["Acc"],
            Dm2_20=b["Dm2"], Dp2_20=b["Dp2"], rho_20=rho_20,
            dAcc_pp=100.0 * (b["Acc"] - z["Acc"]),
            dDm2=b["Dm2"] - z["Dm2"], dDp2=b["Dp2"] - z["Dp2"],
            dM=b["M"] - z["M"], dQ=b["Q"] - z["q"], dq=b["q"] - z["q"],
            thermal_ratio=(b["Q"] - b["q"]) / b["q"] if b["q"] > 0 else float("nan"),
            Q_over_qinf=b["Q"] / z["q"] if z["q"] > 0 else float("nan"),
            residual_inf=z["residual"]))
    return rows


def build_temperature_error(cmp_rows):
    """Per-observable beta=20 vs beta=inf table (R1-m8 / R2-Q6 shared table)."""
    fields = [("M", "M_inf", "M_20"), ("Q", "q_inf", "Q_20"),
              ("q", "q_inf", "q_20"), ("rho", "rho_inf", "rho_20"),
              ("Acc", "Acc_inf", "Acc_20"), ("Dm2", "Dm2_inf", "Dm2_20"),
              ("Dp2", "Dp2_inf", "Dp2_20")]
    rows = []
    for c in cmp_rows:
        for name, finf, f20 in fields:
            a, b = c[finf], c[f20]
            rows.append(dict(alpha=c["alpha"], Delta=c["Delta"], dF=c["dF"],
                             observable=name, value_beta20=b, value_inf=a,
                             abs_diff=(b - a) if np.isfinite(a) and np.isfinite(b) else float("nan"),
                             rel_diff=rel(b, a),
                             source=c["source"]))
    return rows


def load_gaussian():
    p = IO.repo_path("fig", "gaussian_theory_experiment_comparison", "data",
                     "summary", "summary.csv")
    out = {}
    if not os.path.exists(p):
        return out
    _, rr = IO.read_csv(p)
    for r in rr:
        try:
            k = (round(float(r["alpha"]), 4), round(float(r["Delta"]), 4),
                 float(r["N"]), round(float(r["dF"]), 4))
            out[k] = dict(Acc=float(r["Acc_mean"]), Acc_sd=float(r["Acc_sd"]),
                          Dm2=float(r["Dminus2_mean"]), Dp2=float(r["Dplus2_mean"]),
                          M=float(r["M_emp_mean"]), Q=float(r["Q_emp_mean"]),
                          n=int(float(r["n_total"])), n_conv=int(float(r["n_conv"])))
        except Exception:
            continue
    return out


def build_three_way(zt, b20, gauss):
    rows = []
    for k, z in sorted(zt.items(), key=lambda kv: (kv[0][1], kv[0][2])):
        a, D, f = k
        b = b20.get(k)
        opt = gauss.get((a, D, 500.0, f))
        if b is None or opt is None:
            continue
        for N in (100.0, 200.0, 500.0):
            g = gauss.get((a, D, N, f))
            rows.append(dict(
                alpha=a, Delta=D, dF=f, N=int(N),
                Acc_opt=opt["Acc"] if N == 500.0 else (g["Acc"] if g else float("nan")),
                Acc_opt_sd=opt["Acc_sd"] if N == 500.0 else (g["Acc_sd"] if g else float("nan")),
                Dm2_opt=opt["Dm2"] if N == 500.0 else (g["Dm2"] if g else float("nan")),
                Dp2_opt=opt["Dp2"] if N == 500.0 else (g["Dp2"] if g else float("nan")),
                Acc_b20=b["Acc"], Acc_inf=z["Acc"],
                Dm2_b20=b["Dm2"], Dm2_inf=z["Dm2"],
                Dp2_b20=b["Dp2"], Dp2_inf=z["Dp2"],
                dAcc_opt_b20=100.0 * (opt["Acc"] - b["Acc"]),
                dAcc_opt_inf=100.0 * (opt["Acc"] - z["Acc"])))
    # de-duplicate: one row per (alpha,Delta,dF,N)
    ded = {}
    for r in rows:
        ded[(r["alpha"], r["Delta"], r["dF"], r["N"])] = r
    return list(ded.values())


def build_fig8(zt, date, cfg):
    """Zero-T independent RS response curves for Fig. 8 (alpha=0.3, Delta=0.6)."""
    sys.path.insert(0, IO.repo_path("fig", "continuous_attack_robustness_geometry", "scripts"))
    from gaussian_attack import analytic_layer, rs_R1_from_marginal   # noqa: E402

    eps = np.round(np.arange(0.0, 1.5001, 0.025), 6)
    sig = np.round(np.arange(0.0, 10.0001, 0.025), 6)
    margins = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
    rows = []
    for f in margins:
        z = zt.get((0.3, 0.6, round(f, 4)))
        if z is None:
            continue
        R1 = float(rs_R1_from_marginal(z["M"], z["q"]))
        lay = analytic_layer(z["M"], z["q"], R1, 0.6, 1.0, eps, sig)
        for i, e in enumerate(eps):
            rows.append(dict(layer="zeroT", alpha=0.3, Delta=0.6, dF=f,
                             attack="fgsm", strength=float(e),
                             Acc=float(lay["fgsm"]["Acc"][i]),
                             Dm2=float(lay["fgsm"]["Dminus2"][i]),
                             Dp2=float(lay["fgsm"]["Dplus2"][i]),
                             M=z["M"], Q=z["q"], R1=R1, eps_c=lay["eps_c"]))
        for i, s in enumerate(sig):
            rows.append(dict(layer="zeroT", alpha=0.3, Delta=0.6, dF=f,
                             attack="gaussian", strength=float(s),
                             Acc=float(lay["gaussian"]["Acc"][i]),
                             Dm2=float(lay["gaussian"]["Dminus2"][i]),
                             Dp2=float(lay["gaussian"]["Dplus2"][i]),
                             M=z["M"], Q=z["q"], R1=R1, eps_c=lay["eps_c"]))
    return rows


def load_ladder(date):
    """All merged finite-beta ladder CSVs for this date (mini, bridge, full)."""
    paths = []
    for f in sorted(glob.glob(IO.data_path(date + "*ladder*.csv"))):
        if "_shard" in os.path.basename(f):
            continue
        paths.append(f)
    if not paths:
        return None, "missing"
    rows = []
    for path in paths:
        _, rr = IO.read_csv(path)
        rows.extend(rr)
    return rows, [IO.rel(p) for p in paths]


def build_ladder_summary(ladder_rows, zt):
    """Aggregate the finite-beta ladder and check Q - q = chi/beta."""
    groups = {}
    for r in ladder_rows:
        k = (round(float(r["Delta"]), 4), round(float(r["dF"]), 4),
             float(r["beta"]))
        groups.setdefault(k, []).append(r)
    rows = []
    for k, rr in sorted(groups.items()):
        acc = [r for r in rr if int(float(r["accepted"])) == 1]
        if not acc:
            continue
        def arr(name):
            return np.array([float(r[name]) for r in acc])
        D, f, beta = k
        M = arr("M"); Q = arr("Q"); q = arr("q"); chi = arr("chi")
        Acc = arr("Acc")
        z = zt.get((0.3, round(D, 4), round(f, 4)))
        chi_from_Qq = beta * (Q - q)
        rows.append(dict(
            alpha=0.3, Delta=D, dF=f, beta=beta, n_restarts=len(rr),
            n_accepted=len(acc), Acc_mean=float(Acc.mean()),
            Acc_sd=float(Acc.std(ddof=1)) if len(acc) > 1 else float("nan"),
            M_mean=float(M.mean()), M_sd=float(M.std(ddof=1)) if len(acc) > 1 else float("nan"),
            Q_mean=float(Q.mean()), Q_sd=float(Q.std(ddof=1)) if len(acc) > 1 else float("nan"),
            q_mean=float(q.mean()), q_sd=float(q.std(ddof=1)) if len(acc) > 1 else float("nan"),
            chi_mean=float(chi.mean()),
            chi_from_Qq_mean=float(chi_from_Qq.mean()),
            chi_consistency_rel=float(abs(chi.mean() - chi_from_Qq.mean())
                                      / max(abs(chi.mean()), 1e-12)),
            Q_minus_q_over_q=float((Q - q).mean() / q.mean()) if q.mean() > 0 else float("nan"),
            Acc_inf=(z["Acc"] if z else float("nan")),
            dAcc_vs_inf_pp=(100.0 * (Acc.mean() - z["Acc"]) if z else float("nan")),
            M_inf=(z["M"] if z else float("nan")),
            q_inf=(z["q"] if z else float("nan"))))
    return rows


def build_certify(date, zt):
    paths = [IO.data_path(TASKS["certify"].format(d=date) + ".csv")]
    paths += sorted(glob.glob(IO.data_path(date + "*certify*.csv")))
    paths = [p for p in paths if os.path.exists(p)
             and "_shard" not in os.path.basename(p)]
    if not paths:
        return None, "missing", []
    rr = []
    for path in paths:
        _, part = IO.read_csv(path)
        rr.extend(part)
    groups = {}
    for r in rr:
        if int(float(r["converged"])) != 1:
            continue
        k = (round(float(r["alpha"]), 4), round(float(r["Delta"]), 4),
             round(float(r["dF"]), 4))
        groups.setdefault(k, []).append(r)
    rows = []
    for k, rr in sorted(groups.items()):
        prod = zt.get(k)
        for obs in ("M", "q", "chi", "Acc", "Dm2", "Dp2"):
            vals = np.array([float(r[obs]) for r in rr])
            row = dict(alpha=k[0], Delta=k[1], dF=k[2], observable=obs,
                       n_nodesets=len(vals), mean=float(vals.mean()),
                       sd=float(vals.std(ddof=1)) if len(vals) > 1 else float("nan"),
                       rng=float(vals.max() - vals.min()),
                       production=(prod[obs] if prod else float("nan")),
                       production_minus_mean=(prod[obs] - vals.mean()) if prod else float("nan"))
            rows.append(row)
    return IO.rel(path), IO.rel(path), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    args = ap.parse_args()
    date = args.date
    cfg = IO.load_config()

    zt, zt_src = load_zt(date)
    legacy = load_legacy_zeroT()
    b20, b20_src = load_beta20()
    # merge: recomputed points take precedence over the legacy validated values
    zt_all = dict(legacy)
    zt_all.update(zt)
    print("[sum] zero-T points: new=%d legacy=%d merged=%d beta20=%d"
          % (len(zt), len(legacy), len(zt_all), len(b20)))

    cmp_rows = build_comparison(zt, legacy, b20)
    IO.write_csv(IO.data_path("comparison_recomputed.csv"),
                 ["alpha", "Delta", "dF", "source", "M_inf", "q_inf", "chi_inf",
                  "Acc_inf", "Dm2_inf", "Dp2_inf", "rho_inf", "M_20", "Q_20",
                  "q_20", "Acc_20", "Dm2_20", "Dp2_20", "rho_20", "dAcc_pp",
                  "dDm2", "dDp2", "dM", "dQ", "dq", "thermal_ratio",
                  "Q_over_qinf", "residual_inf"],
                 cmp_rows, dict(task="comparison recomputed from CURRENT data",
                                created=IO.now_iso(), directory=date,
                                sources=dict(zeroT=zt_src, beta20=b20_src),
                                note="legacy zero-T values are used only where the new grid does not cover the coordinate"))
    terr = build_temperature_error(cmp_rows)
    IO.write_csv(IO.data_path("temperature_error_%s.csv" % date),
                 ["alpha", "Delta", "dF", "observable", "value_beta20",
                  "value_inf", "abs_diff", "rel_diff", "source"],
                 terr, dict(task="per-observable temperature error table (R1-m8/R2-Q6)",
                            created=IO.now_iso(), sources=dict(zeroT=zt_src, beta20=b20_src)))

    gauss = load_gaussian()
    three = build_three_way(zt_all, b20, gauss)
    IO.write_csv(IO.data_path("fig7_three_way_%s.csv" % date),
                 ["alpha", "Delta", "dF", "N", "Acc_opt", "Acc_opt_sd",
                  "Dm2_opt", "Dp2_opt", "Acc_b20", "Acc_inf", "Dm2_b20",
                  "Dm2_inf", "Dp2_b20", "Dp2_inf", "dAcc_opt_b20", "dAcc_opt_inf"],
                 three, dict(task="Fig.7 three-way comparison",
                             created=IO.now_iso(),
                             gaussian_source="fig/gaussian_theory_experiment_comparison/data/summary/summary.csv"))

    fig8 = build_fig8(zt_all, date, cfg)
    IO.write_csv(IO.data_path("fig8_zeroT_response_%s.csv" % date),
                 ["layer", "alpha", "Delta", "dF", "attack", "strength", "Acc",
                  "Dm2", "Dp2", "M", "Q", "R1", "eps_c"],
                 fig8, dict(task="Fig.8 zero-temperature independent RS curves",
                            created=IO.now_iso(),
                            note="R1 from the Gaussian marginal Eq.48; analytic_layer from fig/continuous_attack_robustness_geometry"))

    ladder, ladder_src = load_ladder(date)
    ladder_sum = build_ladder_summary(ladder, zt_all) if ladder else []
    if ladder_sum:
        IO.write_csv(IO.data_path("ladder_summary_%s.csv" % date),
                     list(ladder_sum[0].keys()), ladder_sum,
                     dict(task="small-dF finite-beta ladder summary",
                          created=IO.now_iso(), raw=ladder_src))

    cert_csv, cert_src, cert_rows = build_certify(date, zt)
    if cert_rows:
        IO.write_csv(IO.data_path("certify_summary_%s.csv" % date),
                     list(cert_rows[0].keys()), cert_rows,
                     dict(task="quadrature certification (independent node sets)",
                          created=IO.now_iso(), raw=cert_src))

    # ---- headline numbers for the report ----
    digest = dict(created=IO.now_iso(), date=date, sources=dict(zt=zt_src, beta20=b20_src))
    by = {(round(r["Delta"], 4), round(r["dF"], 4)): r for r in cmp_rows if r["alpha"] == 0.3}
    for D in (0.3, 0.4, 0.5, 0.6, 0.7):
        sub = [r for r in cmp_rows if r["alpha"] == 0.3 and abs(r["Delta"] - D) < 1e-9]
        if sub:
            a20 = [r["Acc_20"] for r in sub]; ainf = [r["Acc_inf"] for r in sub]
            digest.setdefault("sections", {})["Delta=%.1f" % D] = dict(
                n=len(sub), Acc20_min=min(a20), Acc20_max=max(a20),
                Acc20_span_pp=100 * (max(a20) - min(a20)),
                Accinf_min=min(ainf), Accinf_max=max(ainf),
                Accinf_span_pp=100 * (max(ainf) - min(ainf)),
                row_dF0=(by.get((round(D, 4), 0.0)) or {}).get("dAcc_pp"),
                row_dF45=(by.get((round(D, 4), 4.5)) or {}).get("dAcc_pp"))
    if cmp_rows:
        dacc = np.array([r["dAcc_pp"] for r in cmp_rows], float)
        digest["dAcc_stats"] = dict(n=len(dacc), mean=float(dacc.mean()),
                                    mean_abs=float(np.abs(dacc).mean()),
                                    median_abs=float(np.median(np.abs(dacc))),
                                    rmse=float(np.sqrt((dacc ** 2).mean())),
                                    max_abs=float(np.abs(dacc).max()))
    if ladder_sum:
        digest["ladder"] = dict(
            points=sorted({(r["Delta"], r["dF"]) for r in ladder_sum}),
            max_chi_consistency=float(max(r["chi_consistency_rel"] for r in ladder_sum)),
            bridge=[r for r in ladder_sum
                    if abs(r["Delta"] - 0.5) < 1e-9 and abs(r["dF"] - 2.0) < 1e-9
                    and abs(r["beta"] - 20.0) < 1e-9])
    IO.write_json(IO.data_path("digest_%s.json" % date), digest)
    print("[sum] wrote comparison(%d), temperature_error(%d), three_way(%d), fig8(%d), ladder(%d), certify(%d)"
          % (len(cmp_rows), len(terr), len(three), len(fig8), len(ladder_sum), len(cert_rows)))
    print("[sum] digest:", json.dumps(digest.get("sections", {}), indent=1)[:1500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
