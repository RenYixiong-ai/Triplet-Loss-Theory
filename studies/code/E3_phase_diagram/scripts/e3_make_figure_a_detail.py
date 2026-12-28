"""e3_make_figure_a_detail.py -- detailed figure for R1-M2(a).

Panel layout (2 rows x 3 cols), all from the archived E3 CSVs:
  (a) lambda_align vs Delta at d_F=2, alpha = 0.3,0.8,1.2 (threshold lambda=1)
  (b) lambda_align vs Delta at alpha=0.3, d_F = 0.5,2,4
  (c) threshold Delta_c vs alpha, for d_F = 0.5,2,4
  (d) zero-T energy e0 vs Delta, alpha=0.3,d_F=2: M=0 branch vs aligned branch
  (e) e0(M=0) - e0(aligned) vs Delta (same point): energy difference / dominance
  (f) aligned-branch M vs Delta (same point): shows M -> 0 at high Delta (merger)
"""
from __future__ import annotations
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import e3_io as IO
import response_style

MFILE = "2026-12-02_m0.csv"
PFILE = "2026-12-02_phase_ad.csv"


def _f(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def load(tag):
    with open(IO.data_path(tag)) as fh:
        fh.readline()
        rows = list(__import__("csv").DictReader(fh))
    return rows


def m0_series(rows):
    """dict (alpha,dF) -> sorted [(Delta, lambda_align)] (converged only)."""
    out = {}
    for r in rows:
        if r.get("converged") not in ("1", 1, "True"):
            continue
        try:
            a, d, D, la = _f(r["alpha"]), _f(r["dF"]), _f(r["Delta"]), _f(r["lambda_align"])
        except Exception:
            continue
        if np.isfinite(la):
            out.setdefault((a, d), []).append((D, la))
    for k in out:
        out[k] = sorted(out[k])
    return out


def crossings(ser):
    """linear-interpolated Delta where lambda_align crosses 1 (descending)."""
    out = []
    for (D1, l1), (D2, l2) in zip(ser, ser[1:]):
        if l1 > 1.0 >= l2:
            out.append(D1 + (l1 - 1.0) / (l1 - l2) * (D2 - D1))
    return out


def energy_series(rows, alpha, dF):
    """dict Delta -> dict(m0=e0, al=e0, M=M_aligned, q0=...)"""
    out = {}
    for r in rows:
        if abs(_f(r["alpha"]) - alpha) > 1e-9 or abs(_f(r["dF"]) - dF) > 1e-9:
            continue
        D = _f(r["Delta"])
        if not np.isfinite(D):
            continue
        e = out.setdefault(D, {})
        b = r["branch"]
        if b == "m0":
            if r.get("converged") in ("1", 1, "True") and np.isfinite(_f(r["e0"])):
                e["m0"] = _f(r["e0"])
                e["q0"] = _f(r["q"])
        elif b.startswith("aligned"):
            if r.get("converged") in ("1", 1, "True") and np.isfinite(_f(r["e0"])):
                e["al"] = _f(r["e0"])
                e["M"] = _f(r["M"])
                e["qal"] = _f(r["q"])
    return out


def main():
    response_style.apply()
    m0 = m0_series(load(MFILE))
    pa = load(PFILE)

    fig, ax = plt.subplots(2, 3, figsize=(response_style.FIG_WIDTH, 6.3),
                           constrained_layout=True)

    # (a) lambda vs Delta at dF=2
    a0 = ax[0, 0]
    for al in (0.3, 0.8, 1.2):
        pts = m0.get((al, 2.0), [])
        if pts:
            a0.plot([p[0] for p in pts], [p[1] for p in pts], "-o", ms=4.5,
                    label=fr"$\alpha={al}$")
    a0.axhline(1.0, color="k", ls="--", lw=1)
    a0.axhline(0.0, color="grey", ls=":", lw=1)
    a0.set_ylim(-3, 30)
    a0.set_xlabel(r"$\Delta$")
    a0.set_ylabel(r"$\lambda_{\rm align}$")
    a0.set_title(r"(a) $M=0$ stability, $d_F=2$")
    a0.legend()

    # (b) lambda vs Delta at alpha=0.3
    a1 = ax[0, 1]
    for df in (0.5, 2.0, 4.0):
        pts = m0.get((0.3, df), [])
        if pts:
            a1.plot([p[0] for p in pts], [p[1] for p in pts], "-o", ms=4.5,
                    label=fr"$d_F={df:g}$")
    a1.axhline(1.0, color="k", ls="--", lw=1)
    a1.axhline(0.0, color="grey", ls=":", lw=1)
    a1.set_ylim(-3, 30)
    a1.set_xlabel(r"$\Delta$")
    a1.set_ylabel(r"$\lambda_{\rm align}$")
    a1.set_title(r"(b) $M=0$ stability, $\alpha=0.3$")
    a1.legend()

    # (c) threshold Delta_c vs alpha
    a2 = ax[0, 2]
    for df in (0.5, 2.0, 4.0):
        xs, ys = [], []
        for al in (0.3, 0.8, 1.2):
            cr = crossings(m0.get((al, df), []))
            if cr:
                xs.append(al); ys.append(cr[0])
        if xs:
            a2.plot(xs, ys, "-o", ms=4.5, label=fr"$d_F={df:g}$")
    a2.set_xlabel(r"$\alpha$")
    a2.set_ylabel(r"$\Delta_c$  ($\lambda_{\rm align}=1$)")
    a2.set_title(r"(c) alignment threshold $\Delta_c(\alpha)$")
    a2.legend()

    # (d) e0 vs Delta at alpha=0.3, dF=2
    es = energy_series(pa, 0.3, 2.0)
    Ds = sorted(es)
    a3 = ax[1, 0]
    dm0 = [es[d].get("m0", np.nan) for d in Ds]
    dal = [es[d].get("al", np.nan) for d in Ds]
    a3.plot(Ds, dm0, "o-", ms=4.5, label=r"$e_0(M=0)$")
    a3.plot(Ds, dal, "s-", ms=4.5, label=r"$e_0$(aligned)")
    a3.set_xlabel(r"$\Delta$")
    a3.set_ylabel(r"$e_0$")
    a3.set_title(r"(d) zero-T energy, $\alpha=0.3$, $d_F=2$")
    a3.legend()

    # (e) energy difference
    a4 = ax[1, 1]
    diff = [es[d].get("m0", np.nan) - es[d].get("al", np.nan) for d in Ds]
    a4.plot(Ds, diff, "o-", ms=4.5, color="tab:red")
    a4.axhline(0.0, color="k", ls="--", lw=1)
    a4.set_xlabel(r"$\Delta$")
    a4.set_ylabel(r"$e_0(M=0)-e_0(\mathrm{aligned})$")
    a4.set_title(r"(e) energy difference (positive = aligned lower)")
    a4.set_yscale("symlog", linthresh=1e-3)

    # (f) aligned M vs Delta
    a5 = ax[1, 2]
    Mal = [es[d].get("M", np.nan) for d in Ds]
    a5.plot(Ds, Mal, "o-", ms=4.5, color="tab:green")
    a5.set_xlabel(r"$\Delta$")
    a5.set_ylabel(r"$M_{\rm aligned}$")
    a5.set_title(r"(f) aligned-branch $M$ vs $\Delta$")

    out = IO.figure_dir("fig_R1M2a_detail_E3")
    fig.savefig(os.path.join(out, "fig_R1M2a_detail_E3.pdf"))
    fig.savefig(os.path.join(out, "fig_R1M2a_detail_E3.png"), dpi=160)
    plt.close(fig)
    print("[fig] wrote", IO.rel(os.path.join(out, "fig_R1M2a_detail_E3.pdf")))


if __name__ == "__main__":
    sys.exit(main())
