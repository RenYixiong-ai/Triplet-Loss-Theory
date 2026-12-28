"""Verification of the finite-temperature AT stability scan (read-only on production data).

Checks (writes only logs/verify_at.log and data/boundary files under this directory):
  1. production-grid consistency per alpha: normalized residual <= 1e-10,
     Q >= q, M >= 0, A > 0, finite lambda_AT; counts of converged/failed.
  2. cross-check alpha = 0.3 against the fig/rs_alpha_0p3 production grid.
  3. locate candidate AT boundary: sign changes of lambda_AT between adjacent
     valid grid points (same alpha, dF- or Delta-neighbour), and the lambda_AT=0
     level on the raw grid.
  4. quadrature-order / branch re-check at representative points and candidate
     boundary points: re-solve at (n_v,n_u)=(9,4),(10,5),(12,6), report the
     lambda_AT shift, sign confirmation (two levels same sign and
     |lam_high| > 3 |lam_high - lam_prev|), and a cold-start multi-initial-value
     branch re-check.

Usage:
    python3 verify_at.py [data/<tag>.npz]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
os.environ.setdefault("TMPDIR", os.path.join(ROOT, "tmp"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "tmp", "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(ROOT, "tmp", "cache"))

from rs_core import Params, RSCore  # noqa: E402

DATA = os.path.join(ROOT, "data")
LOGS = os.path.join(ROOT, "logs")
REF_NPZ = os.path.join(ROOT, "..", "rs_alpha_0p3", "data", "rs_alpha_0p3_scan_final.npz")

NL = chr(10)
lines: list[str] = []


def log(*args):
    line = " ".join(map(str, args))
    print(line, flush=True)
    lines.append(line)


def solve_point(alpha, dF, delta, nv, nu, x0=None, multistart=True):
    p = Params(m=1.0, beta=20.0, lam=0.8, tau=0.25, alpha=alpha,
               dF=dF, delta=delta, n_v=nv, n_u=nu)
    core = RSCore(p)
    return core.solve(x0=x0, tol=1e-11, max_iter=500, multistart=multistart)


def main():
    npz_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        DATA, "rs_finite_temperature_at_stability_scan.npz")
    if not os.path.isabs(npz_path):
        npz_path = os.path.join(ROOT, npz_path)
    prod = np.load(npz_path, allow_pickle=True)
    alphas = np.asarray(prod["alphas"], float)
    dF = np.asarray(prod["dF"], float)
    Delta = np.asarray(prod["Delta"], float)
    cfg = json.loads(str(prod["cfg"]))

    M = np.asarray(prod["M"], float)
    Q = np.asarray(prod["Q"], float)     # self-overlap
    q = np.asarray(prod["q"], float)     # inter-replica
    A = np.asarray(prod["A"], float)
    res = np.asarray(prod["residual"], float)
    lam = np.asarray(prod["lamAT"], float)
    KAT = np.asarray(prod["KAT"], float)
    conv = np.asarray(prod["converged"], float).astype(bool)

    log("== production grid ==", os.path.basename(npz_path))
    log("cfg:", json.dumps(cfg, sort_keys=True))
    log("shape", M.shape, "alphas", list(map(float, alphas)))

    log("== 1. per-alpha consistency ==")
    per_alpha = []
    for ia, a in enumerate(alphas):
        c = conv[ia]
        lamc = lam[ia][c]
        viol_q = int(np.sum((Q[ia][c] < q[ia][c] - 1e-12)))
        viol_M = int(np.sum(M[ia][c] < 0))
        viol_A = int(np.sum(A[ia][c] <= 0))
        resmax = float(np.nanmax(res[ia][c])) if c.any() else np.nan
        nneg = int(np.nansum(lamc < 0))
        npos = int(np.nansum(lamc > 0))
        per_alpha.append(dict(alpha=a, conv=int(c.sum()), total=c.size,
                              resmax=resmax, viol_q=viol_q, viol_M=viol_M,
                              viol_A=viol_A, nneg=nneg, npos=npos,
                              lammin=float(np.nanmin(lamc)) if c.any() else np.nan,
                              lammax=float(np.nanmax(lamc)) if c.any() else np.nan))
        log(f"alpha={a:g}: conv {int(c.sum())}/{c.size}  resmax={resmax:.2e}  "
            f"Q<q={viol_q} M<0={viol_M} A<=0={viol_A}  "
            f"lamAT [{per_alpha[-1]['lammin']:.4g},{per_alpha[-1]['lammax']:.4g}]  "
            f"nneg={nneg} npos={npos}")

    log("== 2. cross-check alpha=0.3 vs fig/rs_alpha_0p3 ==")
    try:
        ref = np.load(os.path.realpath(REF_NPZ), allow_pickle=True)
        ref_dF = np.asarray(ref["dF"], float)
        ref_Delta = np.asarray(ref["Delta"], float)
        ref_lam = np.asarray(ref["lamAT"], float)
        ref_M = np.asarray(ref["M"], float)
        ia = int(np.argmin(np.abs(alphas - 0.3)))
        max_dlam = 0.0
        max_dM = 0.0
        nmatch = 0
        for jd, d0 in enumerate(Delta):
            rjd = int(np.argmin(np.abs(ref_Delta - d0)))
            if abs(ref_Delta[rjd] - d0) > 1e-6:
                continue
            for jf, f0 in enumerate(dF):
                rjf = int(np.argmin(np.abs(ref_dF - f0)))
                if abs(ref_dF[rjf] - f0) > 1e-6:
                    continue
                nmatch += 1
                max_dlam = max(max_dlam, abs(lam[ia, jd, jf] - ref_lam[rjd, rjf]))
                max_dM = max(max_dM, abs(M[ia, jd, jf] - ref_M[rjd, rjf]))
        log(f"matched {nmatch} grid points; max|d lamAT|={max_dlam:.3e}  max|d M|={max_dM:.3e}")
    except Exception as e:  # noqa: BLE001
        log("  cross-check unavailable:", e)

    log("== 3. candidate AT boundary (sign changes) ==")
    boundary_rows = []
    for ia, a in enumerate(alphas):
        # dF-neighbours (same Delta row) and Delta-neighbours (same dF column)
        pairs = []
        for jd in range(Delta.size):
            for jf in range(dF.size - 1):
                pairs.append(((jd, jf), (jd, jf + 1)))
        for jd in range(Delta.size - 1):
            for jf in range(dF.size):
                pairs.append(((jd, jf), (jd + 1, jf)))
        for (p1, p2) in pairs:
            v1, v2 = lam[ia][p1], lam[ia][p2]
            c1, c2 = conv[ia][p1], conv[ia][p2]
            if not (c1 and c2):
                continue
            if not (np.isfinite(v1) and np.isfinite(v2)):
                continue
            if v1 * v2 < 0:  # strict sign change
                boundary_rows.append(dict(alpha=a,
                                          D1=float(Delta[p1[0]]), dF1=float(dF[p1[1]]),
                                          lam1=float(v1),
                                          D2=float(Delta[p2[0]]), dF2=float(dF[p2[1]]),
                                          lam2=float(v2)))
    log(f"sign-change pairs (coarse grid): {len(boundary_rows)}")

    # per-alpha range of the sign-change boundary
    for ia, a in enumerate(alphas):
        br = [r for r in boundary_rows if abs(r["alpha"] - a) < 1e-9]
        if br:
            Ds = sorted({r["D1"] for r in br} | {r["D2"] for r in br})
            dFs = sorted({r["dF1"] for r in br} | {r["dF2"] for r in br})
            log(f"  alpha={a:g}: boundary touches Delta {Ds[0]}..{Ds[-1]}, "
                f"dF {dFs[0]}..{dFs[-1]} ({len(br)} sign-change pairs)")
        else:
            log(f"  alpha={a:g}: no sign change on this grid (all same sign)")

    log("== 4. quadrature-order + branch re-check ==")
    # representative points: one stable + one unstable + up to 2 boundary per alpha
    reps = []
    for ia, a in enumerate(alphas):
        c = conv[ia]
        lamc = np.where(c, lam[ia], np.nan)
        # stable rep: a well-inside-stable point (largest positive lamAT)
        js = np.unravel_index(int(np.nanargmax(lamc)), lamc.shape)
        reps.append((a, float(dF[js[1]]), float(Delta[js[0]]), "stable"))
        # unstable rep: a well-inside-unstable point (most negative lamAT)
        ju = np.unravel_index(int(np.nanargmin(lamc)), lamc.shape)
        if np.isfinite(lamc[ju]) and lamc[ju] < 0:
            reps.append((a, float(dF[ju[1]]), float(Delta[ju[0]]), "unstable"))
        # boundary: sign-change pairs with smallest |lam| (closest to zero)
        br = [r for r in boundary_rows if abs(r["alpha"] - a) < 1e-9]
        if br:
            br_sorted = sorted(br, key=lambda r: min(abs(r["lam1"]), abs(r["lam2"])))
            seen = set()
            for r in br_sorted:
                key = (round(r["dF1"], 2), round(r["D1"], 2))
                if key in seen:
                    continue
                seen.add(key)
                reps.append((a, r["dF1"], r["D1"], "boundary"))
                if len(seen) >= 2:
                    break

    def prod_solution(a, f0, d0):
        ia = int(np.argmin(np.abs(alphas - a)))
        jd = int(np.argmin(np.abs(Delta - d0)))
        jf = int(np.argmin(np.abs(dF - f0)))
        # rs_core solve() x-order is [M, self-overlap, inter-overlap]
        return [float(M[ia, jd, jf]), float(Q[ia, jd, jf]), float(q[ia, jd, jf])]

    confirm_rows = []
    for (a, f0, d0, kind) in reps:
        log(f"-- alpha={a:g} dF={f0:g} Delta={d0:g} ({kind})")
        x0 = prod_solution(a, f0, d0)
        log("   production (M,Qself,qinter)= %.7f %.7f %.7f" % tuple(x0))
        levels = {}
        for nv, nu in [(9, 4), (10, 5), (12, 6)]:
            out = solve_point(a, f0, d0, nv, nu, x0=x0, multistart=False)
            levels[(nv, nu)] = out
            log("   warm (nv,nu)=(%d,%d) status=%s res=%.2e M=%.7f lamAT=%.4g KAT=%.4g"
                % (nv, nu, out["status"], out.get("residual", np.nan),
                   out.get("M", np.nan), out.get("lamAT", np.nan),
                   out.get("KAT", np.nan)))
        hi, lo = levels[(12, 6)], levels[(9, 4)]
        same = (np.isfinite(hi.get("lamAT", np.nan)) and np.isfinite(lo.get("lamAT", np.nan))
                and hi["lamAT"] * lo["lamAT"] > 0)
        dlam = abs(hi.get("lamAT", np.nan) - lo.get("lamAT", np.nan))
        confirm = same and abs(hi["lamAT"]) > 3.0 * dlam
        log("   sign-confirm (warm, same branch): same=%s dlam=%.4g |lam_hi|=%.4g -> %s"
            % (same, dlam, abs(hi.get("lamAT", np.nan)),
               "CONFIRMED" if confirm else "UNDECIDED/FAILED"))
        confirm_rows.append(dict(alpha=a, dF=f0, Delta=d0, kind=kind,
                                 lam94=lo.get("lamAT", np.nan),
                                 lam105=levels[(10, 5)].get("lamAT", np.nan),
                                 lam126=hi.get("lamAT", np.nan),
                                 dlam=dlam, sign_same=bool(same),
                                 confirmed=bool(confirm)))
        # cold multi-start branch re-check + free-energy comparison (3 starts)
        best = None
        for x0c in (None, (0.3, 0.8, 0.10), (0.05, 0.0625, 1e-8)):
            c = solve_point(a, f0, d0, 9, 4, x0=x0c, multistart=False)
            fe = np.nan
            if c.get("status") == "converged":
                p = Params(m=1.0, beta=20.0, lam=0.8, tau=0.25, alpha=a,
                           dF=f0, delta=d0, n_v=9, n_u=4)
                core = RSCore(p)
                fe = core.free_energy(c["M"], c["q"], c["Q"])
            log("   cold x0=%s: status=%s M=%.6f lamAT=%.4g -beta f=%.6f"
                % (x0c, c["status"], c.get("M", np.nan), c.get("lamAT", np.nan), fe))
            if c.get("status") == "converged" and (best is None or fe > best[0]):
                best = (fe, c)
        if best is not None:
            log("   dominant cold branch: -beta f=%.6f M=%.6f lamAT=%.4g"
                % (best[0], best[1].get("M", np.nan), best[1].get("lamAT", np.nan)))

    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "verify_at.log"), "w") as fh:
        fh.write(NL.join(lines) + NL)

    # save boundary sign-change records and per-alpha summary to data/
    summary = dict(per_alpha=per_alpha, boundary_sign_changes=boundary_rows,
                   boundary_confirm=confirm_rows, cfg=cfg)
    with open(os.path.join(DATA, "at_boundary_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    log("wrote logs/verify_at.log and data/at_boundary_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
