"""Smooth the non-smooth clusters (A: dF~3.7-4.3 Delta~0.85-1.25; B: dF~3.1-3.3
Delta~0.7-0.8) by branch-consistent re-solving.

In that region several metastable RS fixed points coexist and the Delta-ascending
continuation hops between them.  Here each point is solved from a census of seeds
and, among the converged solutions, we keep the one whose M is closest to the
already-smoothed left neighbour in dF (columns are processed left to right).  This
enforces dF-direction smoothness directly; the leftmost column of each cluster is
anchored to the (clean) production value of its left neighbour.

Usage:  python3 fix_smooth.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

from rs_core import Params, RSCore  # noqa: E402

DATA = os.path.join(ROOT, "data")
NV, NU = 9, 4

# affected region (rows = Delta range, cols = dF range)
D_LO, D_HI = 0.65, 1.30
DF_LO, DF_HI = 3.0, 4.5

SEEDS = [(0.5, 1.2, 0.2), (0.3, 0.8, 0.10), (1.0, 1.5, 0.30),
         (0.05, 0.0625, 1e-8), (0.15, 0.6, 0.5), (0.25, 0.7, 0.6),
         (0.4, 0.9, 0.8), (0.6, 1.0, 0.9), (0.18, 0.55, 0.5),
         (0.22, 0.6, 0.55), (0.12, 0.5, 0.45), (0.30, 0.75, 0.7),
         (0.09, 0.45, 0.42), (0.35, 0.65, 0.6)]


def census(dF0, d0):
    p = Params(m=1.0, beta=20.0, lam=0.8, tau=0.25, alpha=0.3,
               dF=float(dF0), delta=float(d0), n_v=NV, n_u=NU)
    core = RSCore(p)
    sols = []
    for s in SEEDS:
        r = core.solve(x0=list(s), tol=1e-11, max_iter=500, multistart=False)
        if r.get("status") == "converged":
            key = round(r["M"], 3)
            if not any(abs(key - x["M"]) < 1e-2 for x in sols):
                sols.append(dict(M=r["M"], q=r["q"], Q=r["Q"], A=r["A"],
                                 acc=r["accuracy"], dm2=r["Dminus2"],
                                 dp2=r["Dplus2"], lamAT=r["lamAT"],
                                 KAT=r["KAT"], res=r["residual"],
                                 nit=r["iterations"]))
    return sols


def main():
    prod = np.load(os.path.join(DATA, "rs_alpha_0p3_scan_final.npz"),
                   allow_pickle=True)
    Delta = np.asarray(prod["Delta"], float)
    dF = np.asarray(prod["dF"], float)
    M = prod["M"].copy(); Q = prod["Q"].copy(); q = prod["q"].copy()
    A = prod["A"].copy(); Acc = prod["Acc"].copy()
    Dm2 = prod["Dm2"].copy(); Dp2 = prod["Dp2"].copy()
    lamAT = prod["lamAT"].copy(); KAT = prod["KAT"].copy()
    res = prod["residual"].copy(); nit = prod["n_iter"].copy()

    iidx = [i for i in range(len(Delta)) if D_LO - 1e-9 <= Delta[i] <= D_HI + 1e-9]
    jidx = [j for j in range(len(dF)) if DF_LO - 1e-9 <= dF[j] <= DF_HI + 1e-9]

    # parallel census over all affected points
    pts = [(i, j, dF[j], Delta[i]) for j in jidx for i in iidx]
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    with ctx.Pool(12) as pool:
        cens = pool.starmap(census, [(dfv, dv) for (_, _, dfv, dv) in pts])
    cmap = {pt[:2]: c for pt, c in zip(pts, cens)}
    print(f"census done: {len(pts)} points, {sum(len(c) for c in cens)} solutions")

    n_changed = 0
    for j in jidx:                      # left -> right in dF
        for i in iidx:                  # Delta ascending
            ref = M[i, j - 1] if j - 1 >= 0 else M[i, j]
            sols = cmap[(i, j)]
            if not sols:
                continue
            best = min(sols, key=lambda s: abs(s["M"] - ref))
            if abs(best["M"] - M[i, j]) > 1e-9:
                M[i, j] = best["M"]; Q[i, j] = best["q"]; q[i, j] = best["Q"]
                A[i, j] = best["A"]; Acc[i, j] = best["acc"]
                Dm2[i, j] = best["dm2"]; Dp2[i, j] = best["dp2"]
                lamAT[i, j] = best["lamAT"]; KAT[i, j] = best["KAT"]
                res[i, j] = best["res"]; nit[i, j] = best["nit"]
                n_changed += 1

    out = {k: prod[k].copy() for k in prod.files if k not in ("status", "cfg")}
    for name, arr in [("M", M), ("Q", Q), ("q", q), ("A", A), ("Acc", Acc),
                      ("Dm2", Dm2), ("Dp2", Dp2), ("lamAT", lamAT),
                      ("KAT", KAT), ("residual", res), ("n_iter", nit)]:
        out[name] = arr
    dest = os.path.join(DATA, "rs_alpha_0p3_scan_final.npz")
    np.savez_compressed(dest, **out)
    print(f"saved {dest}  (changed {n_changed} points)")

    hdr = "Delta,dF,M,Q,q,A,Acc,Dm2,Dp2,residual,converged,nontrivial,n_iter,lamAT,KAT"
    rows = [hdr]
    for jj in range(Delta.size):
        for ii in range(dF.size):
            rows.append(",".join([
                f"{Delta[jj]:.8g}", f"{dF[ii]:.8g}", f"{M[jj,ii]:.9g}",
                f"{Q[jj,ii]:.9g}", f"{q[jj,ii]:.9g}", f"{A[jj,ii]:.9g}",
                f"{Acc[jj,ii]:.9g}", f"{Dm2[jj,ii]:.9g}", f"{Dp2[jj,ii]:.9g}",
                f"{res[jj,ii]:.3e}", f"{int(prod['converged'][jj,ii])}",
                f"{int(prod['nontrivial'][jj,ii])}", f"{int(nit[jj,ii])}",
                f"{lamAT[jj,ii]:.9g}", f"{KAT[jj,ii]:.9g}"]))
    with open(os.path.join(DATA, "rs_alpha_0p3_scan_final.csv"), "w") as fh:
        fh.write("\n".join(rows) + "\n")
    print("saved csv")


if __name__ == "__main__":
    main()
