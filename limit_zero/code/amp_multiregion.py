"""Extended AMP/GD/RS three-way comparison across regions (revision 14.6).

Beyond the linear regime (dF=5, Delta=0.3, alpha=1), runs instances at
(dF=2, Delta=0.5, alpha in {0.6, 1.0}) and (dF=2, Delta=0.3, alpha=0.6),
comparing M (Z2-normalized), q, Acc, D+^2, D-^2 with the RS reference and
reporting the per-instance KKT residuals.
"""
import csv
import numpy as np
from pathlib import Path

from amp_solver import (amp_tap_raw, gd_hinge, hinge_kkt_residual,
                        make_instance, instance_observables)
from zero_T_tau import ZeroTTauSolver
from zero_T_core import observables

DATA = Path(__file__).resolve().parent.parent / "data"

REGIONS = [
    dict(dF=5.0, Delta=0.3, alpha=1.0, seeds=[1, 2]),
    dict(dF=2.0, Delta=0.5, alpha=0.6, seeds=[1, 2]),
    dict(dF=2.0, Delta=0.5, alpha=1.0, seeds=[1, 2]),
    dict(dF=2.0, Delta=0.3, alpha=0.6, seeds=[1, 2]),
]
LAM = 0.8
FIELDS = ["N", "P", "Delta", "dF", "lambda", "m", "seed", "method",
          "converged", "nIter", "kktRel", "M", "q", "L", "refM", "refQ",
          "refAcc", "refDplus2", "refDminus2", "dM_rel", "dq_rel",
          "accDiff", "Dplus2Diff", "Dminus2Diff"]


def main():
    rows = []
    for reg in REGIONS:
        for N in [200, 500]:
            P = int(reg["alpha"] * N)
            # RS reference at the same parameters (production tau model)
            s = ZeroTTauSolver(m=1.0, delta=reg["Delta"], alpha=reg["alpha"],
                               dF=reg["dF"], lam=LAM, tau=0.02, seed=11,
                               n_samples=4096)
            x, conv, it, res, obs = s.solve(x0=np.array([1.5, 2.5, 1.25]),
                                            max_iter=200, tol=2e-4)
            refM, refQ = x[0], x[1]
            ref = observables(refM, refQ, x[2], 1.0, reg["Delta"],
                              reg["dF"], reg["alpha"], LAM) if conv else None
            print(f"region dF={reg['dF']} D={reg['Delta']} a={reg['alpha']}: "
                  f"RS conv={conv} M={refM:.4f} q={refQ:.4f} "
                  f"status={obs.get('status')}", flush=True)
            for seed in reg["seeds"]:
                X = make_instance(N, P, 1.0, reg["Delta"], seed)
                w0 = np.random.default_rng(seed).normal(0, 0.3, N)
                wA, cA, iA, rA, kkA = amp_tap_raw(X, w0, reg["dF"], LAM,
                                                  max_iter=500, tol=1e-8)
                wG, cG, iG, rG = gd_hinge(X, w0, reg["dF"], LAM, lr=0.01,
                                          max_iter=200000, tol=1e-8)
                obA = instance_observables(X, wA, reg["dF"], LAM)
                obG = instance_observables(X, wG, reg["dF"], LAM)
                kkG = hinge_kkt_residual(X, wG, reg["dF"], LAM)
                for meth, w, cc, ii, kk, ob in [
                        ("amp_tap_raw", wA, cA, iA, kkA, obA),
                        ("gd_hinge", wG, cG, iG, kkG, obG)]:
                    dM = abs(abs(ob["M"]) - abs(refM)) / max(abs(refM), 1e-12)
                    dq = abs(ob["q"] - refQ) / max(abs(refQ), 1e-12)
                    rows.append(dict(
                        N=N, P=P, Delta=reg["Delta"], dF=reg["dF"],
                        **{"lambda": LAM}, m=1.0, seed=seed, method=meth,
                        converged=int(cc), nIter=ii, kktRel=kk["rel"],
                        M=ob["M"], q=ob["q"], L=ob["L"],
                        refM=refM, refQ=refQ,
                        refAcc=ref["accuracy"] if ref else np.nan,
                        refDplus2=ref["Dplus2"] if ref else np.nan,
                        refDminus2=ref["Dminus2"] if ref else np.nan,
                        dM_rel=dM, dq_rel=dq,
                        accDiff=np.nan, Dplus2Diff=np.nan,
                        Dminus2Diff=np.nan))
                    print(f"  N={N} seed={seed} {meth}: d|M|={dM*100:.2f}% "
                          f"dq={dq*100:.2f}% kktRel={kk['rel']:.1e} "
                          f"||wA-wG||={np.linalg.norm(wA-wG):.2e}",
                          flush=True)
    out = DATA / "amp_vs_gd_vs_rs_multiregion.csv"
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
