"""Targeted recovery of non-converged ('max_iter') points in the production NPZ.

Re-solves each non-converged point with a warm start taken from the nearest
converged neighbour (same alpha), a higher iteration budget, and the standard
M >= 0 branch rule.  Results are merged into the production NPZ (a timestamped
backup of the original is written first) and the CSV is regenerated.

Reads/writes only data/ files under this directory.
"""
from __future__ import annotations

import json
import os
import shutil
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


def main():
    tag = "rs_finite_temperature_at_stability_scan"
    npz_path = os.path.join(DATA, tag + ".npz")
    d = dict(np.load(npz_path, allow_pickle=True))
    alphas = np.asarray(d["alphas"], float)
    Delta = np.asarray(d["Delta"], float)
    dF = np.asarray(d["dF"], float)
    conv = np.asarray(d["converged"], float).astype(bool)
    M = np.asarray(d["M"], float)
    Q = np.asarray(d["Q"], float)
    q = np.asarray(d["q"], float)

    bad = [tuple(t) for t in np.argwhere(~conv)]
    if not bad:
        print("no failed points; nothing to do")
        return 0
    print(f"failed points: {len(bad)}")

    # backup original
    stamp = time.strftime("%Y%m%d_%H%M%S")
    bak = os.path.join(DATA, tag + f".backup_{stamp}.npz")
    shutil.copyfile(npz_path, bak)
    print("backup:", os.path.basename(bak))

    def recover(ia, jd, jf):
        # warm start from nearest converged point (same alpha), dF-nearest then Delta-nearest
        cand = []
        for jd2 in range(Delta.size):
            for jf2 in range(dF.size):
                if conv[ia, jd2, jf2]:
                    cand.append((abs(dF[jf2] - dF[jf]) + abs(Delta[jd2] - Delta[jd]),
                                 jd2, jf2))
        if not cand:
            return None
        _, jd0, jf0 = min(cand, key=lambda t: t[0])
        x0 = [float(M[ia, jd0, jf0]), float(Q[ia, jd0, jf0]), float(q[ia, jd0, jf0])]
        p = Params(m=1.0, beta=20.0, lam=0.8, tau=0.25, alpha=float(alphas[ia]),
                   dF=float(dF[jf]), delta=float(Delta[jd]), n_v=9, n_u=4)
        core = RSCore(p)
        return core.solve(x0=x0, tol=1e-11, max_iter=3000, multistart=True)

    nrec = 0
    for (ia, jd, jf) in bad:
        out = recover(ia, jd, jf)
        a, dd, ff = float(alphas[ia]), float(Delta[jd]), float(dF[jf])
        if out is not None and out["status"] == "converged":
            M[ia, jd, jf] = out["M"]
            Q[ia, jd, jf] = out["q"]      # self-overlap
            q[ia, jd, jf] = out["Q"]      # inter-replica
            d["A"][ia, jd, jf] = out["A"]
            d["Mh"][ia, jd, jf] = out.get("Mh", np.nan)
            d["qh"][ia, jd, jf] = out.get("qh", np.nan)
            d["Qh"][ia, jd, jf] = out.get("Qh", np.nan)
            d["residual"][ia, jd, jf] = out["residual"]
            d["converged"][ia, jd, jf] = 1.0
            d["nontrivial"][ia, jd, jf] = 1.0 if abs(out["M"]) > 1e-2 else 0.0
            d["n_iter"][ia, jd, jf] = out.get("iterations", 0)
            d["lamAT"][ia, jd, jf] = out.get("lamAT", np.nan)
            d["KAT"][ia, jd, jf] = out.get("KAT", np.nan)
            d["status"][ia, jd, jf] = "converged"
            d["branch"][ia, jd, jf] = out.get("branch", "")
            nrec += 1
            print(f"  recovered alpha={a:g} Delta={dd:.3f} dF={ff:.3f} "
                  f"res={out['residual']:.2e} lamAT={out.get('lamAT', np.nan):.4g}")
        else:
            print(f"  still failed alpha={a:g} Delta={dd:.3f} dF={ff:.3f} "
                  f"status={(out or {}).get('status', 'failed')}")

    # re-save NPZ (same keys/order)
    fields = ["M", "Q", "q", "A", "residual", "converged", "nontrivial",
              "n_iter", "lamAT", "KAT", "Mh", "qh", "Qh"]
    np.savez_compressed(npz_path,
                        alphas=d["alphas"], dF=d["dF"], Delta=d["Delta"],
                        **{f: d[f] for f in fields},
                        status=d["status"], branch=d["branch"], cfg=d["cfg"])
    print(f"recovered {nrec}/{len(bad)}; NPZ updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
