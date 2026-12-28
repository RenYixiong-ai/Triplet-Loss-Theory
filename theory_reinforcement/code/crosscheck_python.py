"""crosscheck_python.py -- reference values for the Mathematica cross-validation.

Writes:
  data/crosscheck_points.json : RS fixed points at random parameter points
      (solver rs_core.py, n_v=18, n_u=8) plus the map re-evaluated at the fixed
      point with two smaller quadratures.
  data/crosscheck_inner.json  : inner (u) integral draws at random (zbar, chi).
  data/crosscheck_map.json    : per-v-node data for a *small* outer quadrature
      (n_v=3, n_u=8) at the same fixed points, so that Mathematica can
        (i)  recompute the inner integrals by NIntegrate in the matched frame
             (the centre w* and the Cholesky factor L are handed over, so
             Mathematica needs no minimiser), and
        (ii) assemble Mh, qh, Qh, K_AT from its own thermal averages,
      and compare both against the python values.

Run: OMP_NUM_THREADS=1 python3 code/crosscheck_python.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rs_core as R  # noqa: E402


def node_data(core: R.RSCore, M, q, Q, nu):
    """Per-v-node matched-frame data and thermal averages (python side)."""
    p = core.p
    chi = p.delta ** 2 * (q - Q)
    zbar = p.m * core.y[None, :] * M + p.delta * math.sqrt(max(Q, 0.0)) * core.v
    core._w_star = None
    w = core._psi_min(zbar, chi, None)
    z = zbar + w
    h, hgrad, hhess = R.local_quantities(z, p.dF, p.tau)
    hess_psi = p.beta * hhess + np.eye(3)[None] / chi
    L = R._chol3(R._inv3(hess_psi))
    L = np.tril(L)                     # force exact lower-triangular (numpy keeps round-off)
    xu, wu = R.gh_nodes3(nu)
    zq = z[:, None, :] + np.einsum("nij,uj->nui", L, xu)
    nv, nu_ = zq.shape[0], zq.shape[1]
    h2, hg2, hh2 = R.local_quantities(zq.reshape(-1, 3), p.dF, p.tau)
    h2 = h2.reshape(nv, nu_)
    hg2 = hg2.reshape(nv, nu_, 3)
    hh2 = hh2.reshape(nv, nu_, 3, 3)
    wq = zq - zbar[:, None, :]
    logw = (-p.beta * h2 - 0.5 * np.sum(wq ** 2, axis=2) / chi
            + 0.5 * np.sum(xu ** 2, axis=1)[None, :])
    lmax = logw.max(axis=1)
    logw = logw - lmax[:, None]
    wgt = np.exp(logw) * wu[None, :]
    nrm = wgt.sum(axis=1)
    # unshifted Gauss-Hermite sum, i.e. the (2 Pi)^{-3/2} Int dx e^{-Psi} estimator
    I_true = nrm * np.exp(lmax)
    out = []
    for k in range(nv):
        wk = wgt[k] / nrm[k]
        ag = np.einsum("u,ui->i", wk, hg2[k])
        ah = np.einsum("u,uij->ij", wk, hh2[k])
        ao = np.einsum("u,ui,uj->ij", wk, hg2[k], hg2[k])
        out.append(dict(
            zbar=list(map(float, zbar[k])), chi=float(chi),
            wstar=list(map(float, w[k])),
            L=[[float(v) for v in row] for row in L[k]],
            I=float(I_true[k]),
            grad=[float(x) for x in hgrad[k]],
            H1=list(map(float, ag)), H2=[list(map(float, row)) for row in ao],
            H3=[list(map(float, row)) for row in ah]))
    # high-order reference for the normalisation (nu + 4 nodes, capped at 14)
    nu_hi = min(nu + 4, 14)
    xu2, wu2 = R.gh_nodes3(nu_hi)
    zq2 = z[:, None, :] + np.einsum("nij,uj->nui", L, xu2)
    nv2, nu2_ = zq2.shape[0], zq2.shape[1]
    h3, _, _ = R.local_quantities(zq2.reshape(-1, 3), p.dF, p.tau)
    h3 = h3.reshape(nv2, nu2_)
    wq2 = zq2 - zbar[:, None, :]
    lw2 = (-p.beta * h3 - 0.5 * np.sum(wq2 ** 2, axis=2) / chi
           + 0.5 * np.sum(xu2 ** 2, axis=1)[None, :])
    lmax2 = lw2.max(axis=1)
    lw2 = lw2 - lmax2[:, None]
    I_hi = (np.exp(lw2) * wu2[None, :]).sum(axis=1) * np.exp(lmax2)
    for k in range(nv):
        out[k]["I_hi"] = float(I_hi[k])
    return out, np.asarray(core.v).tolist(), np.asarray(core.wv).tolist()


def map_from_nodes(nodes, wv, p, M, q, Q):
    """Assemble Mh, qh, Qh, A, K_AT from the per-node thermal averages."""
    termM = sum(w * (nd["H1"][0] + nd["H1"][2] - nd["H1"][1]) for w, nd in zip(wv, nodes))
    trace = sum(w * (nd["H3"][0][0] + nd["H3"][1][1] + nd["H3"][2][2]
                     - p.beta * (nd["H2"][0][0] + nd["H2"][1][1] + nd["H2"][2][2]))
                for w, nd in zip(wv, nodes))
    termQ = sum(w * sum(nd["H1"][i] ** 2 for i in range(3)) for w, nd in zip(wv, nodes))
    KAT = 0.0
    for w, nd in zip(wv, nodes):
        C = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                C[i, j] = (p.beta ** 2 * (nd["H2"][i][j] - nd["H1"][i] * nd["H1"][j])
                           - p.beta * nd["H3"][i][j])
        KAT += w * float(np.sum(C * C))
    Mh = -p.alpha * p.beta * p.m * termM
    qh = p.alpha * p.beta * p.delta ** 2 * trace / 2.0
    Qh = -p.alpha * p.beta ** 2 * p.delta ** 2 * termQ
    A = 2 * qh - Qh + p.beta * p.lam
    return dict(Mh=float(Mh), qh=float(qh), Qh=float(Qh), A=float(A),
                KAT=float(KAT), lamAT=float(A ** 2 - p.alpha * p.delta ** 4 * KAT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20260917)
    ap.add_argument("--n-v-ref", type=int, default=18, dest="n_v_ref")
    ap.add_argument("--n-u-ref", type=int, default=8, dest="n_u_ref")
    ap.add_argument("--n-v-map", type=int, default=3, dest="n_v_map")
    ap.add_argument("--n-u-map", type=int, default=8, dest="n_u_map")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    draws = [(1.0, 20.0, 0.8, 0.25, 0.7, 1.3, 0.6),
             (1.0, 20.0, 0.8, 0.25, 1.7, 2.6, 0.9),
             (1.0, 20.0, 0.8, 0.10, 0.45, 3.4, 0.35)]

    points, maps = [], []
    for (m, beta, lam, tau, alpha, dF, delta) in draws:
        p = R.Params(m=m, beta=beta, lam=lam, tau=tau, alpha=alpha, dF=dF, delta=delta,
                     n_v=args.n_v_ref, n_u=args.n_u_ref)
        core = R.RSCore(p)
        out = core.solve(tol=1e-12)
        rec = dict(m=m, beta=beta, lam=lam, tau=tau, alpha=alpha, dF=dF, delta=delta,
                   M=out["M"], q=out["q"], Q=out["Q"], A=out["A"], KAT=out["KAT"],
                   lamAT=out["lamAT"], Mh=out["Mh"], qh=out["qh"], Qh=out["Qh"],
                   status=out["status"], residual=out["residual"])
        points.append(rec)
        print(f"[crosscheck] alpha={alpha} dF={dF} delta={delta} tau={tau} -> "
              f"{out['status']} M={out['M']:.10f}", flush=True)

        # small outer quadrature at the same fixed point
        c2 = R.RSCore(R.Params(m=m, beta=beta, lam=lam, tau=tau, alpha=alpha, dF=dF,
                               delta=delta, n_v=args.n_v_map, n_u=args.n_u_map))
        nodes, vnodes, wv = node_data(c2, out["M"], out["q"], out["Q"], args.n_u_map)
        mp = map_from_nodes(nodes, wv, c2.p, out["M"], out["q"], out["Q"])
        mp_high = None
        c3 = R.RSCore(R.Params(m=m, beta=beta, lam=lam, tau=tau, alpha=alpha, dF=dF,
                               delta=delta, n_v=args.n_v_ref, n_u=args.n_u_ref))
        st = c3._energy_stats(out["M"], out["q"], out["Q"])
        mp_high = {k: float(st[k]) for k in ("Mh", "qh", "Qh", "A", "KAT", "lamAT")}
        maps.append(dict(params=rec, n_v=args.n_v_map, n_u=args.n_u_map,
                         v_nodes=[list(map(float, v)) for v in vnodes],
                         v_weights=[float(w) for w in wv],
                         nodes=nodes, map_small=mp, map_high=mp_high))
        print(f"            map(nv={args.n_v_map}): Mh={mp['Mh']:.8f} KAT={mp['KAT']:.6f} "
              f"lamAT={mp['lamAT']:.6f}", flush=True)

    with open(os.path.join(ROOT, "data", "crosscheck_points.json"), "w") as fh:
        json.dump(points, fh, indent=1)
    with open(os.path.join(ROOT, "data", "crosscheck_map.json"), "w") as fh:
        json.dump(maps, fh, indent=1)
    print(f"[crosscheck] wrote {len(points)} points and {len(maps)} map records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
