"""crosscheck_sympy.py -- independent (SymPy) recomputation of the RS map.

AGENTS.md section 2.4 asks for a Mathematica NIntegrate/FindRoot cross-check.
The Mathematica side is implemented in mathematica/python_crosscheck.wl (inner
integrals; verified to 1e-8) and mathematica/python_crosscheck_map.wl (map
assembly + fixed point).  The free Wolfram Engine on this machine rate-limits
kernel launches, so this script provides a *license-free* independent
implementation of the same quantities: the model g(z), H = phi_tau(g),
H_i, H_ij are re-derived symbolically with SymPy (instead of the analytic
numpy formulas of rs_core.py), the thermal averages are evaluated on the same
matched-frame nodes, and the map (Mh, qh, Qh, A, K_AT, lambda_AT) and the
fixed-point residual are compared with the python solver.

Usage: OMP_NUM_THREADS=1 python3 code/crosscheck_sympy.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rs_core as R  # noqa: E402


def build_symbolic():
    z1, z2, z3 = sp.symbols("z1 z2 z3", real=True)
    tau, dF = sp.symbols("tau dF", positive=True)
    t1, t2, t3 = sp.tanh(z1), sp.tanh(z2), sp.tanh(z3)
    g = (t1 - t3) ** 2 - (t1 - t2) ** 2 + dF
    H = tau * sp.log(1 + sp.exp(g / tau))
    zs = (z1, z2, z3)
    grad = [sp.diff(H, z) for z in zs]
    hess = [[sp.diff(H, a, b) for b in zs] for a in zs]
    gfun = sp.lambdify(zs + (tau, dF), g, "numpy")
    hfun = sp.lambdify(zs + (tau, dF), H, "numpy")
    gfun_ = [sp.lambdify(zs + (tau, dF), e, "numpy") for e in grad]
    hfun_ = [[sp.lambdify(zs + (tau, dF), e, "numpy") for e in row] for row in hess]
    return gfun, hfun, gfun_, hfun_


def main():
    gfun, hfun, gfun_, hfun_ = build_symbolic()
    maps = json.load(open(os.path.join(ROOT, "data", "crosscheck_map.json")))
    worst_map = 0.0
    worst_fixed = 0.0
    lines = ["# SymPy cross-check of the RS map (independent implementation)", ""]
    for i, rec in enumerate(maps, 1):
        pr = rec["params"]
        tau, beta, dF = pr["tau"], pr["beta"], pr["dF"]
        alpha, delta, lam = pr["alpha"], pr["delta"], pr["lam"]
        Mv, qv, Qv = pr["M"], pr["q"], pr["Q"]
        nd, wt = R.gh_nodes3(rec["n_u"])
        sumM = sumTherm = sumQ = sumK = 0.0
        for k, nd0 in enumerate(rec["nodes"]):
            zb = np.array(nd0["zbar"])
            chi = nd0["chi"]
            wst = np.array(nd0["wstar"])
            L = np.array(nd0["L"])
            xg = np.array(np.meshgrid(nd[range(len(nd))] if False else nd, nd, nd,
                                      indexing="ij")).reshape(3, -1).T
            pts = wst[None, :] + xg @ L.T
            wvec = pts - zb[None, :]
            z1, z2, z3 = pts[:, 0], pts[:, 1], pts[:, 2]
            h = hfun(z1, z2, z3, tau, dF)
            lw = (-beta * h - 0.5 * np.sum(wvec ** 2, axis=1) / chi
                  + 0.5 * np.sum(xg ** 2, axis=1))
            lw -= lw.max()
            w = np.exp(lw) * wt
            nrm = w.sum()
            ag = np.array([float(np.sum(w * gfun_[j](z1, z2, z3, tau, dF)) / nrm)
                           for j in range(3)])
            ao = np.array([[float(np.sum(w * gfun_[j](z1, z2, z3, tau, dF)
                                       * gfun_[l](z1, z2, z3, tau, dF)) / nrm)
                            for l in range(3)] for j in range(3)])
            ah = np.array([[float(np.sum(w * hfun_[j][l](z1, z2, z3, tau, dF)) / nrm)
                            for l in range(3)] for j in range(3)])
            C = beta ** 2 * (ao - np.outer(ag, ag)) - beta * ah
            sumM += rec["v_weights"][k] * (ag[0] + ag[2] - ag[1])
            sumTherm += rec["v_weights"][k] * float(np.trace(ah) - beta * np.trace(ao))
            sumQ += rec["v_weights"][k] * float(np.sum(ag ** 2))
            sumK += rec["v_weights"][k] * float(np.sum(C * C))
        Mh = -alpha * beta * pr["m"] * sumM
        qh = alpha * beta * delta ** 2 * sumTherm / 2.0
        Qh = -alpha * beta ** 2 * delta ** 2 * sumQ
        A = 2 * qh - Qh + beta * lam
        KAT = sumK
        lamAT = A ** 2 - alpha * delta ** 4 * KAT
        py = rec["map_small"]
        rel = max(abs(Mh - py["Mh"]) / abs(py["Mh"]), abs(qh - py["qh"]) / abs(py["qh"]),
                  abs(Qh - py["Qh"]) / abs(py["Qh"]), abs(KAT - py["KAT"]) / abs(py["KAT"]),
                  abs(lamAT - py["lamAT"]) / abs(py["lamAT"]))
        worst_map = max(worst_map, rel)
        st = rec["map_high"]
        AA = 2 * st["qh"] - st["Qh"] + beta * lam
        Mnew, Qnew = st["Mh"] / AA, (st["Mh"] ** 2 - st["Qh"]) / AA ** 2
        qnew = 1.0 / AA + Qnew
        fixed = max(abs(Mnew - Mv) / (1 + abs(Mv)), abs(qnew - qv) / (1 + abs(qv)),
                    abs(Qnew - Qv) / (1 + abs(Qv)))
        worst_fixed = max(worst_fixed, fixed)
        lines.append(f"- point {i} (alpha={alpha}, dF={dF}, delta={delta}, tau={tau}): "
                     f"SymPy Mh={Mh:.8f} vs python {py['Mh']:.8f}; "
                     f"K_AT {KAT:.6f} vs {py['KAT']:.6f}; "
                     f"lamAT {lamAT:.6f} vs {py['lamAT']:.6f}; rel = {rel:.2e}; "
                     f"fixed-point residual = {fixed:.2e}")
        print(lines[-1], flush=True)
    lines.append("")
    lines.append(f"- worst map relative error: {worst_map:.3e}")
    lines.append(f"- worst fixed-point residual: {worst_fixed:.3e}")
    verdict = ("PASS" if worst_map < 1e-4 and worst_fixed < 1e-4 else "FAIL")
    lines.append(f"- verdict (map < 1e-4 and fixed point < 1e-4): {verdict}")
    with open(os.path.join(ROOT, "logs", "crosscheck_sympy.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"worst map rel err = {worst_map:.3e}, worst fixed-point resid = "
          f"{worst_fixed:.3e} -> {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
