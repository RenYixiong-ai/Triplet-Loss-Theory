"""Verification of the robustness figures (reads production data; writes logs).

Checks (writes only logs/verify_robustness.log):
  1. clean-section consistency: fresh residual <= 1e-10, Q >= q, M >= 0,
     lambda_AT > 0 (RS locally stable on the tracked branch);
  2. recovery: sigma=0 and epsilon=0 reproduce the clean accuracy and distances;
     at eps = eps_c the FGSM accuracy is 1/2 and D_-^2 = D_+^2;
  3. one-dimensional attack-moment quadrature: D_+-^2 change between GH orders
     64 -> 128 -> 256 (target <= 1e-6);
  4. cross-order + branch check: re-solve representative d_F points at
     (n_v, n_u) = (12, 6) from a cold start and compare with the production
     (10, 5) continuation (observables shift and branch uniqueness).
"""
from __future__ import annotations

import json
import math
import os
import sys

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
CFG_PATH = os.path.join(ROOT, "config", "robustness.json")

NL = chr(10)
lines = []


def log(*args):
    line = " ".join(map(str, args))
    print(line, flush=True)
    lines.append(line)


def gh_1d(n):
    x, w = np.polynomial.hermite.hermgauss(n)
    return np.sqrt(2.0) * x, w / np.sqrt(np.pi)


def dpm_from_mu_nu(mu, nu):
    return 2.0 * (nu + mu * mu), 2.0 * (nu - mu * mu)


def moment_check(label, a, b):
    last = None
    for n in (64, 128, 256):
        x, w = gh_1d(n)
        t = np.tanh(a + b * x)
        mu = float(np.sum(t * w))
        nu = float(np.sum(t * t * w))
        dm, dp = dpm_from_mu_nu(mu, nu)
        if last is not None:
            log(f"  {label} gh={n}: Dm2={dm:.9f} Dp2={dp:.9f} "
                f"(dDm2={abs(dm-last[0]):.2e} dDp2={abs(dp-last[1]):.2e})")
        else:
            log(f"  {label} gh={n}: Dm2={dm:.9f} Dp2={dp:.9f}")
        last = (dm, dp)


def main():
    with open(CFG_PATH) as fh:
        cfg = json.load(fh)
    clean = np.load(os.path.join(DATA, "robustness_clean_delta0p6.npz"))
    dF = clean["dF"]
    M = clean["M"]; Q = clean["Q"]; q = clean["q"]
    resi = clean["residual"]; lamAT = clean["lamAT"]
    kappa = clean["kappa"]; R1 = clean["R1"]; gamma1 = clean["gamma1"]
    conv = clean["converged"].astype(bool)
    Delta = cfg["Delta"]; m = cfg["m"]

    log("== 1. clean-section consistency ==")
    log("dF points", len(dF), "converged", int(conv.sum()), "/", len(dF))
    log("residual max (converged)", float(np.nanmax(resi[conv])))
    log("Q<q violations", int(np.sum(Q[conv] < q[conv] - 1e-12)))
    log("M<0", int(np.sum(M[conv] < 0)))
    log("lamAT min", float(np.nanmin(lamAT[conv])), "n(lamAT<0)", int(np.sum(lamAT[conv] < 0)))
    log("clean Acc range (sigma=0)", float(np.nanmin(norm_cdf(kappa / Delta))), float(np.nanmax(norm_cdf(kappa / Delta))))
    log("kappa range", float(np.nanmin(kappa[conv])), float(np.nanmax(kappa[conv])))
    log("R1 range", float(np.nanmin(R1[conv])), float(np.nanmax(R1[conv])))
    log("gamma1 range", float(np.nanmin(gamma1[conv])), float(np.nanmax(gamma1[conv])))

    g = np.load(os.path.join(DATA, "robustness_gaussian_delta0p6.npz"))
    f = np.load(os.path.join(DATA, "robustness_fgsm_delta0p6.npz"))
    sigma = g["sigma"]; eps = f["eps"]
    Acc_G = g["Acc"]; Dm2_G = g["Dm2"]; Dp2_G = g["Dp2"]
    Acc_F = f["Acc"]; Dm2_F = f["Dm2"]; Dp2_F = f["Dp2"]
    epsc = f["eps_c"]

    log("== 2. recovery checks ==")
    clean_acc = norm_cdf(kappa / Delta)
    log("Acc_G(sigma=0) vs clean: max|d|", float(np.nanmax(np.abs(Acc_G[:, 0] - clean_acc))))
    log("Acc_F(eps=0) vs clean: max|d|", float(np.nanmax(np.abs(Acc_F[:, 0] - clean_acc))))
    # at eps_c, Acc should be 0.5 and Dm2 == Dp2
    for dfv in (0.5, 1.0, 2.0, 4.0):
        i = int(np.argmin(np.abs(dF - dfv)))
        ec = epsc[i]
        if not np.isfinite(ec):
            continue
        je = int(np.argmin(np.abs(eps - ec)))
        log(f"  dF={dF[i]:.2f} eps_c={ec:.4f}: Acc_F={Acc_F[i,je]:.6f} "
            f"Dm2={Dm2_F[i,je]:.6f} Dp2={Dp2_F[i,je]:.6f} "
            f"|Dm2-Dp2|={abs(Dm2_F[i,je]-Dp2_F[i,je]):.2e}")

    log("== 3. 1D attack-moment quadrature ==")
    for dfv in (0.0, 1.0, 4.5):
        i = int(np.argmin(np.abs(dF - dfv)))
        if not conv[i]:
            continue
        sqQ = math.sqrt(max(Q[i], 0.0))
        # Gaussian at max sigma
        dsig = math.sqrt(Delta * Delta + sigma[-1] ** 2)
        moment_check(f"G dF={dF[i]:.2f} sigma={sigma[-1]:.2f}", m * M[i], dsig * sqQ)
        # FGSM at eps_c (a_eps ~ 0)
        ec = epsc[i]
        if np.isfinite(ec):
            a = m * M[i] - R1[i] * ec
            moment_check(f"F dF={dF[i]:.2f} eps=eps_c={ec:.4f}", a, Delta * sqQ)
        # FGSM at max eps
        a = m * M[i] - R1[i] * eps[-1]
        moment_check(f"F dF={dF[i]:.2f} eps={eps[-1]:.2f}", a, Delta * sqQ)

    log("== 4. cross-order + branch (cold restart at (12,6)) ==")
    for dfv in (0.0, 1.0, 4.5):
        i = int(np.argmin(np.abs(dF - dfv)))
        p = Params(m=1.0, beta=20.0, lam=0.8, tau=0.25, alpha=0.3,
                   dF=float(dF[i]), delta=0.6, n_v=12, n_u=6)
        core = RSCore(p)
        out = core.solve(tol=1e-11, max_iter=500, multistart=False)
        Qself = out.get("q", np.nan)  # self-overlap in rs_core convention
        acc = out.get("accuracy", np.nan)
        dm = out.get("Dminus2", np.nan)
        dp = out.get("Dplus2", np.nan)
        log(f"  dF={dF[i]:.2f} (12,6) M={out.get('M',np.nan):.7f} Acc={acc:.7f} "
            f"Dm2={dm:.7f} Dp2={dp:.7f} res={out.get('residual',np.nan):.2e} "
            f"lamAT={out.get('lamAT',np.nan):.3f}")
        log(f"           prod(10,5) M={M[i]:.7f} Acc={clean_acc[i]:.7f} "
            f"Dm2={Dm2_G[i,0]:.7f} Dp2={Dp2_G[i,0]:.7f} "
            f"dAcc={abs(acc-clean_acc[i]):.2e} dDm2={abs(dm-Dm2_G[i,0]):.2e} dDp2={abs(dp-Dp2_G[i,0]):.2e}")

    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "verify_robustness.log"), "w") as fh:
        fh.write(NL.join(lines) + NL)
    log("wrote logs/verify_robustness.log")


def norm_cdf(x):
    from scipy.special import erf
    return 0.5 * (1.0 + erf(np.asarray(x) / np.sqrt(2.0)))


if __name__ == "__main__":
    sys.exit(main())
