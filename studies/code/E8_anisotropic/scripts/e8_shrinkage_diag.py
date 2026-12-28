# =============================================================================
# e8_shrinkage_diag.py -- E8 spectral-shrinkage diagnostic figure.
#
# Usage:
#   cd code/E8_anisotropic
#   python3 scripts/e8_shrinkage_diag.py --config config/config.json
#
# Solves the power-law(gamma=1) spectrum at dF=1 and plots the per-eigenvalue
# weight variance w_k^2 ~ 1/A_k = 1/(beta*lam + (2 R^ - r^) lambda_k) against
# lambda_k, against the isotropic (uniform-weight) reference.
# =============================================================================
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.dirname(HERE)
CODE = os.path.dirname(PACKAGE)
sys.path.insert(0, os.path.join(CODE, "common"))

import rs_aniso as RA  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config) as fh:
        cfg = json.load(fh)

    b = cfg["base"]
    p = RA.AnisoParams(m=b["m"], beta=b["beta"], lam=b["lam"], tau=b["tau"],
                       alpha=b["alpha"], dF=1.0,
                       n_v=cfg["quadrature"]["n_v"], n_u=cfg["quadrature"]["n_u"])
    spec = RA.Spectrum.powerlaw(cfg["spectral_scan"]["trace_fixed_delta2"], 1.0, n=800)
    core = RA.AnisoRSCore(p, spec)
    o = core.solve()
    Rh, rh = o["Rh"], o["rh"]
    lam = spec.lambd
    A = p.beta * p.lam + (2.0 * Rh - rh) * lam
    w2 = (1.0 / A)
    w2 = w2 / w2.max()

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    order = np.argsort(lam)
    ax.loglog(lam[order], w2[order], "o-", ms=3, label=r"power-law $\gamma=1$ (shrinkage)")
    ax.axhline(1.0, color="k", ls="--", lw=1, label="isotropic (no shrinkage)")
    ax.set_xlabel(r"eigenvalue $\lambda_k$")
    ax.set_ylabel(r"weight variance $w_k^2$ (normalised)")
    ax.set_title(r"$w_k^2\propto 1/(\beta\lambda+(2\hat R-\hat r)\lambda_k)$")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(PACKAGE, cfg["output"]["figure_dir"], "fig_anisotropic_shrinkage.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    print(f"[E8] wrote {out}")
    print(f"  Rh={Rh:.3f} rh={rh:.3f}  R={o['R']:.5f} vs trace*Q={0.36*o['Q']:.5f} "
          f"(R<trace*Q confirms shrinkage)")


if __name__ == "__main__":
    main()
