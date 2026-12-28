"""check_envelope.py -- validate the fast envelope against the reference envelope.

Runs both minimisers (zt_core.envelope_tau, the multi-start reference ported from
limit_zero/code/zero_T_tau.py, and zt_quad.envelope_fast) on identical random
node batches covering the (Delta, dF, chi) regimes of the scan, and reports
objective agreement, which implementation found the lower objective, stationarity
and curvature certification, and the speed-up.

Output: logs/envelope_validation.md (and stdout).
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common                                                   # noqa: E402
import numpy as np                                              # noqa: E402
from zt_core import envelope_tau                                # noqa: E402
from zt_quad import envelope_fast, Y3                           # noqa: E402

CASES = [
    # (Delta, dF, M, q, chi, n)
    (0.10, 0.0, 0.20, 0.10, 0.60, 4000),
    (0.30, 2.0, 0.70, 0.63, 0.50, 4000),
    (0.60, 0.0, 0.14, 0.09, 1.00, 4000),
    (0.90, 2.0, 0.21, 0.44, 1.20, 4000),
    (1.20, 4.0, 0.10, 0.49, 4.00, 4000),
    (1.50, 4.5, 0.03, 0.42, 9.00, 4000),
]


def main():
    lines = ["# Envelope minimiser validation (fast vs reference multi-start)", ""]
    lines.append("| Delta | dF | chi | n | ref t (s) | fast t (s) | speedup | max dPsi | "
                 "n fast worse | max Psi excess | n_fail ref | n_fail fast | max d|u| |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    rng = np.random.default_rng(2026)
    bad = 0
    for (delta, dF, M, q, chi, n) in CASES:
        c = delta ** 2 * chi
        zbar = (1.0 * Y3[None, :] * M
                + delta * np.sqrt(q) * rng.standard_normal((n, 3)))
        t0 = time.time()
        eref = envelope_tau(zbar, dF, c, 0.25, seed=3)
        t1 = time.time()
        efast = envelope_fast(zbar, dF, c, 0.25, seed=3)
        t2 = time.time()
        ok = np.isfinite(eref["psi"]) & np.isfinite(efast["psi"])
        dpsi = np.max(np.abs(eref["psi"][ok] - efast["psi"][ok]))
        worse = efast["psi"] < eref["psi"] - 1e-9
        excess = np.max(np.where(worse, eref["psi"] - efast["psi"], 0.0))
        du = np.max(np.abs(eref["u"][ok] - efast["u"][ok]))
        if np.any(worse) or dpsi > 1e-7:
            bad += 1
        lines.append("| %.2f | %.1f | %.2f | %d | %.2f | %.2f | %.1fx | %.2e | %d | "
                     "%.2e | %d | %d | %.2e |"
                     % (delta, dF, chi, n, t1 - t0, t2 - t1, (t1 - t0) / max(t2 - t1, 1e-9),
                        dpsi, int(np.sum(worse)), excess, eref["n_fail"],
                        efast["n_fail"], du))
        print(lines[-1], flush=True)
    lines += ["", "Cases with the fast minimiser objectively worse or with "
                  "|dPsi| > 1e-7: **%d of %d**." % (bad, len(CASES))]
    with open(common.P("logs", "envelope_validation.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote logs/envelope_validation.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
