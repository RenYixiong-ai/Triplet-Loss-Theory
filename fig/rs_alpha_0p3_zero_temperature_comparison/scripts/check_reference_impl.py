"""check_reference_impl.py -- port fidelity check against the reference solver.

Imports the ORIGINAL zero-temperature implementation
    ../../limit_zero/code/zero_T_tau.py   (+ zero_T_core.py)
READ-ONLY and compares its saddle map, term by term, with the local
re-implementation in scripts/zt_core.py on identical states and identical
Gauss-Hermite node sets.  Byte-code writing is disabled before the import so
nothing is created inside the read-only workspace.

Output: logs/reference_impl_check.md
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common                                                     # noqa: E402
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np                                                # noqa: E402
import zt_core                                                    # noqa: E402

REPO = os.path.abspath(os.path.join(common.ROOT, "..", ".."))
EXT = os.path.join(REPO, "limit_zero", "code")
if EXT not in sys.path:
    sys.path.insert(0, EXT)

import zero_T_tau                                                 # noqa: E402

STATES = [
    (0.3, 0.5, 0.60, 1.20, 0.20),
    (0.3, 4.0, 0.88, 0.94, 0.30),
    (0.9, 2.0, 0.28, 0.39, 0.77),
    (1.5, 4.5, 0.03, 0.42, 4.00),
]
N_GH = 8


def main():
    lines = ["# Port fidelity: local zt_core vs limit_zero/code/zero_T_tau.py", ""]
    src_hashes = {}
    for f in ("zero_T_tau.py", "zero_T_core.py"):
        p = os.path.join(EXT, f)
        src_hashes[f] = {"path": p, "sha256": common.sha256_file(p)}
    lines += ["Sources (read-only):", ""]
    for k, v in src_hashes.items():
        lines.append("- %s  sha256 %s" % (k, v["sha256"]))
    lines += ["", "Local port: scripts/zt_core.py (see its header for the change log)",
              "", "Quadrature: Gauss-Hermite tensor product n_gh=%d for both." % N_GH, ""]
    lines.append("| Delta | dF | M | q | chi | max dF | d termM | d termQ | "
                 "d termChi | d envelope ell (weighted) | n nodes |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    worst = 0.0
    y = np.array([1.0, -1.0, 1.0])
    for (delta, dF, M, q, chi) in STATES:
        ref = zero_T_tau.ZeroTTauSolver(m=1.0, delta=delta, alpha=0.3, dF=dF,
                                        lam=0.8, tau=0.25, seed=0, use_gh=True,
                                        n_gh=N_GH)
        mine = zt_core.ZeroTSolver(m=1.0, delta=delta, alpha=0.3, dF=dF, lam=0.8,
                                   tau=0.25, mode="gh", n_gh=N_GH, env_impl="ref")
        same_nodes = bool(np.allclose(ref.v, mine.v) and np.allclose(ref.w, mine.w))
        Fr, dr = ref.saddle_map(np.array([M, q, chi]))
        Fm, dm = mine.saddle_map(np.array([M, q, chi]))
        dFv = float(np.max(np.abs(Fr - Fm))) if np.all(np.isfinite(Fr)) and \
            np.all(np.isfinite(Fm)) else np.inf
        worst = max(worst, dFv)
        # term-by-term comparison through each implementation's OWN envelope
        c = delta ** 2 * chi
        zbar = 1.0 * y[None, :] * M + delta * np.sqrt(q) * ref.v
        er = zero_T_tau.envelope_tau(zbar, dF, c, 0.25, rng_seed=0)
        em = zt_core.envelope_tau(zbar, dF, c, 0.25, seed=0)
        def terms(e):
            gh = e["ghat"]
            return (float(np.sum(ref.w * (gh[:, 0] + gh[:, 2] - gh[:, 1]))),
                    float(np.sum(ref.w * np.sum(ref.v * gh, axis=1))),
                    float(np.sum(ref.w * np.sum(e["u"] ** 2, axis=1))),
                    float(np.sum(ref.w * (e["psi"] if "psi" in e else e["ell"]))))
        tr, tm = terms(er), terms(em)
        lines.append("| %.2f | %.1f | %.2f | %.2f | %.2f | %.2e | %.2e | %.2e | %.2e | %.2e | %d |"
                     % (delta, dF, M, q, chi, dFv,
                        abs(tr[0] - tm[0]), abs(tr[1] - tm[1]),
                        abs(tr[2] - tm[2]), abs(tr[3] - tm[3]), ref.v.shape[0]))
        print(lines[-1], flush=True)
        if not same_nodes:
            lines.append("")
            lines.append("**WARNING: node sets differ for Delta=%.2f dF=%.1f**" % (delta, dF))
    lines += ["", "Worst map-component difference over all states: **%.3e**." % worst,
              "",
              "Note: agreement here validates the PORT (same equations, same node "
              "set, same inner multi-start template).  It says nothing about the "
              "quadrature accuracy of the Gauss-Hermite rule itself, which is a "
              "separate, measured problem (see logs/quadrature_diagnosis.md)."]
    common.write_meta_md(common.P("logs", "reference_impl_check.md"),
                         dict(zip(("h1", "h2"), ("", ""))))
    with open(common.P("logs", "reference_impl_check.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("worst map difference: %.3e" % worst)
    print("wrote logs/reference_impl_check.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
