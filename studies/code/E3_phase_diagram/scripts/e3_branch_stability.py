"""e3_branch_stability.py -- aligned-branch (and M=0) local stability / spinodal.

R1-M2(a2/a3): to say which branch is thermodynamically dominant we must know
whether the aligned fixed point is a *local minimum* or a *saddle* of the RS
potential.  On the frozen-node natural iteration x_{n+1}=F(x) (zt_core), a fixed
point is an attractor iff the spectral radius rho(dF/dx) < 1; rho -> 1 marks a
fold (spinodal).  We therefore:

  1. enumerate fixed points at each grid point from many starts (M=0 branch
     pinned + the aligned inits + an explicit M-grid to catch near-trivial
     branches), cluster them,
  2. finite-difference the 3x3 Jacobian J = dF/dx at each branch representative,
  3. report eigenvalues, the M-direction derivative J[0,0] (= dF_M/dM, the
     aligned-branch analogue of lambda_align), spectral radius, and
     stable/saddle classification.

Output: data/processed/E3_phase_diagram/<tag>.csv  (one row per branch).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

import e3_io as IO
import e3_lib as L
import e3_phase_continuation as PC

# points for the stability survey: (alpha, Delta, dF)
POINTS = [
    # main line alpha=0.3, dF=2 (the merger / degeneracy region)
    (0.3, 0.4, 2.0), (0.3, 0.6, 2.0), (0.3, 0.8, 2.0), (0.3, 0.9, 2.0),
    (0.3, 1.0, 2.0), (0.3, 1.1, 2.0), (0.3, 1.2, 2.0),
    # alpha=0.8, dF=2 (strong-coupling side)
    (0.8, 0.8, 2.0), (0.8, 0.9, 2.0), (0.8, 1.0, 2.0),
    # alpha=1.2, dF=2
    (1.2, 0.6, 2.0), (1.2, 1.0, 2.0),
    # certify.points (independent-node-set certification)
    (0.3, 0.6, 0.0), (0.3, 0.9, 2.0), (1.2, 0.6, 2.0), (1.2, 1.0, 2.0),
]

# explicit near-trivial / small-M starts to catch the multiple small-M fixed
# points observed near Delta ~ 0.9 (the branch is fragile there).
M_GRID_INITS = [(m, 0.44, 1.27) for m in (0.000, 0.001, 0.005, 0.01, 0.05, 0.1, 0.3, 0.6)]

FIELDS = ["alpha", "dF", "Delta", "branch", "M", "q", "chi", "e0",
          "dFM_dM", "lambda_max_re", "eig0", "eig1", "eig2",
          "spectral_radius", "classifier",
          "residual", "n_members", "n_nodes", "node_seed"]


def jacobian(solver, x, hM=2e-4, hr=2e-5):
    """Central-difference Jacobian J = dF/dx of solver.saddle_map (3x3)."""
    x = np.asarray(x, dtype=float)
    J = np.zeros((3, 3))
    for i in range(3):
        h = hM if i == 0 else hr * max(abs(x[i]), 1.0)
        xp = x.copy(); xm = x.copy()
        xp[i] += h; xm[i] -= h
        Fp, _ = solver.saddle_map(xp)
        Fm, _ = solver.saddle_map(xm)
        if not np.all(np.isfinite(Fp)) or not np.all(np.isfinite(Fm)):
            return None
        J[:, i] = (Fp - Fm) / (2.0 * h)
    return J


def classify(J):
    ev = np.linalg.eigvals(J)
    rho = float(np.max(np.abs(ev)))
    lam_max_re = float(np.max(np.real(ev)))
    # A natural RS iteration x_{n+1}=F(x) has local-minimum fixed points iff all
    # real parts of eig(dF/dx) are < 1 (the free-energy Hessian H ~ C(I-J) with
    # C positive-definite).  The spectral radius alone is misleading (e.g. an
    # oscillatory eigenvalue -1.18 is still a local min).  A real eigenvalue
    # crossing +1 marks a fold (spinodal).
    cls = "stable" if lam_max_re < 1.0 else "saddle"
    return ev, rho, lam_max_re, cls


def cluster_points(rows, M_atol=5e-3, q_rtol=0.05, chi_rtol=0.05, trivial_M_tol=1e-3):
    """Merge +/-M mirror copies and near-trivial duplicates into one branch."""
    clusters = []
    for r in rows:
        placed = False
        for c in clusters:
            if (abs(abs(r["M"]) - abs(c["M"])) <= M_atol
                    and abs(r["q"] - c["q"]) <= q_rtol * max(abs(c["q"]), 1e-6)
                    and abs(r["chi"] - c["chi"]) <= chi_rtol * max(abs(c["chi"]), 1e-6)):
                c["members"].append(r)
                placed = True
                break
        if not placed:
            clusters.append(dict(M=r["M"], q=r["q"], chi=r["chi"], members=[r]))
    for c in clusters:
        rep = max(c["members"], key=lambda m: abs(m["M"]))  # aligned rep = max |M|
        c["M"] = float(rep["M"])
        c["q"] = float(rep["q"])
        c["chi"] = float(rep["chi"])
        c["e0"] = rep["e0"]
        c["label"] = "trivial" if abs(rep["M"]) < trivial_M_tol else "aligned"
    return clusters


def one_point(alpha, delta, dF, lam, tau, v, w, ref, cfg, env_kw, env_seed, out):
    # M=0 branch (pinned) -> trivial branch row
    m0 = L.solve_m0(alpha, delta, dF, lam, tau, v, w,
                    max_iter=int(cfg["solver"].get("max_iter", 400)),
                    tol=float(cfg["solver"].get("tol", 1e-10)),
                    damping=0.7,
                    fp_cap=int(cfg["solver"].get("fp_cap", 60)),
                    env_seed=env_seed, env_kw=env_kw)
    solver = L.ZeroTSolver(m=1.0, delta=delta, alpha=alpha, dF=dF, lam=lam,
                           tau=tau, v=v, w=w, env_impl="fast", env_seed=env_seed,
                           env_kw=env_kw)
    # aligned enumeration (no early break; all starts)
    al = L.solve_aligned(alpha, delta, dF, lam, tau, v, w, ref,
                         env_seed=env_seed, env_kw=env_kw,
                         outer=dict(tol=float(cfg["solver"].get("tol", 1e-10)),
                                    max_iter=int(cfg["solver"].get("max_iter", 400)),
                                    damping=float(cfg["solver"].get("damping", 1.0)),
                                    anderson=int(cfg["solver"].get("anderson", 8)),
                                    anderson_from=float(cfg["solver"].get("anderson_from", 0.05)),
                                    eta_floor=float(cfg["solver"].get("eta_floor", 0.5))),
                         early_break=False,
                         extra_inits=M_GRID_INITS)

    # build a unified row list: M=0 (pinned) + all aligned candidates
    rows = []
    if m0.get("converged") and np.isfinite(m0["q"]) and np.isfinite(m0["chi"]):
        ell = m0["obs"].get("ell", np.nan)
        e0 = L.e0_of(alpha, lam, 0.0, m0["q"], m0["chi"], ell)
        rows.append(dict(branch="m0", M=0.0, q=m0["q"], chi=m0["chi"], e0=e0,
                         residual=m0["residual"], ell_mean=ell, init="pinned"))
    for r in al:
        if not r.get("converged") or not np.isfinite(r["M"]):
            continue
        e0 = L.e0_of(alpha, lam, r["M"], r["q"], r["chi"], r.get("ell_mean", np.nan))
        rows.append(dict(branch="aligned" if abs(r["M"]) >= 1e-4 else "near_trivial",
                         M=r["M"], q=r["q"], chi=r["chi"], e0=e0,
                         residual=r.get("residual", np.nan),
                         ell_mean=r.get("ell_mean", np.nan), init=r.get("init", "")))

    # cluster (merge +/-M mirror copies and near-trivial duplicates)
    clusters = cluster_points(rows)

    # emit one row per cluster, with its Jacobian spectrum
    for c in clusters:
        x = np.array([c["M"], c["q"], c["chi"]], dtype=float)
        J = jacobian(solver, x)
        if J is None:
            continue
        ev, rho, lam_max_re, cls = classify(J)
        out.append(dict(
            alpha=alpha, dF=dF, Delta=delta, branch=c["label"],
            M=c["M"], q=c["q"], chi=c["chi"], e0=c["e0"],
            dFM_dM=float(J[0, 0]),
            lambda_max_re=lam_max_re,
            eig0=float(np.real(ev[0])), eig1=float(np.real(ev[1])), eig2=float(np.real(ev[2])),
            spectral_radius=rho, classifier=cls,
            residual=float(np.min([r["residual"] for r in rows if np.isfinite(r.get("residual", np.nan))] or [np.nan])),
            n_members=len(c["members"]), n_nodes=int(v.shape[0]), node_seed=int(cfg["quadrature"]["production"]["seed"])))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="2026-12-16_branch_stability")
    ap.add_argument("--nodes", type=int, default=8192)
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1])
    ap.add_argument("--config", default="phase_diagram_v1.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    cfg = IO.load_config(args.config)
    lam = cfg["fixed"]["lambda"]
    tau = cfg["fixed"]["tau"]
    from zt_quad import make_nodes
    v, w = make_nodes("sobol", args.nodes, cfg["quadrature"]["production"]["seed"])
    inner = cfg["solver"]["inner"]
    env_kw = dict(n_random=int(inner["n_random"]), max_newton=int(inner["max_newton"]),
                  res_tol=float(inner["res_tol"]), curv_tol=float(inner["curv_tol"]))
    env_seed = int(inner["env_seed"])
    ref, _ = PC.load_reference(cfg)
    PC._E1 = PC.load_e1_ref()

    k, n = args.shard
    pts = [p for i, p in enumerate(POINTS) if i % n == k]
    out = []
    for (a, d, f) in pts:
        try:
            one_point(a, d, f, lam, tau, v, w, ref, cfg, env_kw, env_seed, out)
        except Exception as exc:
            print(f"[e3-stab] point a={a} D={d} dF={f} EXC {exc}", flush=True)

    path = IO.data_path(f"{args.tag}_shard{k}of{n}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        for r in out:
            wr.writerow({k2: r.get(k2) for k2 in FIELDS})
    print(f"[e3-stab] wrote {IO.rel(path)} rows={len(out)} points={len(pts)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
