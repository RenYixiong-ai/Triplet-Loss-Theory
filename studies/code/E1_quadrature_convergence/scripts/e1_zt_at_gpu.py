"""E1 GPU: batched torch/CUDA port of the zero-temperature AT evaluator.

Work package E1, check R1-M5(d) -> C2-GPU.

What this file is
-----------------
A faithful, batched re-implementation in torch (float64) of the validated CPU
reference path

    code/E1_quadrature_convergence/scripts/e1_zt_at.py
      solve_point -> code/common/zt_core.ZeroTSolver.solve
                  -> code/common/zt_quad.envelope_fast   (the heavy kernel)
      at_replicon0 -> envelope again + G = -Htau (I + c Htau)^-1 + KAT/lamAT0

The CPU reference and this port must agree on the same frozen node set; the
node set (Gauss-Hermite tensor product, code/common/zt_quad.nodes_gh) and the
multi-start random directions (`numpy.random.default_rng(env_seed)`) are
therefore generated with numpy in exactly the same way as the reference and
then uploaded to the device.  Everything that depends on the state (M, q, chi)
-- the damped Newton multi-start, the certification, the fallback refinement,
the fixed-point iteration with its damping/Anderson schedule, the envelope
re-evaluation and the AT replicon -- is torch.

Batching strategy: the saddle map F(M,q,chi) on a FROZEN node set is a
deterministic function of the state and every grid point is an independent
fixed-point problem, so a batch of grid points is advanced together and each
point is frozen as soon as its own residual < tol.  alpha, dF and Delta are
per-point tensors, so the batch does not have to align with the grid axes.  One
`envelope` call handles (batch_points x n_nodes x starts) Newton rows at once.

Modes
-----
    --mode validate   GPU vs CPU reference on the validation points of the
                      config; writes validation.csv with relative deviations.
    --mode bench      CPU (one core) per-point wall vs GPU batched throughput
                      on a small grid and several batch sizes.
    --mode grid       run a grid from the config (standard 360-point grid by
                      default, --grid dense for the 8004-point Fig. 6 grid).

Outputs (never overwrite a previous tag):
    <ROOT>/data/processed/E1_quadrature_convergence/<tag>/...

Honest numerical notes
----------------------
* float64 is used everywhere (Newton branch selection needs the dynamic range;
  fp32 was not attempted).
* The CPU reference's `batched_solve3` retries the WHOLE batch with a 1e-9
  Tikhonov shift when numpy raises LinAlgError; here the retry is row-wise and
  only applied to rows whose solve is non-finite.  Newton Hessians carry an
  exact I/c shift, so exact singularity is not observed in practice.
* `n_fallback` in the reference counts fallback PASSES (7 per failed set per
  envelope call), not nodes; replicated as such but kept only as a diagnostic.
* at_replicon0 ignores m (it uses y*M, m=1 folded in).  This port does the same
  and asserts model.m == 1.0 so the two agree.
* The Anderson candidate in the reference is only formed while the history
  length is <= 3: np.linalg.solve on the (3,k) reduced-QR factor R raises
  LinAlgError for k > 3.  This is a property of the reference implementation,
  replicated here exactly (k <= 3 only).
* In at_replicon0, tr(G^2) is evaluated from the eigenvalues of Htau:
  G and Htau share eigenvectors with eigenvalue -h/(1+c h), so
  tr(G^2) = sum_k (h_k/(1+c h_k))^2.  This is algebraically identical to the
  reference's G = -Htau (I+c Htau)^{-1} matrix product, but it cannot raise on
  a singular response matrix; such a point instead shows up as a huge KAT
  (documented; not observed on the production grid).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[3]                       # studies/ (local)
sys.path.insert(0, str(_HERE.parent))
_COMMON = _HERE.parents[2] / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

import torch  # noqa: E402

from zt_core import zeroT_observables          # numpy, cheap (240-node GH); read-only import
from zt_quad import nodes_gh, nodes_mc, nodes_sobol   # frozen node sets; read-only import

DT = torch.float64
Y3_NP = np.array([1.0, -1.0, 1.0])
DATA_ROOT = _ROOT / "data" / "processed" / "E1_quadrature_convergence"

# same fields as e1_zerot_at_grid.py so the CSV is directly comparable
BASE_FIELDS = ["alpha", "dF", "Delta", "tau", "m", "lam", "node_kind", "node_n",
               "node_seed", "env_seed", "status", "AT_status", "branch",
               "M", "q", "chi", "kappa", "Acc", "Dm2", "Dp2",
               "lamAT0", "KAT", "n_fail", "fail_mass", "residual", "n_iter",
               "n_eval", "wall_s"]
GPU_FIELDS = ["device", "batch_points", "wall_share_s", "implement",
              "gpu_timing_source", "start_id", "damping_used"]


# ===========================================================================
# small shape helpers
# ===========================================================================
def _cw(c, shape):
    """Broadcast c to the row shape of u (leading dims): c (R,) with shape (R,)
    or (S,R);, c (1,R) with shape (S,R)."""
    if not torch.is_tensor(c):
        c = torch.as_tensor(c, dtype=DT)
    while c.ndim < len(shape):
        c = c.unsqueeze(0)
    return c.expand(shape)


def _eye(device):
    return torch.eye(3, dtype=DT, device=device)


# ===========================================================================
# torch kernels (float64), mirroring code/common/zt_quad.py
# ===========================================================================
def geom_t(z):
    """g (without dF), grad g, Hess g from one set of tanh evaluations.

    z: (..., 3) -> g (...,), grad (..., 3), H (..., 3, 3).  Same formulas as
    zt_quad._geom (= zt_core.g_of/grad_g/hess_g).
    """
    t = torch.tanh(z)
    t1, t2, t3 = t[..., 0], t[..., 1], t[..., 2]
    s1 = 1.0 - t1 * t1
    s2 = 1.0 - t2 * t2
    s3 = 1.0 - t3 * t3
    g = (t1 - t3) ** 2 - (t1 - t2) ** 2
    gr = torch.stack([2.0 * s1 * (t2 - t3),
                      2.0 * s2 * (t1 - t2),
                      2.0 * s3 * (t3 - t1)], dim=-1)
    H = torch.zeros(z.shape[:-1] + (3, 3), dtype=DT, device=z.device)
    H[..., 0, 0] = -4.0 * t1 * (t2 - t3) * s1
    H[..., 1, 1] = -2.0 * s2 * s2 - 4.0 * t2 * (t1 - t2) * s2
    H[..., 2, 2] = 2.0 * s3 * s3 - 4.0 * t3 * (t3 - t1) * s3
    H[..., 0, 1] = H[..., 1, 0] = 2.0 * s1 * s2
    H[..., 0, 2] = H[..., 2, 0] = -2.0 * s1 * s3
    return g, gr, H


def softplus_stable_t(g, tau):
    a = g / tau
    ab = a.abs()
    t = torch.log1p(torch.exp(-ab))
    return tau * torch.where(a > 0, a + t, t)


def sigmoid_stable_t(g, tau):
    a = g / tau
    ab = a.abs()
    e = torch.exp(-ab)
    den = 1.0 + e
    return torch.where(a > 0, 1.0 / den, e / den)


def psi_t(zb, dF, c, tau, u):
    """phi_tau(g(zb+u)) + |u|^2/(2c); c, dF broadcast to u.shape[:-1]."""
    rows = u.shape[:-1]
    g, _, _ = geom_t(zb + u)
    return (softplus_stable_t(g + _cw(dF, rows), tau)
            + (u * u).sum(-1) / (2.0 * _cw(c, rows)))


def derivs_t(zb, dF, c, tau, u):
    """g, lam, grad g, grad psi, Hess psi (reference: zt_quad._derivs)."""
    rows = u.shape[:-1]
    g, gr, H = geom_t(zb + u)
    g = g + _cw(dF, rows)
    lam = sigmoid_stable_t(g, tau)
    cw = _cw(c, rows)
    grad = lam[..., None] * gr + u / cw[..., None]
    hess = (lam[..., None, None] * H
            + ((lam * (1.0 - lam) / tau)[..., None, None])
            * gr[..., :, None] * gr[..., None, :]
            + _eye(u.device) / cw[..., None, None])
    return g, lam, gr, grad, hess


def solve3_t(A, b):
    """Batched symmetric 3x3 solve (closed form), reference: batched_solve3.

    Newton/certification Hessians are symmetric by construction, so the solve is
    the adjugate/Cramer rule; this avoids a batched cuSOLVER call per Newton
    iteration, which dominates the A10 fp64 wall time (A10 fp64 is 1/64 of
    fp32).  Rows with an exactly singular / non-finite result get the same 1e-9
    Tikhonov retry as the reference (on those rows only).
    """
    a, d, e = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    bb, f = A[..., 1, 1], A[..., 1, 2]
    c = A[..., 2, 2]
    c00 = bb * c - f * f
    c01 = f * e - d * c
    c02 = d * f - e * bb
    c11 = a * c - e * e
    c12 = e * d - a * f
    c22 = a * bb - d * d
    det = a * c00 + d * c01 + e * c02
    invdet = 1.0 / det
    x0 = (c00 * b[..., 0] + c01 * b[..., 1] + c02 * b[..., 2]) * invdet
    x1 = (c01 * b[..., 0] + c11 * b[..., 1] + c12 * b[..., 2]) * invdet
    x2 = (c02 * b[..., 0] + c12 * b[..., 1] + c22 * b[..., 2]) * invdet
    x = torch.stack([x0, x1, x2], dim=-1)
    bad = ~torch.isfinite(x).all(dim=-1)
    if bool(bad.any()):
        Ab = A[bad] + 1e-9 * _eye(A.device)
        xb = torch.linalg.solve(Ab, b[bad].unsqueeze(-1)).squeeze(-1)
        x = x.clone()
        x[bad] = xb
    return x


def _sym3_eigs(A):
    """All three eigenvalues (ascending) of a symmetric 3x3 matrix, closed form
    (trigonometric method).  Returns (..., 3)."""
    a, d, e = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    bb, f = A[..., 1, 1], A[..., 1, 2]
    c = A[..., 2, 2]
    p1 = d * d + e * e + f * f
    q = (a + bb + c) / 3.0
    p2 = (a - q) ** 2 + (bb - q) ** 2 + (c - q) ** 2 + 2.0 * p1
    p = torch.sqrt(p2 / 6.0)
    ps = torch.where(p > 1e-300, p, torch.ones_like(p))
    b00, b11, b22 = (a - q) / ps, (bb - q) / ps, (c - q) / ps
    b01, b02, b12 = d / ps, e / ps, f / ps
    detB = (b00 * (b11 * b22 - b12 * b12)
            - b01 * (b01 * b22 - b12 * b02)
            + b02 * (b01 * b12 - b11 * b02))
    r = torch.clamp(detB / 2.0, -1.0, 1.0)
    phi = torch.acos(r) / 3.0
    two_p = 2.0 * p
    e_hi = q + two_p * torch.cos(phi)                      # largest
    e_mid = q + two_p * torch.cos(phi + 4.0 * math.pi / 3.0)
    e_lo = q + two_p * torch.cos(phi + 2.0 * math.pi / 3.0)  # smallest
    out = torch.stack([e_lo, e_mid, e_hi], dim=-1)
    deg = p <= 1e-300
    if bool(deg.any()):
        out[deg] = q[deg].unsqueeze(-1)
    return out


def min_eig_t(hess):
    """Smallest eigenvalue, inf for non-finite matrices (reference: _certify_fast)."""
    lead = hess.shape[:-2]
    flat = hess.reshape(-1, 3, 3)
    n = flat.shape[0]
    eig = torch.full((n,), float("inf"), dtype=DT, device=hess.device)
    fin = torch.isfinite(flat.reshape(n, -1)).all(dim=1)
    if bool(fin.any()):
        eig[fin] = _sym3_eigs(flat[fin])[..., 0]
    return eig.reshape(lead)


def newton_t(zb, u0, dF, c, tau, max_iter=25, res_tol=1e-11, bt=10,
              stall_limit=2):
    """Damped Newton with per-row backtracking on the true tau objective.

    Same algorithm as zt_quad._newton_fast, vectorised over the leading batch
    dimension of u0: zb is (R,3), c and dF are broadcastable to u0.shape[:-1],
    u0 is (...,R,3).  The masking is algebraically identical to the reference's
    row-subsetting (inactive rows cannot be updated).
    """
    u = u0.clone()
    rows = u.shape[:-1]
    stalled = torch.zeros(rows, dtype=torch.int32, device=u.device)
    prev = torch.full(rows, float("inf"), dtype=DT, device=u.device)
    for _ in range(max_iter):
        g, lam, gr, grad, hess = derivs_t(zb, dF, c, tau, u)
        cw = _cw(c, rows)
        rn = grad.norm(dim=-1)
        cv = rn < res_tol * (1.0 + u.norm(dim=-1))
        if bool(cv.all()):
            break
        cur = softplus_stable_t(g, tau) + (u * u).sum(-1) / (2.0 * cw)
        better = cur < prev * (1.0 - 1e-15)
        stalled = torch.where(better, torch.zeros_like(stalled), stalled + 1)
        prev = torch.minimum(prev, cur)
        if bool((cv | (stalled >= stall_limit)).all()):
            break
        du = -solve3_t(hess, grad)
        bad = ~torch.isfinite(du).all(dim=-1)
        if bool(bad.any()):
            du = torch.where(bad[..., None], -grad * 0.5 * cw[..., None], du)
        step = torch.ones_like(cur)
        active = ~cv
        sub_cur = cur
        for _bt in range(bt):
            if not bool(active.any()):
                break
            unew = u + step[..., None] * du
            pnew = psi_t(zb, dF, cw, tau, unew)
            ok = active & (pnew <= sub_cur
                           + 1e-13 * torch.maximum(torch.ones_like(sub_cur),
                                                   sub_cur.abs()))
            u = torch.where(ok[..., None], unew, u)
            sub_cur = torch.where(ok, pnew, sub_cur)
            active = active & ~ok
            step = torch.where(active, 0.5 * step, step)
        stuck = active
        if bool(stuck.any()):
            u = torch.where(stuck[..., None], u - 0.5 * cw[..., None] * grad, u)
    return u


def certify_t(zb, dF, c, tau, u, res_tol=3e-8, curv_tol=-1e-10):
    """Stationarity + second-order + objective (reference: _certify_fast)."""
    rows = u.shape[:-1]
    g, lam, gr, grad, hess = derivs_t(zb, dF, c, tau, u)
    rn = grad.norm(dim=-1) / (1.0 + u.norm(dim=-1))
    eig = min_eig_t(hess)
    psi = softplus_stable_t(g, tau) + (u * u).sum(-1) / (2.0 * _cw(c, rows))
    ok = (rn < res_tol) & (eig > curv_tol) & torch.isfinite(u).all(dim=-1)
    return psi, rn, eig, ok, g, lam, gr


def fallback_refine_t(zb, u0, dF, c, tau, max_iter=200):
    """Eigenvalue-shifted damped Newton (reference: zt_core._fallback_refine)."""
    u = u0.clone()
    eye = _eye(u.device)
    rows = u.shape[:-1]
    for _ in range(max_iter):
        _, _, _, grad, hess = derivs_t(zb, dF, c, tau, u)
        rn = grad.norm(dim=-1) / (1.0 + u.norm(dim=-1))
        if bool((rn < 3e-9).all()):
            break
        ev = min_eig_t(hess)
        shift = torch.clamp(1.0 - ev, min=0.0)
        step = solve3_t(hess + shift[..., None, None] * eye, grad)
        g, _, _, _, _ = derivs_t(zb, dF, c, tau, u)
        cur = softplus_stable_t(g, tau) + (u * u).sum(-1) / (2.0 * _cw(c, rows))
        alpha = torch.ones_like(cur)
        moved = torch.zeros_like(cur, dtype=torch.bool)
        for _bt in range(60):
            pend = ~moved
            if not bool(pend.any()):
                break
            unew = u - alpha[..., None] * step
            pnew = psi_t(zb, dF, c, tau, unew)
            good = (pnew <= cur) & pend
            u = torch.where(good[..., None], unew, u)
            moved = moved | good
            alpha = torch.where(pend & ~good, 0.5 * alpha, alpha)
        if not bool(moved.any()):
            break
    return u


def envelope_t(zb, dF, c, tau, dirs, n_random=20, max_newton=25,
               res_tol=3e-8, curv_tol=-1e-10, radii=(0.5, 1.0, 2.0, 4.0)):
    """Multi-start minimisation of the tau envelope (reference: zt_quad.envelope_fast).

    zb : (R,3) zbar rows (R = batch_points * n_nodes for the batched driver)
    c, dF : (R,)  Delta^2 chi and dF per row
    dirs  : (n_random, R, 3) pre-generated unit random directions (same numpy
            draws as the reference; see make_dirs)
    Returns the reference contract with (R,) tensors.
    """
    R, device = zb.shape[0], zb.device
    grad0 = geom_t(zb)[1]                       # grad_g(zbar)
    cb = c.view(1, R)
    dfb = dF.view(1, R)
    starts = [torch.zeros((R, 3), dtype=DT, device=device),
              -c[:, None] * grad0,
              c[:, None] * grad0]
    for k in range(int(n_random)):
        starts.append(c[:, None] * radii[k % len(radii)] * dirs[k])
    u0 = torch.stack(starts, dim=0)             # (S,R,3)

    # one Newton sweep over all starts at once, then the per-start best update
    u_all = newton_t(zb, u0, dfb, cb, tau, max_iter=max_newton)
    psi, rn, eig, ok, g, lam, gr = certify_t(zb, dfb, cb, tau, u_all,
                                             res_tol, curv_tol)
    best_u = torch.zeros((R, 3), dtype=DT, device=device)
    best_psi = torch.full((R,), float("inf"), dtype=DT, device=device)
    best_res = torch.full((R,), float("inf"), dtype=DT, device=device)
    best_eig = torch.full((R,), float("inf"), dtype=DT, device=device)
    best_start = torch.full((R,), -1, dtype=torch.int16, device=device)
    n_fb = 0
    for si in range(u_all.shape[0]):
        better = ok[si] & (psi[si] <= best_psi + 1e-13
                           * torch.maximum(torch.ones_like(best_psi),
                                           best_psi.abs()))
        best_u = torch.where(better[:, None], u_all[si], best_u)
        best_psi = torch.where(better, psi[si], best_psi)
        best_res = torch.where(better, rn[si], best_res)
        best_eig = torch.where(better, eig[si], best_eig)
        best_start = torch.where(better, torch.full_like(best_start, si),
                                 best_start)

    failed = ~torch.isfinite(best_psi)
    if bool(failed.any()):
        idx = torch.nonzero(failed, as_tuple=True)[0]
        zb_f, g0, c_f, df_f = zb[idx], grad0[idx], c[idx], dF[idx]
        for k, s in enumerate((0.0, -0.25, -1.0, -4.0, 0.25, 1.0, 4.0)):
            u0f = torch.zeros_like(g0) if s == 0.0 else s * c_f[:, None] * g0
            uk = fallback_refine_t(zb_f, u0f, df_f, c_f, tau)
            psif, rnf, eigf, okf, gf, lamf, grf = certify_t(
                zb_f, df_f, c_f, tau, uk, res_tol, curv_tol)
            better = okf & (psif <= best_psi[idx] + 1e-13)
            jj = idx[better]
            best_u[jj] = uk[better]
            best_psi[jj] = psif[better]
            best_res[jj] = rnf[better]
            best_eig[jj] = eigf[better]
            best_start[jj] = torch.full_like(best_start[jj], 100 + k)
            n_fb += 1

    failed = ~torch.isfinite(best_psi)
    u = best_u.clone()
    if bool(failed.any()):
        u[failed] = float("nan")
    zstar = zb + u
    g, gr, _ = geom_t(zstar)
    g = g + dF
    lam = sigmoid_stable_t(g, tau)
    ghat = lam[:, None] * gr
    if bool(failed.any()):
        ghat[failed] = float("nan")
    return dict(u=u, zstar=zstar, ghat=ghat, psi=best_psi,
                status=(~torch.isfinite(best_psi)).to(torch.int8),
                kkt_res=best_res, min_eig=best_eig, start_id=best_start,
                n_fail=int((~torch.isfinite(best_psi)).sum().item()),
                n_fallback=int(n_fb))


def make_dirs(n_nodes, n_random, seed, device):
    """Exactly the reference's random directions: a fresh default_rng(seed) per
    envelope call, directions independent of the state -> generate once."""
    rng = np.random.default_rng(int(seed))
    out = []
    for _ in range(int(n_random)):
        d = rng.normal(size=(n_nodes, 3))
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        out.append(d)
    return torch.as_tensor(np.ascontiguousarray(np.stack(out)), dtype=DT,
                           device=device)        # (n_random, n_nodes, 3)


# ===========================================================================
# batched zero-T saddle solver (mirrors zt_core.ZeroTSolver + e1_zt_at.solve_point)
# ===========================================================================
class TorchZeroT:
    def __init__(self, model, node, env_kw, solver, device):
        self.device = device
        self.m = float(model["m"])
        self.lam = float(model["lam"])
        self.tau = float(model["tau"])
        self.node_kind = str(node["kind"])
        self.node_n = int(node["n"])
        self.node_seed = int(node.get("seed", 0))
        self.env_seed = int(solver.get("env_seed", 0))
        self.x0 = tuple(float(v) for v in solver.get("x0", (0.5, 1.2, 0.2)))
        self.tol = float(solver.get("tol", 1e-8))
        self.max_iter = int(solver.get("max_iter", 300))
        self.damping = float(solver.get("damping", 1.0))
        self.anderson = int(solver.get("anderson", 8))
        self.anderson_from = float(solver.get("anderson_from", 0.05))
        self.eta_floor = float(solver.get("eta_floor", 0.5))
        self.n_random = int(env_kw.get("n_random", 20))
        self.max_newton = int(env_kw.get("max_newton", 25))
        # The frozen node set is ALWAYS generated on the CPU with the
        # read-only common code and then transferred: the GPU never draws nodes
        # (this is what makes the GPU run pointwise comparable with the CPU
        # reference).  kind in {gh, sobol, mc}.
        if self.node_kind == "gh":
            v_np, w_np = nodes_gh(self.node_n)
        elif self.node_kind == "sobol":
            v_np, w_np = nodes_sobol(self.node_n, self.node_seed)
        elif self.node_kind == "mc":
            v_np, w_np = nodes_mc(self.node_n, self.node_seed)
        else:
            raise ValueError("unknown node_kind %r" % (self.node_kind,))
        self.v = torch.as_tensor(np.ascontiguousarray(v_np), dtype=DT,
                                 device=device)                  # (n,3)
        self.w = torch.as_tensor(np.ascontiguousarray(w_np), dtype=DT,
                                 device=device)                  # (n,)
        self.n_nodes = int(self.v.shape[0])
        self.dirs1 = make_dirs(self.n_nodes, self.n_random, self.env_seed, device)
        self.Y3 = torch.as_tensor(Y3_NP, dtype=DT, device=device)

    def _envelope_grid(self, zbar, c, dF):
        """zbar (B,n,3), c (B,), dF (B,) -> envelope dict with (B*n,) rows."""
        B = zbar.shape[0]
        cb = c.repeat_interleave(self.n_nodes)
        dfb = dF.repeat_interleave(self.n_nodes)
        dirs = self.dirs1[:, None].expand(-1, B, -1, -1).reshape(
            -1, B * self.n_nodes, 3)             # (n_random, B*n, 3)
        return envelope_t(zbar.reshape(-1, 3), dfb, cb, self.tau, dirs,
                          n_random=self.n_random, max_newton=self.max_newton)

    def map_eval(self, x, alpha, dF, delta):
        """x (B,3), alpha/dF/delta (B,) -> F (B,3) (NaN if not finite), diag.

        Reference: zt_core.ZeroTSolver.saddle_map.
        """
        B, dev = x.shape[0], self.device
        M, q, chi = x[:, 0], x[:, 1], x[:, 2]
        F = torch.full((B, 3), float("nan"), dtype=DT, device=dev)
        diag = dict(n_fail=torch.zeros(B, dtype=torch.long, device=dev),
                    fail_mass=torch.zeros(B, dtype=DT, device=dev),
                    n_fallback=0, status=["invalid_state"] * B)
        valid = (torch.isfinite(x).all(dim=1) & (q > 1e-14) & (chi > 1e-10))
        if not bool(valid.any()):
            return F, diag
        vi = torch.nonzero(valid, as_tuple=True)[0]
        Mv, qv, chiv = M[vi], q[vi], chi[vi]
        av, dfv, dlv = alpha[vi], dF[vi], delta[vi]
        c = dlv ** 2 * chiv
        zbar = (self.m * self.Y3[None, None, :] * Mv[:, None, None]
                + dlv[:, None, None] * torch.sqrt(qv)[:, None, None]
                * self.v[None, :, :])            # (Bv,n,3)
        env = self._envelope_grid(zbar, c, dfv)
        Bv = vi.numel()
        status = env["status"].reshape(Bv, self.n_nodes)
        n_fail_nodes = status.to(torch.long).sum(dim=1)
        fail_mass = (self.w[None, :] * (status != 0).to(DT)).sum(dim=1)
        diag["n_fail"][vi] = n_fail_nodes
        diag["fail_mass"][vi] = fail_mass
        diag["n_fallback"] += int(env["n_fallback"])
        okp = n_fail_nodes == 0
        for j in torch.nonzero(~okp, as_tuple=True)[0].tolist():
            diag["status"][int(vi[j])] = "integration_failed"
        if not bool(okp.any()):
            return F, diag
        oi = torch.nonzero(okp, as_tuple=True)[0]
        ghat = env["ghat"].reshape(Bv, self.n_nodes, 3)[oi]
        uu = env["u"].reshape(Bv, self.n_nodes, 3)[oi]
        vv = self.v[None, :, :]
        termM = (self.w[None, :] * (ghat[..., 0] + ghat[..., 2] - ghat[..., 1])
                 ).sum(dim=1)
        termQ = (self.w[None, :] * (vv * ghat).sum(dim=-1)).sum(dim=1)
        termChi = (self.w[None, :] * (uu * uu).sum(dim=-1)).sum(dim=1)
        q_o = qv[oi]
        M_new = -av[oi] * self.m * chiv[oi] * termM
        denom = (float(self.lam) + av[oi] * dlv[oi]
                 / torch.sqrt(q_o) * termQ)
        bad_den = ~(denom > 0.0)
        chi_new = 1.0 / denom
        q_new = M_new ** 2 + av[oi] / dlv[oi] ** 2 * termChi
        Foi = torch.stack([M_new, q_new, chi_new], dim=-1)
        Foi = torch.where((~bad_den)[:, None], Foi,
                          torch.full_like(Foi, float("nan")))
        for j in torch.nonzero(bad_den, as_tuple=True)[0].tolist():
            diag["status"][int(vi[oi[j]])] = "chi_denominator_nonpositive"
        for j in torch.nonzero(~bad_den, as_tuple=True)[0].tolist():
            diag["status"][int(vi[oi[j]])] = "ok"
        F[vi[oi]] = Foi
        return F, diag

    def at_replicon0(self, M, q, chi, alpha, dF, delta):
        """lamAT0, KAT per point (reference: e1_zt_at.at_replicon0).

        The reference's at_replicon0 uses zbar = y*M + Delta sqrt(q) v (m=1
        folded in); this port does the same (model.m == 1.0 is checked).
        """
        B, dev = M.shape[0], self.device
        out_lam = torch.full((B,), float("nan"), dtype=DT, device=dev)
        out_kat = torch.full((B,), float("nan"), dtype=DT, device=dev)
        out_status = ["nonfinite"] * B
        valid = (torch.isfinite(M) & torch.isfinite(q) & torch.isfinite(chi)
                 & (q > 1e-14) & (chi > 1e-12))
        if not bool(valid.any()):
            return out_lam, out_kat, out_status
        vi = torch.nonzero(valid, as_tuple=True)[0]
        Mv, qv, chiv = M[vi], q[vi], chi[vi]
        av, dfv, dlv = alpha[vi], dF[vi], delta[vi]
        c = dlv ** 2 * chiv
        zbar = (self.Y3[None, None, :] * Mv[:, None, None]
                + dlv[:, None, None] * torch.sqrt(qv)[:, None, None]
                * self.v[None, :, :])
        env = self._envelope_grid(zbar, c, dfv)
        Bv = vi.numel()
        status = env["status"].reshape(Bv, self.n_nodes)
        n_fail_nodes = status.to(torch.long).sum(dim=1)
        for j in torch.nonzero(n_fail_nodes > 0, as_tuple=True)[0].tolist():
            out_status[int(vi[j])] = "integration_failed"
        okp = n_fail_nodes == 0
        if not bool(okp.any()):
            return out_lam, out_kat, out_status
        oi = torch.nonzero(okp, as_tuple=True)[0]
        z = env["zstar"].reshape(Bv, self.n_nodes, 3)[oi]
        g, gr, hg = geom_t(z)
        g = g + dfv[oi].repeat_interleave(self.n_nodes).view(oi.numel(),
                                                             self.n_nodes)
        lam = 1.0 / (1.0 + torch.exp(-g / self.tau))
        htau = (lam[..., None, None] * hg
                + ((lam * (1.0 - lam) / self.tau)[..., None, None])
                * gr[..., :, None] * gr[..., None, :])
        c_o, av_o, dl_o = c[oi], av[oi], dlv[oi]
        # G = -Htau (I + c Htau)^{-1}; G and Htau share eigenvectors with
        # eigenvalue -h/(1+c h), so tr(G^2) = sum_k (h_k/(1+c h_k))^2.
        ev = _sym3_eigs(htau)                            # (K,n,3) ascending
        gfun = ev / (1.0 + c_o[:, None, None] * ev)
        trG2 = (gfun * gfun).sum(dim=-1)                 # (K,n)
        kat_all = (self.w[None, :] * trG2).sum(dim=1)    # (K,)
        finite = torch.isfinite(trG2).all(dim=1)
        for j in torch.nonzero(~finite, as_tuple=True)[0].tolist():
            out_status[int(vi[oi[j]])] = "divergent_curvature"
        lam_all = (1.0 / chiv[oi] ** 2
                   - av_o * dl_o ** 4 * kat_all)
        for j in torch.nonzero(finite, as_tuple=True)[0].tolist():
            gi = int(vi[oi[j]])
            out_lam[gi] = lam_all[j]
            out_kat[gi] = kat_all[j]
            out_status[gi] = "ok"
        return out_lam, out_kat, out_status

    def solve_many(self, x0, alpha, dF, delta, tol=None, max_iter=None,
                   damping=None):
        """x0 (B,3) -> list of per-point result dicts.

        Faithful batched version of code/common/zt_core.ZeroTSolver.solve: same
        damping/Anderson schedule, same final recheck of the full map at the
        returned state.  The Anderson candidate is only formed for history
        length <= 3 (reference quirk, see module docstring).
        """
        dev = self.device
        x = torch.as_tensor(x0, dtype=DT, device=dev)
        if x.ndim == 1:
            x = x[None, :]
        B = x.shape[0]
        alpha = torch.as_tensor(alpha, dtype=DT, device=dev).expand(B)
        dF = torch.as_tensor(dF, dtype=DT, device=dev).expand(B)
        delta = torch.as_tensor(delta, dtype=DT, device=dev).expand(B)
        tol = self.tol if tol is None else float(tol)
        max_iter = self.max_iter if max_iter is None else int(max_iter)

        eta0 = self.damping if damping is None else float(damping)
        st = [dict(xprev=None, rprev=None, resprev=float("inf"),
                   eta=eta0, DX=[], DR=[], n_iter=0, n_eval=0,
                   status="not_started", failed=False,
                   res_final=float("inf"), n_fail=0, fail_mass=0.0)
              for _ in range(B)]
        active = torch.ones(B, dtype=torch.bool, device=dev)
        for it in range(max_iter):
            idx = torch.nonzero(active, as_tuple=True)[0]
            if idx.numel() == 0:
                break
            F, diag = self.map_eval(x[idx], alpha[idx], dF[idx], delta[idx])
            for i in idx.tolist():
                st[i]["n_eval"] += 1
            finite = torch.isfinite(F).all(dim=1)
            bad_loc = torch.nonzero(~finite, as_tuple=True)[0]
            for j in bad_loc.tolist():                # map not finite -> fail
                i = int(idx[j])
                st[i].update(failed=True, status=diag["status"][j],
                             res_final=float("inf"), n_iter=it + 1,
                             n_fail=int(diag["n_fail"][j]),
                             fail_mass=float(diag["fail_mass"][j]))
                active[i] = False
            if idx.numel() == bad_loc.numel():
                continue
            good_loc = torch.nonzero(finite, as_tuple=True)[0]
            good = idx[good_loc]
            xs, Fs = x[good], F[good_loc]
            r = Fs - xs
            res = r.norm(dim=-1) / (1.0 + xs.norm(dim=-1))
            diag_nf = diag["n_fail"][good_loc]
            diag_fm = diag["fail_mass"][good_loc]
            nsub = good.numel()
            for j, i in enumerate(good.tolist()):
                st[i]["n_fail"] = int(diag_nf[j])
                st[i]["fail_mass"] = float(diag_fm[j])

            # ---- Anderson candidate (per-point histories) ----
            and_groups = {}                       # k -> local indices
            for j, i in enumerate(good.tolist()):
                s = st[i]
                if (self.anderson and bool(res[j] < self.anderson_from)
                        and s["rprev"] is not None
                        and bool(torch.isfinite(s["xprev"]).all())):
                    s["DX"].append(xs[j] - s["xprev"])
                    s["DR"].append(r[j] - s["rprev"])
                    if len(s["DX"]) > self.anderson:
                        s["DX"].pop(0)
                        s["DR"].pop(0)
                    k = len(s["DX"])
                    if k <= 3:                    # np.linalg.solve needs square R
                        and_groups.setdefault(k, []).append(j)
            x_and = [None] * nsub
            for k, locs in and_groups.items():
                lt = torch.as_tensor(locs, dtype=torch.long, device=dev)
                gd = [int(good[j]) for j in locs]
                DX = torch.stack([torch.stack([st[i]["DX"][c] for i in gd])
                                  for c in range(k)], dim=0)     # (k,K,3)
                DR = torch.stack([torch.stack([st[i]["DR"][c] for i in gd])
                                  for c in range(k)], dim=0)
                Xmat = DX.permute(1, 2, 0)        # (K,3,k)
                Rmat = DR.permute(1, 2, 0)
                try:
                    Qm, Rp = torch.linalg.qr(Rmat)     # reduced
                except Exception:
                    continue
                okR = torch.diagonal(Rp, dim1=-2, dim2=-1)[:, -1].abs() > 1e-12
                if not bool(okR.any()):
                    continue
                sel = torch.nonzero(okR, as_tuple=True)[0]
                r_sel = r[lt]
                try:
                    gam = torch.linalg.solve(
                        Rp[sel],
                        (Qm[sel].transpose(-1, -2) @ r_sel[sel].unsqueeze(-1)
                         ).squeeze(-1))
                except Exception:
                    continue
                cand = (xs[lt][sel] + r_sel[sel]
                        - ((Xmat[sel] + Rmat[sel])
                           @ gam.unsqueeze(-1)).squeeze(-1))
                goodc = (torch.isfinite(cand).all(dim=1)
                         & ((cand - xs[lt][sel]).norm(dim=1)
                            < 10.0 * (1.0 + xs[lt][sel].norm(dim=1))))
                for t, j in enumerate(lt[sel].tolist()):
                    if bool(goodc[t]):
                        x_and[j] = cand[t]

            # ---- damped update (reference: x_new = x + eta*r or Anderson) ----
            xnew = xs.clone()
            for j in range(nsub):
                i = int(good[j])
                s = st[i]
                if x_and[j] is not None:
                    xnew[j] = ((1.0 - s["eta"]) * xs[j]
                               + s["eta"] * x_and[j])
                else:
                    xnew[j] = xs[j] + s["eta"] * r[j]
            finite_new = torch.isfinite(xnew).all(dim=1)
            chi_pos = xnew[:, 2] > 0.0
            keep = finite_new & chi_pos
            # failures: non-finite step -> reference returns the OLD state;
            # a non-positive chi -> reference returns the NEW state
            for j in torch.nonzero(~finite_new, as_tuple=True)[0].tolist():
                i = int(good[j])
                st[i].update(failed=True, n_iter=it + 1, res_final=float("inf"))
                active[i] = False
            for j in torch.nonzero(finite_new & ~chi_pos,
                                   as_tuple=True)[0].tolist():
                i = int(good[j])
                x[i] = xnew[j]
                st[i].update(failed=True, n_iter=it + 1, res_final=float("inf"),
                             status="chi_nonpositive")
                active[i] = False
            wr = torch.nonzero(finite_new, as_tuple=True)[0]
            x[good[wr]] = xnew[wr]
            # ---- eta schedule + freezing (reference: after the update) ----
            for j in torch.nonzero(keep, as_tuple=True)[0].tolist():
                i = int(good[j])
                s = st[i]
                s["n_iter"] = it + 1
                rj = float(res[j])
                if rj > 2.0 * s["resprev"]:
                    s["eta"] = max(0.2, s["eta"] * 0.5)
                elif rj > 1.10 * s["resprev"]:
                    s["eta"] = max(self.eta_floor, s["eta"] * 0.8)
                else:
                    s["eta"] = min(self.damping, s["eta"] * 1.1)
                s["xprev"] = xs[j].clone()
                s["rprev"] = r[j].clone()
                s["resprev"] = rj
                if rj < tol:                # frozen at the post-update state
                    active[i] = False

        # ---- final recheck of the full map at the returned state ----
        surv = torch.nonzero(torch.tensor([not st[i]["failed"] for i in range(B)],
                                          dtype=torch.bool, device=dev),
                             as_tuple=True)[0]
        if surv.numel() > 0:
            F2, diag2 = self.map_eval(x[surv], alpha[surv], dF[surv],
                                      delta[surv])
            finite2 = torch.isfinite(F2).all(dim=1)
            res2 = torch.full((surv.numel(),), float("inf"), dtype=DT,
                              device=dev)
            if bool(finite2.any()):
                fi = torch.nonzero(finite2, as_tuple=True)[0]
                res2[fi] = ((F2[fi] - x[surv][fi]).norm(dim=1)
                            / (1.0 + x[surv][fi].norm(dim=1)))
            for j, i in enumerate(surv.tolist()):
                st[i]["res_final"] = float(res2[j])
                st[i]["status"] = diag2["status"][j]
                st[i]["recheck_nfail"] = int(diag2["n_fail"][j])
                st[i]["n_eval"] += 1

        # ---- assemble per-point records ----
        out = []
        for i in range(B):
            s = st[i]
            xi = x[i]
            M, q, chi = (float(xi[0]), float(xi[1]), float(xi[2]))
            finite = bool(torch.isfinite(xi).all())
            physical = bool(finite and chi > 0.0
                            and q >= M * M - 1e-10 and q > 0.0)
            converged = bool((not s["failed"]) and physical
                             and s["res_final"] < tol
                             and s.get("recheck_nfail", 0) == 0)
            out.append(dict(x=(M, q, chi), converged=converged,
                            status=s["status"], residual=float(s["res_final"]),
                            n_iter=int(s["n_iter"]), n_fail=int(s["n_fail"]),
                            fail_mass=float(s["fail_mass"]),
                            n_eval=int(s["n_eval"])))
        return out

    # ---- one grid point (reference: e1_zt_at.solve_point) ----
    def solve_point(self, alpha, dF, delta):
        row = dict(alpha=float(alpha), dF=float(dF), Delta=float(delta),
                   tau=self.tau, m=self.m, lam=self.lam,
                   node_kind=self.node_kind, node_n=self.node_n,
                   node_seed=self.node_seed, env_seed=self.env_seed,
                   status="not_started", M=float("nan"), q=float("nan"),
                   chi=float("nan"), lamAT0=float("nan"), KAT=float("nan"),
                   n_fail=0, fail_mass=0.0, residual=float("nan"),
                   n_iter=0, n_eval=0, wall_s=float("nan"), branch="")
        out = plan_rows(self, [dict(alpha=alpha, dF=dF, Delta=delta)], single=True)
        row.update(out[0])
        return row


def plan_rows(obj, pts):
    """Evaluate a list of points; assemble the result rows in the input order.

    Mirrors the UPDATED CPU core e1_zt_at.solve_point (2026-11-18): the zero-T
    map has several fixed points and the damped iteration can stall on the
    wrong one, so the CPU tries
        starts = [(1.5, 2.5, 1/lam), x0, (1.2, 1.6, 0.4)]
    with damping 1.0 (and 0.5 for the first start only), keeps the converged
    result with the smallest final residual, and stops as soon as a start
    converges.  This function batches the points that are still unconverged
    after each pass, which is exactly equivalent point by point.
    """
    B = len(pts)
    dev = obj.device
    alpha = torch.as_tensor([float(p["alpha"]) for p in pts], dtype=DT,
                            device=dev)
    dF = torch.as_tensor([float(p["dF"]) for p in pts], dtype=DT, device=dev)
    delta = torch.as_tensor([float(p["Delta"]) for p in pts], dtype=DT,
                            device=dev)
    starts = [tuple(1.5 if i == 0 else (2.5 if i == 1 else 1.0 / obj.lam)
                    for i in range(3)),
              tuple(obj.x0),
              (1.2, 1.6, 0.4)]
    passes = []
    for k, x0k in enumerate(starts):
        for damp in ((1.0,) if k > 0 else (1.0, 0.5)):
            passes.append((tuple(float(v) for v in x0k), float(damp), k))
    best = [None] * B
    active = list(range(B))
    for x0k, damp, kstart in passes:
        if not active:
            break
        idx = torch.as_tensor(active, dtype=torch.long, device=dev)
        x0 = torch.as_tensor([list(x0k)] * len(active), dtype=DT, device=dev)
        res = obj.solve_many(x0, alpha[idx], dF[idx], delta[idx],
                             damping=damp)
        for j, i in enumerate(active):
            r = dict(res[j])
            r["_start"] = kstart
            r["_damping"] = damp
            if best[i] is None:
                best[i] = r
            else:
                bk = (best[i]["converged"], -best[i]["residual"])
                rk = (r["converged"], -r["residual"])
                if rk > bk:
                    best[i] = r
        active = [i for i in active if not best[i]["converged"]]

    rows = []
    conv_idx = []
    for i, r in enumerate(best):
        M, q, chi = r["x"]
        row = dict(alpha=float(pts[i]["alpha"]), dF=float(pts[i]["dF"]),
                   Delta=float(pts[i]["Delta"]), tau=obj.tau, m=obj.m,
                   lam=obj.lam, node_kind=obj.node_kind, node_n=obj.node_n,
                   node_seed=obj.node_seed, env_seed=obj.env_seed,
                   status=r["status"], AT_status="", M=M, q=q, chi=chi,
                   lamAT0=float("nan"), KAT=float("nan"), n_fail=0,
                   fail_mass=0.0, residual=r["residual"], n_iter=r["n_iter"],
                   n_eval=r["n_eval"], wall_s=float("nan"), branch="",
                   start_id=int(r.get("_start", -1)),
                   damping_used=float(r.get("_damping", float("nan"))))
        if math.isfinite(M) and math.isfinite(q) and math.isfinite(chi) and q > 0:
            obs = zeroT_observables(M, q, m=obj.m,
                                    delta=float(pts[i]["Delta"]))
            row.update(kappa=obs["kappa"], Acc=obs["Acc"],
                       Dm2=obs["Dm2"], Dp2=obs["Dp2"])
            row["branch"] = "nontrivial" if abs(M) > 1e-6 else "trivial"
        if r["converged"]:
            conv_idx.append(i)
        else:
            row["status"] = "saddle_not_converged"
        rows.append(row)
    if conv_idx:
        ci = torch.as_tensor(conv_idx, dtype=torch.long, device=dev)
        M = torch.as_tensor([rows[i]["M"] for i in conv_idx], dtype=DT,
                            device=dev)
        q = torch.as_tensor([rows[i]["q"] for i in conv_idx], dtype=DT,
                            device=dev)
        chi = torch.as_tensor([rows[i]["chi"] for i in conv_idx], dtype=DT,
                              device=dev)
        lam, kat, at_status = obj.at_replicon0(M, q, chi, alpha[ci], dF[ci],
                                               delta[ci])
        for t, i in enumerate(conv_idx):
            rows[i].update(lamAT0=float(lam[t]), KAT=float(kat[t]),
                           status=("ok" if at_status[t] == "ok"
                                   else at_status[t]),
                           AT_status=at_status[t])
    return rows


# ===========================================================================
# helpers / modes
# ===========================================================================
def _sha256(path):
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def _env_info(device):
    dev = torch.device(device)
    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else 0
        name = torch.cuda.get_device_name(idx)
    else:
        name = "cpu"
    return dict(host=os.uname().nodename, python=sys.version.split()[0],
                numpy=np.__version__, torch=torch.__version__,
                cuda=torch.version.cuda, device=str(dev), device_name=name,
                cuda_available=torch.cuda.is_available(),
                torch_num_threads=torch.get_num_threads())


def _num(x):
    if x is None:
        return ""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    return "" if (isinstance(f, float) and not math.isfinite(f)) else x


def _write_csv(path, rows, fields):
    with Path(path).open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: _num(r.get(k, "")) for k in fields})


def _rel(a, b):
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return float("nan")
    if not (math.isfinite(a) and math.isfinite(b)) or b == 0.0:
        return float("nan")
    return (a - b) / abs(b)


def _cpu_ref_point_worker(spec):
    """Runs in a SEPARATE PROCESS: the CPU reference for one point."""
    import time as _t
    import e1_zt_at as cpu_core
    t1 = _t.time()
    r = cpu_core.solve_point(dF=spec["dF"], delta=spec["Delta"],
                             alpha=spec["alpha"], kind="gh", n=8, env_seed=0,
                             tol=1e-8, max_iter=300, x0=(0.5, 1.2, 0.2),
                             n_random=20)
    r["wall_s"] = _t.time() - t1
    r["label"] = spec.get("label", "")
    return r


def _cpu_ref_points(refs, workers=8):
    """CPU reference points in parallel processes (one core each)."""
    nw = max(1, min(int(workers), len(refs), os.cpu_count() or 1))
    if nw == 1:
        return [_cpu_ref_point_worker(s) for s in refs]
    with ProcessPoolExecutor(max_workers=nw) as ex:
        return list(ex.map(_cpu_ref_point_worker, refs))


# ---- validate --------------------------------------------------------------
def mode_validate(cfg, device, tag, cpu_workers=8):
    if float(cfg["model"]["m"]) != 1.0:
        raise SystemExit("validation assumes m=1 (the AT replicon folds m=1 in)")
    outdir = DATA_ROOT / tag
    outdir.mkdir(parents=True, exist_ok=True)
    refs = cfg["validation"]["refs"]
    pts = [dict(alpha=r["alpha"], dF=r["dF"], Delta=r["Delta"]) for r in refs]
    # start the (expensive, one core per point) CPU reference points FIRST so
    # they run concurrently with the GPU measurements
    nw = max(1, min(int(cpu_workers), len(refs), os.cpu_count() or 1))
    t_cpu0 = time.time()
    cpu_ex = ProcessPoolExecutor(max_workers=nw)
    cpu_futs = [cpu_ex.submit(_cpu_ref_point_worker, r) for r in refs]
    obj = TorchZeroT(cfg["model"], cfg["node"], cfg["env_kw"], cfg["solver"],
                     device)
    # GPU part 1: each point on its own (batch=1), wall measured per point
    t0 = time.time()
    gpu_rows, gpu_b1_wall = [], []
    for pt in pts:
        t1 = time.time()
        gpu_rows += plan_rows(obj, [pt])
        gpu_b1_wall.append(time.time() - t1)
    gpu_b1_total = time.time() - t0
    # GPU part 2: all points in ONE batch (measures actual batched throughput)
    t0 = time.time()
    gpu_rows_batch = plan_rows(obj, pts)
    gpu_batch_wall = time.time() - t0
    gpu_wall = gpu_b1_total
    cpu_rows = [f.result() for f in cpu_futs]
    cpu_ex.shutdown()
    cpu_wall = time.time() - t_cpu0
    fields = ["label", "alpha", "dF", "Delta",
              "status_cpu", "status_gpu", "status_match",
              "M_cpu", "M_gpu", "q_cpu", "q_gpu", "chi_cpu", "chi_gpu",
              "KAT_cpu", "KAT_gpu", "lamAT0_cpu", "lamAT0_gpu",
              "rel_M", "rel_q", "rel_chi", "rel_KAT", "rel_lamAT0",
              "n_iter_cpu", "n_iter_gpu", "n_eval_cpu", "n_eval_gpu",
              "residual_cpu", "residual_gpu", "wall_cpu_s",
              "wall_gpu_b1_s", "wall_gpu_batch_share_s",
              "lamAT0_repo_ref", "rel_lamAT0_vs_repo"]
    rows = []
    for spec, c, g in zip(refs, cpu_rows, gpu_rows):
        row = dict(label=spec["label"], alpha=spec["alpha"], dF=spec["dF"],
                   Delta=spec["Delta"],
                   status_cpu=c["status"], status_gpu=g["status"],
                   status_match=bool(c["status"] == g["status"]),
                   M_cpu=c["M"], M_gpu=g["M"], q_cpu=c["q"], q_gpu=g["q"],
                   chi_cpu=c["chi"], chi_gpu=g["chi"],
                   KAT_cpu=c["KAT"], KAT_gpu=g["KAT"],
                   lamAT0_cpu=c["lamAT0"], lamAT0_gpu=g["lamAT0"],
                   rel_M=_rel(g["M"], c["M"]), rel_q=_rel(g["q"], c["q"]),
                   rel_chi=_rel(g["chi"], c["chi"]),
                   rel_KAT=_rel(g["KAT"], c["KAT"]),
                   rel_lamAT0=_rel(g["lamAT0"], c["lamAT0"]),
                   n_iter_cpu=c["n_iter"], n_iter_gpu=g["n_iter"],
                   n_eval_cpu=c["n_eval"], n_eval_gpu=g["n_eval"],
                   residual_cpu=c["residual"], residual_gpu=g["residual"],
                   wall_cpu_s=c["wall_s"],
                   wall_gpu_b1_s=gpu_b1_wall[len(rows)],
                   wall_gpu_batch_share_s=gpu_batch_wall / len(pts))
        if spec.get("lamAT0_ref") is not None:
            row["lamAT0_repo_ref"] = spec["lamAT0_ref"]
            row["rel_lamAT0_vs_repo"] = _rel(g["lamAT0"], spec["lamAT0_ref"])
        rows.append(row)
    _write_csv(outdir / "validation.csv", rows, fields)
    meta = dict(tag=tag, mode="validate",
                created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                env=_env_info(device), config=cfg.get("_config_path"),
                config_sha256=cfg.get("_config_sha256"),
                script_sha256=_sha256(_HERE),
                cpu_reference=str(_HERE.parent / "e1_zt_at.py"),
                cpu_reference_sha256=_sha256(_HERE.parent / "e1_zt_at.py"),
                node=cfg["node"], model=cfg["model"], env_kw=cfg["env_kw"],
                solver=cfg["solver"], points=refs, cpu_workers=cpu_workers,
                gpu_wall_s=round(gpu_wall, 3),
                gpu_batch_wall_s=round(gpu_batch_wall, 3),
                gpu_batch_points=len(pts),
                gpu_batch_speedup=(gpu_b1_total / gpu_batch_wall
                                   if gpu_batch_wall > 0 else None),
                cpu_wall_s=round(cpu_wall, 3),
                b1_vs_batch_max_rel=float(max(
                    [abs(float(g["lamAT0"]) - float(b["lamAT0"]))
                     / max(1e-300, abs(float(g["lamAT0"])))
                     for g, b in zip(gpu_rows, gpu_rows_batch)
                     if math.isfinite(float(g["lamAT0"]))
                     and math.isfinite(float(b["lamAT0"]))] or [0.0])),
                note=("GPU (torch float64, batched over all points) vs CPU "
                      "reference (numpy, one core per point, run in parallel "
                      "processes) on the SAME frozen node set; "
                      "rel = (gpu-cpu)/|cpu|.  status_* are the "
                      "e1_zt_at.solve_point row statuses."))
    (outdir / "run.json").write_text(json.dumps(meta, indent=1,
                                                ensure_ascii=False))
    for r in rows:
        print(f"[val] {str(r['label']):>26s} a={r['alpha']:.2f} "
              f"dF={r['dF']:.1f} D={r['Delta']:.2f} | "
              f"M {r['rel_M']:+.2e} q {r['rel_q']:+.2e} "
              f"chi {r['rel_chi']:+.2e} KAT {r['rel_KAT']:+.2e} "
              f"lamAT0 {r['rel_lamAT0']:+.2e} | "
              f"{r['status_cpu']} / {r['status_gpu']}", flush=True)
    print(f"[val] wrote {outdir / 'validation.csv'} "
          f"(gpu {gpu_wall:.1f}s, cpu {cpu_wall:.1f}s)", flush=True)
    return rows


# ---- benchmark -------------------------------------------------------------
def mode_bench(cfg, device, tag, cpu_workers=4):
    outdir = DATA_ROOT / tag
    outdir.mkdir(parents=True, exist_ok=True)
    bench = cfg["bench"]
    pts = bench["points"]
    rows = []
    cpu_batchwall = 0.0
    if pts:
        t0 = time.time()
        cpu_rows = _cpu_ref_points(pts, workers=cpu_workers)
        cpu_batchwall = time.time() - t0
        cpu_times = [r["wall_s"] for r in cpu_rows]
        for p, r in zip(pts, cpu_rows):
            rows.append(dict(mode="cpu_1core", point=json.dumps(p),
                             batch_points=1, n_points=1, wall_s=r["wall_s"],
                             points_per_s=1.0 / r["wall_s"],
                             status=r["status"], lamAT0=r["lamAT0"],
                             note="e1_zt_at.solve_point, one core"))
            print(f"[bench] CPU 1 core {p}: {r['wall_s']:.2f}s  {r['status']}",
                  flush=True)
    else:
        # reuse the per-point CPU reference timings measured by the validation
        # run (identical solver / node set; avoids re-running 10 min of numpy)
        valcsv = DATA_ROOT / cfg["validation"]["out_tag"] / "validation.csv"
        if not valcsv.exists():
            raise SystemExit(f"bench needs CPU timings: run --mode validate "
                             f"first ({valcsv} missing)")
        cpu_times = []
        with valcsv.open() as fh:
            for rec in csv.DictReader(fh):
                try:
                    cpu_times.append(float(rec["wall_cpu_s"]))
                except (KeyError, ValueError):
                    pass
        for w in cpu_times:
            rows.append(dict(mode="cpu_1core", point="validation_point",
                             batch_points=1, n_points=1, wall_s=w,
                             points_per_s=1.0 / w,
                             status="from_validation",
                             note="e1_zt_at.solve_point, one core (validation)"))
        print(f"[bench] reusing {len(cpu_times)} CPU per-point timings from "
              f"{valcsv}", flush=True)
    cpu_mean = float(np.mean(cpu_times))
    bs = bench["grid"]
    grid_pts = [dict(alpha=float(a), dF=float(f), Delta=float(d))
                for a in bs["alpha"] for f in bs["dF"] for d in bs["Delta"]]
    n_grid = len(grid_pts)
    gpu_runs = []
    for bp in bench["batch_points"]:
        obj = TorchZeroT(cfg["model"], cfg["node"], cfg["env_kw"],
                         cfg["solver"], device)
        t1 = time.time()
        all_rows = []
        for i in range(0, n_grid, bp):
            all_rows += plan_rows(obj, grid_pts[i:i + bp])
        dt = time.time() - t1
        ok = sum(1 for r in all_rows if r.get("AT_status") == "ok")
        gpu_runs.append(dict(batch_points=bp, n_points=n_grid, wall_s=dt,
                             points_per_s=n_grid / dt, n_ok=ok))
        rows.append(dict(mode="gpu_batched", point="mini_grid", batch_points=bp,
                         n_points=n_grid, wall_s=dt,
                         points_per_s=n_grid / dt,
                         status=f"AT_ok={ok}/{n_grid}",
                         note="measured wall for %d grid points" % n_grid))
        print(f"[bench] GPU batch={bp}: {n_grid} points in {dt:.2f}s "
              f"({n_grid / dt:.2f} points/s, AT ok {ok}/{n_grid})", flush=True)
    n_std, n_dense = 6 * 10 * 6, 6 * 46 * 29
    proj = dict(cpu_1core_s_per_point=cpu_mean,
                cpu_1core_std_grid_min=cpu_mean * n_std / 60.0,
                cpu_64core_std_grid_min=cpu_mean * n_std / 64.0 / 60.0,
                cpu_1core_dense_grid_h=cpu_mean * n_dense / 3600.0,
                cpu_64core_dense_grid_min=cpu_mean * n_dense / 64.0 / 60.0)
    for run in gpu_runs:
        b = run["batch_points"]
        proj[f"gpu_batch{b}_s_per_point"] = 1.0 / run["points_per_s"]
        proj[f"gpu_batch{b}_std_grid_s"] = n_std / run["points_per_s"]
        proj[f"gpu_batch{b}_dense_grid_s"] = n_dense / run["points_per_s"]
    fields = ["mode", "point", "batch_points", "n_points", "wall_s",
              "points_per_s", "status", "lamAT0", "note"]
    _write_csv(outdir / "benchmark.csv", rows, fields)
    meta = dict(tag=tag, mode="bench",
                created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                env=_env_info(device), script_sha256=_sha256(_HERE),
                n_cpu_points=len(cpu_times), cpu_points=pts,
                cpu_points_source=("bench.points" if pts else
                                   "validation.csv/wall_cpu_s"),
                cpu_1core_s_per_point=cpu_times,
                cpu_parallel_batch_wall_s=round(cpu_batchwall, 3),
                cpu_workers=cpu_workers,
                bench_grid=bs, batch_points=bench["batch_points"],
                gpu_runs=gpu_runs, projections=proj,
                note=("cpu_* is e1_zt_at.solve_point on ONE core (points run "
                      "in parallel processes, one core each); cpu_64core_* is "
                      "a PROJECTION assuming perfect scaling across 64 cores "
                      "(not measured); gpu_* are measured on the A10.  grid "
                      "sizes: standard=%d, dense=%d points."
                      % (n_std, n_dense)))
    (outdir / "run.json").write_text(json.dumps(meta, indent=1,
                                                ensure_ascii=False))
    print(f"[bench] projections: {json.dumps(proj, indent=1)}", flush=True)
    print(f"[bench] wrote {outdir / 'benchmark.csv'}", flush=True)
    return rows


# ---- grid ------------------------------------------------------------------
def build_grid(cfg, which):
    g = cfg["grids"][which]

    def axis(spec):
        if isinstance(spec, dict):
            start, stop, step = (float(spec["start"]), float(spec["stop"]),
                                 float(spec["step"]))
            n = int(round((stop - start) / step)) + 1
            return [round(start + i * step, 10) for i in range(n)]
        return [float(v) for v in spec]

    return axis(g["alpha"]), axis(g["dF"]), axis(g["Delta"])


def mode_grid(cfg, device, tag, which, batch_points, limit=0):
    alpha_ax, dF_ax, Delta_ax = build_grid(cfg, which)
    points = [dict(alpha=a, dF=f, Delta=d)
              for a in alpha_ax for f in dF_ax for d in Delta_ax]
    if limit:
        points = points[:limit]
    outdir = DATA_ROOT / tag
    if outdir.exists() and (outdir / "zerot_at_grid.csv").exists():
        raise SystemExit(f"refusing to overwrite existing results in {outdir}")
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"[grid] {which}: {len(points)} points, batch={batch_points}, "
          f"device={device}, tag={tag}", flush=True)
    obj = TorchZeroT(cfg["model"], cfg["node"], cfg["env_kw"], cfg["solver"],
                     device)
    t0 = time.time()
    rows, done = [], 0
    for i in range(0, len(points), batch_points):
        chunk = points[i:i + batch_points]
        rows += plan_rows(obj, chunk)
        done += len(chunk)
        if done % max(1, len(points) // 20) < batch_points \
                or done == len(points):
            ok = sum(1 for r in rows if r.get("AT_status") == "ok")
            print(f"[grid] {done}/{len(points)} done, AT ok {ok}, "
                  f"{time.time() - t0:.0f}s", flush=True)
    wall = time.time() - t0
    rows.sort(key=lambda r: (r["alpha"], r["dF"], r["Delta"]))
    for r in rows:
        r["device"] = str(device)
        r["batch_points"] = batch_points
        r["wall_share_s"] = wall / max(1, len(rows))
        r["implement"] = "torch-float64"
        r["gpu_timing_source"] = "amortised: total grid wall / n_points"
    fields = BASE_FIELDS + GPU_FIELDS
    csv_path = outdir / "zerot_at_grid.csv"
    _write_csv(csv_path, rows, fields)
    ok = sum(1 for r in rows if r.get("AT_status") == "ok")
    neg = sum(1 for r in rows if r.get("AT_status") == "ok"
              and isinstance(r.get("lamAT0"), float)
              and math.isfinite(r["lamAT0"]) and r["lamAT0"] < 0)
    meta = dict(
        package="E1_quadrature_convergence", check_id="R1-M5(d)",
        tag=tag, mode="grid", grid=which, config=cfg.get("_config_path"),
        config_sha256=cfg.get("_config_sha256"), script_sha256=_sha256(_HERE),
        env=_env_info(device), host=os.uname().nodename,
        n_points=len(points), n_AT_ok=ok, n_negative=neg,
        wall_s=round(wall, 2),
        wall_per_point_s=round(wall / max(1, len(rows)), 4),
        started=time.strftime("%Y-%m-%dT%H:%M:%S"),
        batch_points=batch_points,
        axes=dict(alpha=alpha_ax, dF=dF_ax, Delta=Delta_ax),
        node=cfg["node"], model=cfg["model"], env_kw=cfg["env_kw"],
        solver=cfg["solver"],
        note=("torch/CUDA batched port of e1_zt_at.solve_point; same frozen GH "
              "node set, same multi-start Newton envelope, same damped/Anderson "
              "fixed point; lambda_AT0 = 1/chi^2 - alpha*Delta^4*KAT.  wall_s "
              "is the total GPU grid wall; per-row wall_share_s is amortised "
              "(no per-point GPU timing).  Failed points are kept as rows."),
    )
    (outdir / "run.json").write_text(json.dumps(meta, indent=1,
                                                ensure_ascii=False))
    with (outdir / "points.jsonl").open("w") as fh:
        for p in points:
            fh.write(json.dumps(p) + "\n")
    print(f"[grid] wrote {csv_path} ({ok}/{len(rows)} AT ok, {neg} negative, "
          f"{wall:.1f}s)", flush=True)
    return rows


# ===========================================================================
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["validate", "bench", "grid"], required=True)
    ap.add_argument("--config", default=str(_HERE.parents[1] / "config"
                                           / "zerot_at_gpu.json"))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--grid", default="standard",
                    help="config grids key: standard|dense")
    ap.add_argument("--batch-points", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu-workers", type=int, default=8)
    args = ap.parse_args(argv)

    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text())
    cfg["_config_path"] = (str(cfg_path.relative_to(_ROOT))
                           if str(cfg_path).startswith(str(_ROOT))
                           else str(cfg_path))
    cfg["_config_sha256"] = _sha256(cfg_path)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    torch.set_grad_enabled(False)
    if device.type == "cpu":
        torch.set_num_threads(1)       # fair single-core CPU timing

    if args.mode == "validate":
        mode_validate(cfg, device, args.tag or cfg["validation"]["out_tag"],
                      cpu_workers=args.cpu_workers)
    elif args.mode == "bench":
        mode_bench(cfg, device, args.tag or cfg["bench"]["out_tag"],
                   cpu_workers=min(4, args.cpu_workers))
    else:
        gconf = cfg["grids"][args.grid]
        bp = args.batch_points or int(gconf.get("batch_points", 32))
        mode_grid(cfg, device, args.tag or gconf["out_tag"], args.grid, bp,
                  args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
