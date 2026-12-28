"""Finite-temperature replica-symmetric (RS) saddle-point solver for triplet loss.

Implements the RS equations of Sec. 3.1 of
../../publication/physica_a_submission/main.tex (the authoritative source).

Notation (current manuscript):
  M  : magnetization
  Q  : self-overlap (diagonal, Q >= q)
  q  : inter-replica overlap
  M^, Q^, q^ : conjugate fields
  z_i = m y_i M + Delta sqrt(q) v_i + Delta sqrt(Q-q) u_i,  i = 1,2,3
        (i = anchor, negative, positive; y1 = y3 = -y2 = y)
  H_tau(z) = phi_tau(g(z)),  phi_tau(s) = tau ln(1 + e^{s/tau})
  g(z) = (t1 - t3)^2 - (t1 - t2)^2 + d_F,  t_i = tanh(z_i)

The Gaussian averages over the common variables v (3d) and the private
variables u (3d) are evaluated with deterministic Gauss-Hermite quadrature,
so the fixed-point map is deterministic and the normalized fixed-point
residual can be driven to 1e-10.  Integral precision is checked separately
(see run_scan.py / verify_integrals.py).
"""

import numpy as np
from numpy.polynomial.hermite import hermgauss


# --------------------------------------------------------------------------
# Gauss-Hermite quadrature (standard-normal measure)
# --------------------------------------------------------------------------

def _gh_1d(n):
    """Return (nodes, weights) for int f(x) N(0,1) dx."""
    x, w = hermgauss(n)          # int f(x) e^{-x^2} dx
    nodes = np.sqrt(2.0) * x
    weights = w / np.sqrt(np.pi)
    return nodes, weights


def gh_grid_3d(n):
    """Tensor-product 3D standard-normal quadrature.

    Returns nodes of shape (n**3, 3) and weights of shape (n**3,) with
    sum(weights) == 1.
    """
    x, w = _gh_1d(n)
    X1, X2, X3 = np.meshgrid(x, x, x, indexing="ij")
    W1, W2, W3 = np.meshgrid(w, w, w, indexing="ij")
    nodes = np.stack([X1.ravel(), X2.ravel(), X3.ravel()], axis=1)
    weights = (W1 * W2 * W3).ravel()
    weights = weights / weights.sum()
    return nodes, weights


# --------------------------------------------------------------------------
# Smooth hinge phi_tau and its derivatives
# --------------------------------------------------------------------------

def phi_tau(g, tau):
    s = g / tau
    return tau * np.logaddexp(0.0, s)


def dphi_tau(g, tau):
    s = g / tau
    sig = 1.0 / (1.0 + np.exp(-s))          # sigmoid(g/tau)
    return sig


def ddphi_tau(g, tau):
    s = g / tau
    sig = 1.0 / (1.0 + np.exp(-s))
    return sig * (1.0 - sig) / tau


# --------------------------------------------------------------------------
# Local Hamiltonian and derivatives
# --------------------------------------------------------------------------

def local_fields_and_derivs(m, Delta, M, Q, q, v, u, dF, tau):
    """Compute H_tau, H_i, H_ii for the y=+1 branch.

    v : (Nv, 3) common Gaussian nodes
    u : (Nu, 3) private Gaussian nodes
    Returns dict of arrays with shape (Nv, Nu).
    """
    sq = Delta * np.sqrt(np.maximum(q, 0.0))
    sp = Delta * np.sqrt(np.maximum(Q - q, 0.0))

    # field means for y = +1 (anchor/positive +1, negative -1)
    mean = np.array([m * M, -m * M, m * M])

    z = {}
    t = {}
    d = {}
    dd = {}
    for i in range(3):
        # z_i = mean_i + sq * v_i + sp * u_i
        zi = mean[i] + sq * v[:, i][:, None] + sp * u[:, i][None, :]
        z[i] = zi
        t[i] = np.tanh(zi)
        d[i] = 1.0 - t[i] ** 2
        dd[i] = -2.0 * t[i] * d[i]

    t1, t2, t3 = t[0], t[1], t[2]
    d1, d2, d3 = d[0], d[1], d[2]
    dd1, dd2, dd3 = dd[0], dd[1], dd[2]

    g = (t1 - t3) ** 2 - (t1 - t2) ** 2 + dF

    g1 = 2.0 * d1 * (t2 - t3)
    g2 = 2.0 * d2 * (t1 - t2)
    g3 = -2.0 * d3 * (t1 - t3)

    g11 = 2.0 * dd1 * (t2 - t3)
    g22 = -2.0 * d2 ** 2 + 2.0 * dd2 * (t1 - t2)
    g33 = 2.0 * d3 ** 2 - 2.0 * dd3 * (t1 - t3)
    # off-diagonal second derivatives (only H11,H22,H33 needed, but keep g's)
    # (g12 = 2 d1 d2, g13 = -2 d1 d3, g23 = 0 are not needed for diagonal Hii)

    H = phi_tau(g, tau)
    dp = dphi_tau(g, tau)
    ddp = ddphi_tau(g, tau)

    H1 = dp * g1
    H2 = dp * g2
    H3 = dp * g3

    H11 = ddp * g1 ** 2 + dp * g11
    H22 = ddp * g2 ** 2 + dp * g22
    H33 = ddp * g3 ** 2 + dp * g33

    return {
        "H": H, "H1": H1, "H2": H2, "H3": H3,
        "H11": H11, "H22": H22, "H33": H33,
    }


# --------------------------------------------------------------------------
# One application of the fixed-point map F: (M, Q, q) -> (M', Q', q')
# --------------------------------------------------------------------------

def rs_map(m, Delta, alpha, beta, lam, tau, dF, M, Q, q,
           v_nodes, v_weights, u_nodes, u_weights):
    """Compute the fixed-point map and the conjugate fields.

    Returns dict with M', Q', q', Mhat, Qhat, qhat, A, residual components.
    """
    d = local_fields_and_derivs(m, Delta, M, Q, q, v_nodes, u_nodes, dF, tau)

    H = d["H"]
    log_wu = np.log(u_weights)              # (Nu,)
    logits = -beta * H + log_wu[None, :]    # (Nv, Nu)
    logits -= logits.max(axis=1, keepdims=True)
    w = np.exp(logits)
    w /= w.sum(axis=1, keepdims=True)       # thermal weight over u, per v

    def thermal(B):
        # B: (Nv, Nu) -> (Nv,)
        return np.sum(B * w, axis=1)

    th_H1 = thermal(d["H1"])
    th_H2 = thermal(d["H2"])
    th_H3 = thermal(d["H3"])
    th_H11 = thermal(d["H11"])
    th_H22 = thermal(d["H22"])
    th_H33 = thermal(d["H33"])
    th_H1sq = thermal(d["H1"] ** 2)
    th_H2sq = thermal(d["H2"] ** 2)
    th_H3sq = thermal(d["H3"] ** 2)

    def v_avg(f):
        return float(np.sum(f * v_weights))

    # Mhat = -alpha beta m * E_v[ <H1 + H3> - <H2> ]   (y = +1 branch)
    Mhat = -alpha * beta * m * v_avg(th_H1 + th_H3 - th_H2)

    # Qhat = (alpha beta Delta^2 / 2) * E_v[ <H11+H22+H33> - beta(<H1^2>+<H2^2>+<H3^2>) ]
    Qhat = (alpha * beta * Delta ** 2 / 2.0) * v_avg(
        (th_H11 + th_H22 + th_H33)
        - beta * (th_H1sq + th_H2sq + th_H3sq)
    )

    # qhat = -alpha beta^2 Delta^2 * E_v[ <H1>^2 + <H2>^2 + <H3>^2 ]
    qhat = -alpha * beta ** 2 * Delta ** 2 * v_avg(
        th_H1 ** 2 + th_H2 ** 2 + th_H3 ** 2
    )

    A = 2.0 * Qhat - qhat + beta * lam

    M_new = Mhat / A
    q_new = (Mhat ** 2 - qhat) / A ** 2
    Q_new = 1.0 / A + q_new

    return {
        "M": M_new, "Q": Q_new, "q": q_new,
        "Mhat": Mhat, "Qhat": Qhat, "qhat": qhat, "A": A,
    }


# --------------------------------------------------------------------------
# Fixed-point iteration with damping and continuation
# --------------------------------------------------------------------------

def _anderson_update(S, R, beta=1.0):
    """Anderson acceleration update (type II) from histories S, R.

    S: list of s vectors, R: list of residuals r = F(s) - s.
    Returns a new s estimate.
    """
    k = len(S)
    dS = np.array([S[i] - S[i - 1] for i in range(1, k)])  # (k-1, 3)
    dR = np.array([R[i] - R[i - 1] for i in range(1, k)])  # (k-1, 3)
    r_last = R[-1]
    s_last = S[-1]
    A = dR.T  # (3, k-1)
    # least squares: min ||A gamma - r_last||
    gamma, *_ = np.linalg.lstsq(A, r_last, rcond=None)
    s_new = s_last - beta * r_last - (dS.T - beta * dR.T) @ gamma
    return s_new


def _solve_2d_trivial(m, Delta, alpha, beta, lam, tau, dF,
                          v_nodes, v_weights, u_nodes, u_weights,
                          Q0, q0, max_iter=2000, tol=1e-12, damp=0.5):
    """Solve the M=0 (paramagnetic) fixed point for (Q, q) exactly.

    M = 0 is an exact fixed point (Mhat = 0 by class symmetry), so the
    near-transition points where the damped 3D iteration decays M very slowly
    are resolved by snapping M to 0 and iterating the 2D (Q, q) map, which is
    a normal contraction.
    """
    Q, q = Q0, q0
    res = np.inf
    for it in range(max_iter):
        out = rs_map(m, Delta, alpha, beta, lam, tau, dF, 0.0, Q, q,
                     v_nodes, v_weights, u_nodes, u_weights)
        Qn, qn, A = out["Q"], out["q"], out["A"]
        # RS-invalid if the stiffness A <= 0 (Q - q = 1/A would be <= 0) or
        # if the overlaps diverge (no M = 0 saddle with Q >= q).
        if (A <= 0.0 or not np.isfinite(Qn) or not np.isfinite(qn)
                or abs(Qn) > 1e2 or abs(qn) > 1e2):
            out["M"] = 0.0
            return dict(out, residual=np.inf, n_iter=it + 1,
                        converged=False, rs_invalid=True)
        s = np.array([Q, q])
        fs = np.array([Qn, qn])
        res = np.linalg.norm(fs - s) / (1.0 + np.linalg.norm(s))
        if np.isfinite(res) and res <= tol:
            out["M"] = 0.0
            return dict(out, residual=res, n_iter=it + 1, converged=True)
        Q = (1.0 - damp) * Q + damp * Qn
        q = (1.0 - damp) * q + damp * qn
        if not (np.isfinite(Q) and np.isfinite(q)):
            break
    out["M"] = 0.0
    return dict(out, residual=res, n_iter=max_iter, converged=False,
                rs_invalid=False)


def solve_point(m, Delta, alpha, beta, lam, tau, dF,
                v_nodes, v_weights, u_nodes, u_weights,
                M0, Q0, q0,
                max_iter=2000, tol=1e-12, damp=0.5,
                method="anderson", memory=4, snap_trivial=True,
                break_on_A_leq0=False, verbose=False):
    """Iterate the RS fixed-point map to convergence.

    method = "anderson" (Anderson acceleration) or "picard" (damped
    fixed-point iteration).  When snap_trivial is True and the 3D iteration
    fails to converge with |M| < 1e-6, the M = 0 paramagnetic solution is
    found exactly via a 2D (Q, q) solve.  Returns dict with solution,
    converged flag, and normalized residual.
    """
    s = np.array([M0, Q0, q0], dtype=float)
    S_hist = []
    R_hist = []
    best = None
    best_res = np.inf

    for it in range(max_iter):
        out = rs_map(m, Delta, alpha, beta, lam, tau, dF,
                     s[0], s[1], s[2],
                     v_nodes, v_weights, u_nodes, u_weights)
        # Break only on a genuine RS-invalid divergence: the stiffness A is
        # non-positive AND the map is pushing the self-overlap into the
        # unphysical large-Q regime.  A transient A <= 0 near the initial
        # guess (Q <= 2) is allowed to relax toward the learned branch.
        if break_on_A_leq0 and (not np.isfinite(out["A"])
                                or (out["A"] <= 0.0 and out["Q"] > 2.0)):
            return dict(out, residual=np.inf, n_iter=it + 1,
                        converged=False, rs_invalid=True)
        s_new = np.array([out["M"], out["Q"], out["q"]], dtype=float)
        r = s_new - s
        res = np.linalg.norm(r) / (1.0 + np.linalg.norm(s))

        if res < best_res:
            best_res = res
            best = dict(out, residual=res, n_iter=it + 1)

        if verbose and it % 100 == 0:
            print(f"  it={it:4d} M={s[0]:.8f} Q={s[1]:.8f} q={s[2]:.8f} "
                  f"A={out['A']:.6f} res={res:.3e}")

        if np.isfinite(res) and res <= tol:
            return dict(out, residual=res, n_iter=it + 1, converged=True)

        if not (np.isfinite(s_new).all()):
            break

        # propose next iterate
        if method == "picard":
            s_next = s + damp * r
        else:
            S_hist.append(s.copy())
            R_hist.append(r.copy())
            if len(S_hist) > memory + 1:
                S_hist.pop(0)
                R_hist.pop(0)
            if len(S_hist) >= 2:
                try:
                    s_next = _anderson_update(S_hist, R_hist)
                    if not np.isfinite(s_next).all():
                        s_next = s + damp * r
                except np.linalg.LinAlgError:
                    s_next = s + damp * r
            else:
                s_next = s + damp * r

        # early snap to the trivial (M = 0) branch once M has collapsed
        if snap_trivial and abs(s_next[0]) < 1e-2:
            return _solve_2d_trivial(m, Delta, alpha, beta, lam, tau, dF,
                                     v_nodes, v_weights, u_nodes, u_weights,
                                     s_next[1], s_next[2], max_iter=max_iter,
                                     tol=tol, damp=damp)

        s = s_next

    if snap_trivial and best is not None and abs(best["M"]) < 1e-2:
        return _solve_2d_trivial(m, Delta, alpha, beta, lam, tau, dF,
                                 v_nodes, v_weights, u_nodes, u_weights,
                                 best["Q"], best["q"], max_iter=max_iter,
                                 tol=tol, damp=damp)

    best["converged"] = False
    best["residual"] = best_res
    return best


def solve_Mq0_brentq(m, Delta, alpha, beta, lam, tau, dF,
                     v_nodes, v_weights, u_nodes, u_weights, nu=None):
    """Find the M = q = 0 paramagnetic saddle by root-finding Q * A(Q) = 1.

    In the M = q = 0 symmetry-invariant subspace the common field vanishes
    (Delta sqrt(q) v_i = 0), so the fixed-point map reduces to a scalar
    self-consistency Q = 1/A(Q) that is solved by bracketing + brentq instead
    of iterating the (there non-contracting) fixed-point map.  The candidate
    with the smallest freshly re-evaluated normalized 3D residual on the full
    production grid is returned.  The brentq quadrature order nu is inferred
    from u_nodes (the production order) unless given explicitly.
    """
    from scipy.optimize import brentq

    if nu is None:
        nu = int(round(u_nodes.shape[0] ** (1.0 / 3.0)))

    v0 = np.zeros((1, 3))
    vw0 = np.ones(1)
    u0, uw0 = gh_grid_3d(nu)

    def result(Q):
        return rs_map(m, Delta, alpha, beta, lam, tau, dF, 0.0, Q, 0.0,
                      v0, vw0, u0, uw0)

    def equation(Q):
        return Q * result(Q)["A"] - 1.0

    grid = np.geomspace(0.001, 4.0, 80)
    roots = []
    fa = equation(grid[0])
    for a, b in zip(grid[:-1], grid[1:]):
        fb = equation(b)
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb < 0:
            try:
                roots.append(float(brentq(equation, a, b, xtol=1e-14)))
            except (ValueError, RuntimeError):
                pass
        fa = fb

    best = None
    for Q in roots:
        out = rs_map(m, Delta, alpha, beta, lam, tau, dF, 0.0, Q, 0.0,
                     v_nodes, v_weights, u_nodes, u_weights)
        fs = np.array([out["M"], out["Q"], out["q"]])
        s = np.array([0.0, Q, 0.0])
        res = float(np.linalg.norm(fs - s) / (1.0 + np.linalg.norm(s)))
        if best is None or res < best["residual"]:
            best = dict(M=0.0, Q=float(Q), q=0.0, A=out["A"], residual=res,
                        converged=(res <= 1e-10), n_iter=0)
    if best is None:
        return dict(M=0.0, Q=np.nan, q=0.0, A=np.nan, residual=np.inf,
                    converged=False, n_iter=0)
    return best


# --------------------------------------------------------------------------
# Observables (clean accuracy and embedding squared distances)
# --------------------------------------------------------------------------

def observables(m, Delta, M, Q):
    """Compute Acc, D_-^2, D_+^2 from the converged (M, Q).

    Acc = Phi(m M / (Delta sqrt(Q)))   (Phi = standard normal CDF)
    mu_A = E_u tanh(m M + Delta sqrt(Q) u)
    nu_A = E_u tanh^2(m M + Delta sqrt(Q) u)
    D_-^2 = 2 (nu_A + mu_A^2)
    D_+^2 = 2 (nu_A - mu_A^2)
    """
    from scipy.special import erf
    kappa = m * M / np.sqrt(max(Q, 0.0))
    Acc = 0.5 * (1.0 + erf(kappa / (Delta * np.sqrt(2.0))))

    # 1D standard-normal averages via high-order GH quadrature
    n = 64
    x, w = _gh_1d(n)
    z = m * M + Delta * np.sqrt(max(Q, 0.0)) * x
    mu_A = float(np.sum(np.tanh(z) * w))
    nu_A = float(np.sum(np.tanh(z) ** 2 * w))

    Dm2 = 2.0 * (nu_A + mu_A ** 2)
    Dp2 = 2.0 * (nu_A - mu_A ** 2)
    return {"Acc": Acc, "Dm2": Dm2, "Dp2": Dp2, "mu_A": mu_A, "nu_A": nu_A}


if __name__ == "__main__":
    # quick self-test
    n_v, n_u = 14, 12
    v_nodes, v_weights = gh_grid_3d(n_v)
    u_nodes, u_weights = gh_grid_3d(n_u)

    params = dict(m=1.0, Delta=0.5, alpha=0.3, beta=20.0, lam=0.8,
                  tau=0.25, dF=1.0)
    sol = solve_point(**params, M0=0.2, Q0=0.5, q0=0.3,
                      v_nodes=v_nodes, v_weights=v_weights,
                      u_nodes=u_nodes, u_weights=u_weights,
                      damp=0.3, verbose=True)
    print("solution:", sol)
    obs = observables(params["m"], params["Delta"], sol["M"], sol["Q"])
    print("observables:", obs)
