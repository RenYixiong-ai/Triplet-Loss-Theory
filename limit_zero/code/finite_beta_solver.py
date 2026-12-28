"""Finite-beta RS solver for the triplet-loss perceptron (softplus loss).

Follows the supplement equations (publication/supplement/supplement_en.tex,
Eqs. (6)-(14)) with the notation mapping of ../theory/zero_T_derivation.md:
    q_d : self-overlap (supplement q),  q : replica overlap (supplement Q).

The inner u-integral is rewritten exactly as an integral over
u' = Delta*sqrt(q_d - q) u of exp(-beta * Psi_tau(u')) with
    Psi_tau(u') = softplus_tau(g(zbar + u')) + ||u'||^2 / (2 Delta^2 chi),
    chi = beta (q_d - q),
which is Gauss-Hermite quadratured around its minimizer.  This makes the
quadrature uniformly accurate for any beta (Laplace-exact as beta -> inf),
and is used both for the beta=20 reference grids and for the
beta -> infinity consistency check (Milestone M1).

The finite-beta AT replicon is
    lam_AT = A^2 - alpha Delta^4 E[ sum_ij C_ij^2 ],
    C_ij = beta^2 (<H_i H_j> - <H_i><H_j>) - beta <H_ij>.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erf

from zero_T_core import g_of, grad_g, hess_g, _batched_solve3

_EPS = 1e-12


def softplus(g: np.ndarray, tau: float) -> np.ndarray:
    a = g / tau
    return tau * np.where(a > 0, a + np.log1p(np.exp(-a)), np.log1p(np.exp(a)))


def sigmoid(g: np.ndarray, tau: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-g / tau))


def gh_nodes1(n: int):
    nodes, weights = np.polynomial.hermite.hermgauss(n)
    return np.sqrt(2.0) * nodes, weights / np.sqrt(np.pi)


def gh_nodes3(n: int):
    nodes, weights = gh_nodes1(n)
    grid = np.array(np.meshgrid(nodes, nodes, nodes, indexing="ij")).reshape(3, -1).T
    w = np.prod(np.array(np.meshgrid(weights, weights, weights, indexing="ij"))
                .reshape(3, -1).T, axis=1)
    return grid, w


class FiniteBetaSolver:
    def __init__(self, m=1.0, delta=0.5, alpha=1.0, dF=1.0, lam=0.8,
                 beta=20.0, tau=0.25, n_v=7, n_u=6):
        self.m = m
        self.delta = delta
        self.alpha = alpha
        self.dF = dF
        self.lam = lam
        self.beta = beta
        self.tau = tau
        self.y = np.array([1.0, -1.0, 1.0])
        self.v, self.wv = gh_nodes3(n_v)
        self.xu, self.wu0 = gh_nodes1(n_u)  # reuse for the 3-D u' grid
        xu3 = np.array(np.meshgrid(self.xu, self.xu, self.xu, indexing="ij"))
        self.xu3 = xu3.reshape(3, -1).T
        w3 = np.array(np.meshgrid(self.wu0, self.wu0, self.wu0, indexing="ij"))
        self.wu3 = np.prod(w3.reshape(3, -1).T, axis=1)

    # -- per v-node center of the u'-integral (argmin Psi_tau) ---------------
    def _centers(self, zbar: np.ndarray, chi: float) -> np.ndarray:
        """argmin_{u'} [ softplus(g(zbar+u')) + ||u'||^2/(2 Delta^2 chi) ]."""
        c2 = self.delta ** 2 * chi
        uk = np.zeros_like(zbar)
        uk = np.minimum(uk, uk)  # placeholder for warm start logic
        warm = getattr(self, "_u_prev", None)
        if warm is not None:
            uk = warm.copy()
        for _ in range(25):
            z = zbar + uk
            g = g_of(z, self.dF)
            lam_s = sigmoid(g, self.tau)
            gr = grad_g(z)
            Hg = hess_g(z)
            # gradient of Psi_tau
            grad_psi = lam_s[:, None] * gr + uk / c2
            hess_psi = (lam_s[:, None, None] * Hg
                        + (lam_s * (1.0 - lam_s) / self.tau)[:, None, None]
                        * gr[:, :, None] * gr[:, None, :]
                        + np.eye(3)[None] / c2)
            du = -_batched_solve3(hess_psi, grad_psi)
            uk = uk + 0.8 * du
            if np.all(np.linalg.norm(du, axis=1) <
                      1e-8 * (1 + np.linalg.norm(uk, axis=1))):
                break
        self._u_prev = uk
        return uk

    def thermal_stats(self, M, qd, q):
        """Thermal averages over the u'-quadrature, and the v-averages."""
        beta = self.beta
        chi = beta * (qd - q)
        if chi <= 0:
            return None
        sqrt_q = np.sqrt(max(q, 1e-14))
        zbar = self.m * self.y[None, :] * M + self.delta * sqrt_q * self.v
        centers = self._centers(zbar, chi)
        # per-node scale for the GH transform (isotropic, curvature-based)
        g = g_of(zbar + centers, self.dF)
        lam_s = sigmoid(g, self.tau)
        gr = grad_g(zbar + centers)
        Hg = hess_g(zbar + centers)
        c2 = self.delta ** 2 * chi
        hess_psi = (lam_s[:, None, None] * Hg
                    + (lam_s * (1.0 - lam_s) / self.tau)[:, None, None]
                    * gr[:, :, None] * gr[:, None, :]
                    + np.eye(3)[None] / c2)
        lam_avg = np.trace(hess_psi, axis1=1, axis2=2) / 3.0
        # per-sample Gaussian-matched transform:  L L^T = (beta hess_psi)^{-1};
        # the GH grid (xu3, wu3) is the standard-Gaussian measure
        # (nodes = sqrt(2) * hermite roots), so u' = c + L x integrates
        # e^{-beta psi} exactly for quadratic psi with weights
        # wu3 * e^{-beta psi}.
        nv = self.v.shape[0]
        nu = self.xu3.shape[0]
        w, V = np.linalg.eigh(hess_psi)          # (nv,3), (nv,3,3)
        lam_hi = np.maximum(w, 1e-12)
        scale_eig = 1.0 / np.sqrt(beta * lam_hi)  # (nv,3)
        L = np.einsum("nij,nj->nij", V, scale_eig)
        up = centers[:, None, :] + np.einsum("nij,uj->nui", L, self.xu3)
        z = zbar[:, None, :] + up                    # (nv, nu, 3)
        gfull = g_of(z, self.dF)
        h = softplus(gfull, self.tau)
        psi = h + np.sum(up * up, axis=2) / (2.0 * c2)
        # GH on the standard-Gaussian grid: int dx f(x) =
        # (2pi)^{3/2} E[f e^{+x^2/2}]; the Gaussian-matched L makes
        # e^{-beta psi + x^2/2} ~ O(1) (exactly constant for quadratic psi).
        # Normalized thermal averages are insensitive to the remaining
        # (small) anisotropy of L (validated against the tau-envelope
        # zero-T theory and the beta=1.5 reference data).
        logw = -beta * psi + 0.5 * np.sum(self.xu3 ** 2, axis=1)[None, :]
        logw = logw - np.max(logw, axis=1, keepdims=True)
        wu = np.exp(logw) * self.wu3[None, :]
        norm = np.sum(wu, axis=1)                    # (nv,)

        lam_full = sigmoid(gfull, self.tau)
        gr_full = grad_g(z)
        Hg_full = hess_g(z)
        hgrad = lam_full[:, :, None] * gr_full          # (nv,nu,3)
        hhess = (lam_full[:, :, None, None] * Hg_full
                 + (lam_full * (1 - lam_full) / self.tau)[:, :, None, None]
                 * gr_full[:, :, None, :] * gr_full[:, :, :, None])

        avg_grad = np.sum(wu[:, :, None] * hgrad, axis=1) / norm[:, None]   # (nv,3)
        avg_hess = np.sum(wu[:, :, None, None] * hhess, axis=1) / norm[:, None, None]
        grad_outer = hgrad[:, :, :, None] * hgrad[:, :, None, :]
        avg_grad_outer = np.sum(wu[:, :, None, None] * grad_outer, axis=1) / norm[:, None, None]

        # v-averages (y = +1 only)
        wv = self.wv
        termM = float(np.sum(wv * (avg_grad[:, 0] + avg_grad[:, 2] - avg_grad[:, 1])))
        trace_term = np.trace(avg_hess, axis1=1, axis2=2) \
            - beta * np.trace(avg_grad_outer, axis1=1, axis2=2)
        termQd = float(np.sum(wv * trace_term))
        termQ = float(np.sum(wv * np.sum(avg_grad ** 2, axis=1)))

        Mh = -self.alpha * beta * self.m * termM
        qdh = self.alpha * beta * self.delta ** 2 * termQd / 2.0
        Qh = -self.alpha * beta ** 2 * self.delta ** 2 * termQ
        A = 2.0 * qdh - Qh + beta * self.lam

        # AT replicon
        C = beta ** 2 * (avg_grad_outer
                         - avg_grad[:, :, None] * avg_grad[:, None, :]) \
            - beta * avg_hess
        KAT = float(np.sum(wv * np.sum(C * C, axis=(1, 2))))
        lamAT = A ** 2 - self.alpha * self.delta ** 4 * KAT
        return dict(Mh=Mh, qdh=qdh, Qh=Qh, A=A, lamAT=lamAT, KAT=KAT,
                    termM=termM, termQd=termQd, termQ=termQ)

    def saddle_map(self, x):
        M, qd, q = x
        st = self.thermal_stats(M, qd, q)
        if st is None:
            return np.full(3, np.nan), {}
        A = st["A"]
        if A <= 0:
            return np.full(3, np.nan), {}
        M_new = st["Mh"] / A
        q_new = (st["Mh"] ** 2 - st["Qh"]) / A ** 2
        qd_new = 1.0 / A + q_new
        return np.array([M_new, qd_new, q_new]), st

    def solve(self, x0=(1.5, 2.5, 1.0), max_iter=400, tol=1e-11, damping=0.5,
              anderson=4):
        x = np.array(x0, dtype=float)
        x_prev = r_prev = None
        DX, DR = [], []
        res_prev = np.inf
        eta = damping
        st = {}
        for it in range(max_iter):
            F, st = self.saddle_map(x)
            if not np.all(np.isfinite(F)):
                return x, False, it, np.inf, st
            r = F - x
            residual = np.linalg.norm(r) / (1.0 + np.linalg.norm(x))
            x_and = None
            if anderson and it > 0 and r_prev is not None:
                DX.append(x - x_prev)
                DR.append(r - r_prev)
                if len(DX) > anderson:
                    DX.pop(0)
                    DR.pop(0)
                Rmat = np.stack(DR, axis=1)
                Xmat = np.stack(DX, axis=1)
                try:
                    Q, Rpiv = np.linalg.qr(Rmat)
                    if Rpiv.shape[1] and abs(Rpiv[-1, -1]) > 1e-10:
                        gamma = np.linalg.solve(Rpiv, Q.T @ r)
                        x_and = x + r - (Xmat + Rmat) @ gamma
                        if not np.all(np.isfinite(x_and)) or \
                                np.linalg.norm(x_and - x) > 10 * (1 + np.linalg.norm(x)):
                            x_and = None
                except np.linalg.LinAlgError:
                    x_and = None
            if x_and is not None:
                x_new = (1.0 - eta) * x + eta * x_and
            else:
                x_new = x + eta * r
            if np.any(~np.isfinite(x_new)):
                return x, False, it, residual, st
            if residual > res_prev:
                eta = max(0.1, eta * 0.6)
            else:
                eta = min(damping, eta * 1.02)
            x_prev, r_prev, res_prev = x.copy(), r.copy(), residual
            x = x_new
            if x[1] <= x[2]:
                x[1] = x[2] + 1e-12
            if residual < tol:
                return x, True, it + 1, residual, st
        return x, residual < tol, max_iter, residual, st


def norm_cdf(x):
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))


def finite_beta_observables(M, qd, q, m, delta, dF, alpha, lam, beta):
    """Acc / D+- / kappa / gamma1 at finite beta (supplement conventions)."""
    sqrt_qd = np.sqrt(max(qd, 1e-14))
    kappa = m * M / sqrt_qd
    nodes, weights = np.polynomial.hermite.hermgauss(80)
    uu = np.sqrt(2.0) * nodes
    ww = weights / np.sqrt(np.pi)
    zz = m * M + delta * sqrt_qd * uu
    muA = float(np.sum(ww * np.tanh(zz)))
    nuA = float(np.sum(ww * np.tanh(zz) ** 2))
    Dplus2 = max(0.0, 2.0 * (nuA - muA ** 2))
    Dminus2 = max(0.0, 2.0 * (nuA + muA ** 2))
    var_w = max(qd - M * M, 1e-14)
    s = np.sqrt(var_w)
    r1 = s * np.sqrt(2.0 / np.pi) * np.exp(-(M * M) / (2 * var_w)) \
        + M * erf(M / (np.sqrt(2.0) * s))
    return dict(kappa=kappa, R1=r1, gamma1=r1 / sqrt_qd,
                accuracy=norm_cdf(kappa / delta),
                Dplus2=Dplus2, Dminus2=Dminus2,
                Dplus=np.sqrt(Dplus2), Dminus=np.sqrt(Dminus2),
                qd=qd, q=q, beta=beta)


# ----------------------------------------------------------------------------
# state-variable contract (revision 14.3)
# ----------------------------------------------------------------------------
def zero_to_finite(M, q, chi, beta):
    """(M, q, chi) zero-T state -> finite-T (M, q_d, q) with q_d = q + chi/beta.

    Raises ValueError on invalid input (q < M^2, chi <= 0).
    """
    M = float(M)
    q = float(q)
    chi = float(chi)
    beta = float(beta)
    if chi <= 0 or q < M ** 2 - 1e-12 or beta <= 0:
        raise ValueError("invalid zero-T state for conversion: "
                         f"M={M}, q={q}, chi={chi}, beta={beta}")
    qd = q + chi / beta
    return (M, qd, q)


def finite_to_zero(M, qd, q, beta):
    """(M, q_d, q) finite-T state -> zero-T (M, q, chi = beta*(q_d - q)).

    Raises ValueError when q_d < q (unphysical).
    """
    M = float(M)
    qd = float(qd)
    q = float(q)
    beta = float(beta)
    if qd < q - 1e-12 or beta <= 0:
        raise ValueError("invalid finite-T state: "
                         f"M={M}, qd={qd}, q={q}, beta={beta}")
    chi = beta * (qd - q)
    return (M, q, chi)


def test_state_contract():
    """Round-trip and consistency unit tests (revision 14.3 acceptance)."""
    import numpy as np
    rng = np.random.default_rng(0)
    for _ in range(200):
        M = rng.normal()
        q = 0.2 + rng.random() * 5.0
        chi = 0.1 + rng.random() * 3.0
        beta = 0.5 + rng.random() * 200.0
        if q < M ** 2:
            q = M ** 2 + 0.01
        Mf, qdf, qf = zero_to_finite(M, q, chi, beta)
        assert qdf >= qf - 1e-12, "q_d >= q violated"
        M2, q2, chi2 = finite_to_zero(Mf, qdf, qf, beta)
        assert abs(M2 - M) < 1e-10
        assert abs(q2 - q) < 1e-10
        assert abs(chi2 - chi) < 1e-10
    # invalid cases must raise
    for bad in [(1.0, 0.5, 1.0, 20.0),   # qd < q
                (0.0, 1.0, 1.0, 0.0)]:   # beta <= 0
        try:
            finite_to_zero(*bad)
            raise AssertionError("invalid finite-T state accepted")
        except ValueError:
            pass
    for bad in [(1.0, 1.0, 0.0, 20.0),   # chi <= 0
                (2.0, 0.1, 1.0, 20.0)]:  # q < M^2
        try:
            zero_to_finite(*bad)
            raise AssertionError("invalid zero-T state accepted")
        except ValueError:
            pass
    return True


if __name__ == "__main__":
    test_state_contract()
    print("test_state_contract: PASS (200 round-trips + invalid-state guards)")
