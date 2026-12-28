"""AMP fixed-point analysis: is the RS saddle an AMP/TAP fixed point?"""
import numpy as np
from zero_T_core import ZeroTSolver, g_of, grad_g
import amp_solver as amp


def amp_map(X, w, dF, Delta, lam, chi):
    N = X.shape[2]
    ghat, Heff = amp.envelope_eff(X, w, dF, Delta ** 2 * chi)
    tmat = np.einsum("pij,pjk->pik", Heff, X)
    r = np.einsum("pik,pik->k", tmat, X)
    grad = X.reshape(-1, N).T @ ghat.reshape(-1)
    return (-grad + r * w) / (lam + r), r


def main():
    N = 2000
    P = int(0.6 * N)
    X, y = amp.make_instance(N, P, 1.0, 0.5, 2.0, seed=0)

    # RS saddle (high accuracy)
    s = ZeroTSolver(m=1.0, delta=0.5, alpha=0.6, dF=2.0, lam=0.8, seed=0,
                    n_samples=131072)
    x, conv, it, res, obs = s.solve(x0=(1.5, 2.5, 1.25), max_iter=300, tol=2e-4)
    Mrs, qrs, chirs = x
    print(f"RS: M={Mrs:.4f} q={qrs:.4f} chi={chirs:.4f}")

    # (a) one AMP map step applied to an RS-consistent instance state
    rng = np.random.default_rng(7)
    w = Mrs * np.ones(N) + np.sqrt(max(qrs - Mrs ** 2, 0.0)) * rng.standard_normal(N)
    wmap, r = amp_map(X, w, 2.0, 0.5, 0.8, chirs)
    print("one-step: M: %.4f -> %.4f   q: %.4f -> %.4f"
          % (w.mean(), wmap.mean(), (w ** 2).mean(), (wmap ** 2).mean()))

    # (b) iterated AMP from the RS-consistent state (no damping)
    hist = []
    for t in range(80):
        wmap, r = amp_map(X, w, 2.0, 0.5, 0.8, chirs)
        w = wmap
        hist.append((w.mean(), (w ** 2).mean()))
    print("undamped iteration tail:", [(round(a, 3), round(b, 3)) for a, b in hist[-4:]])

    # (c) GD from the RS-consistent state
    w = Mrs * np.ones(N) + np.sqrt(max(qrs - Mrs ** 2, 0.0)) * rng.standard_normal(N)
    for t in range(2000):
        z = np.einsum('pik,k->pi', X, w)
        g = g_of(z, 2.0)
        act = g > 0
        gg = np.zeros_like(z)
        gg[act] = grad_g(z[act])
        grad = X.reshape(-1, N).T @ gg.reshape(-1) + 0.8 * w
        w = w - 0.3 * grad
    print("GD from RS state: M=%.4f q=%.4f" % (w.mean(), (w ** 2).mean()))

    # (d) GD from small init (baseline)
    w = 0.1 * rng.standard_normal(N)
    for t in range(2000):
        z = np.einsum('pik,k->pi', X, w)
        g = g_of(z, 2.0)
        act = g > 0
        gg = np.zeros_like(z)
        gg[act] = grad_g(z[act])
        grad = X.reshape(-1, N).T @ gg.reshape(-1) + 0.8 * w
        w = w - 0.3 * grad
    print("GD from small init: M=%.4f q=%.4f" % (w.mean(), (w ** 2).mean()))


if __name__ == "__main__":
    main()
