#!/usr/bin/env python3
"""E4 supervised-baseline core routines (R2-Q1, R1-m16).

Self-contained reimplementation of the supervised baselines for the Gaussian
mixture of the manuscript, reusing the *protocol* of the published triplet
pipeline (fig/gaussian_theory_experiment_comparison): identical data model,
seed derivation (same base string -> identical triplets / init / test sets as
the 1200 published triplet runs), same optimiser stack, same convergence and
orientation conventions.  The only differences are the training objective
(supervised logistic / smoothed hinge instead of the triplet loss) and the
dataset encoding (aggregated P points or 3P raw labelled samples).

Everything is float64, full-batch, numpy-only.  No network beyond a bias-free
N -> 1 linear map with scalar tanh.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    m: float = 1.0
    lam: float = 0.8
    tau_c: float = 0.25
    kappa: float = 1.0
    init_scale: float = 1.0
    test_per_class: int = 10000
    adam_lr: float = 1e-3
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    adam_steps: int = 20000
    lbfgs_maxiter: int = 2000
    lbfgs_ftol: float = 1e-14
    lbfgs_gtol: float = 1e-10
    grad_tol: float = 1e-6
    obj_window: int = 50
    obj_tol: float = 1e-9
    seed_base: str = "gaussian_theory_experiment_comparison_v1"


CFG = Config()


def derive_seed(kind, alpha, Delta, N, repeat, base=None):
    s = (base or CFG.seed_base) + "|" + kind + "|alpha=" + repr(alpha)
    s += "|Delta=" + repr(Delta) + "|N=" + repr(N) + "|repeat=" + repr(repeat)
    return int(hashlib.sha256(s.encode()).hexdigest()[:16], 16) % (2 ** 31)


def rng_for(kind, alpha, Delta, N, repeat):
    return np.random.default_rng(derive_seed(kind, alpha, Delta, N, repeat))


def sample_gaussian(labels, N, m, Delta, rng):
    y = labels.reshape(-1, 1).astype(np.float64)
    mean = (m * y / N) * np.ones((y.shape[0], N), dtype=np.float64)
    noise = (Delta / math.sqrt(N)) * rng.standard_normal((y.shape[0], N))
    return (mean + noise).astype(np.float64)


def make_triplets(alpha, Delta, N, repeat):
    """Same generator as the published triplet pipeline (same seed base)."""
    rng = rng_for("data", alpha, Delta, N, repeat)
    P = int(round(alpha * N))
    ya = np.where(rng.random(P) > 0.5, 1.0, -1.0).astype(np.float64)
    yp = ya.copy()
    yn = -ya
    xa = sample_gaussian(ya, N, CFG.m, Delta, rng)
    xp = sample_gaussian(yp, N, CFG.m, Delta, rng)
    xn = sample_gaussian(yn, N, CFG.m, Delta, rng)
    return xa, xp, xn, ya, P


def make_test(Delta, N, repeat, n_per_class):
    rng = rng_for("test", 0.0, Delta, N, repeat)
    y = np.concatenate([np.ones(n_per_class), -np.ones(n_per_class)]).astype(np.float64)
    x = sample_gaussian(y, N, CFG.m, Delta, rng)
    return x, y


def make_init(N, alpha, Delta, repeat):
    rng = rng_for("init", alpha, Delta, N, repeat)
    return (CFG.init_scale * rng.standard_normal(N)).astype(np.float64)


def encode_dataset(encoding, xa, xp, xn, ya):
    """encoding in {'aggregated', 'raw3p'}; returns (X, y, n_train)."""
    if encoding == "aggregated":
        X = (xa + xp - xn) / 3.0
        y = ya.copy()
    elif encoding == "raw3p":
        X = np.vstack([xa, xp, xn])
        y = np.concatenate([ya, ya, -ya])
    else:
        raise ValueError(encoding)
    return X.astype(np.float64), y.astype(np.float64), X.shape[0]


def softplus(g, tau):
    a = np.asarray(g, dtype=np.float64) / tau
    out = np.empty_like(a)
    pos = a > 0.0
    out[pos] = a[pos] + np.log1p(np.exp(-a[pos]))
    out[~pos] = np.log1p(np.exp(a[~pos]))
    return tau * out


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)))


def forward(w, X, y, loss, cfg):
    """Return (loss_mean, grad) for supervised loss on (X, y).

    loss in {'logistic', 'hinge'}; mean loss = mean_mu ell(y_mu h_mu)
    + (lam/(2*n)) ||w||^2 with n = number of training points.
    """
    h = X @ w
    v = y * h
    if loss == "logistic":
        ell = softplus(-v, 1.0)
        d = -sigmoid(-v)  # d ell / d v
    elif loss == "hinge":
        g = cfg.kappa - v
        ell = softplus(g, cfg.tau_c)
        d = -sigmoid(g / cfg.tau_c)  # d ell / d v
    else:
        raise ValueError(loss)
    n = X.shape[0]
    grad = (X.T @ (y * d)) / n + (cfg.lam / n) * w
    loss_mean = float(ell.mean()) + (cfg.lam / (2.0 * n)) * float(w @ w)
    return loss_mean, grad


class Adam:
    def __init__(self, lr, b1, b2, eps):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.mw = None
        self.vw = None
        self.t = 0

    def step(self, w, grad):
        if self.mw is None:
            self.mw = np.zeros_like(w)
            self.vw = np.zeros_like(w)
        self.t += 1
        self.mw = self.b1 * self.mw + (1.0 - self.b1) * grad
        self.vw = self.b2 * self.vw + (1.0 - self.b2) * grad * grad
        mhat = self.mw / (1.0 - self.b1 ** self.t)
        vhat = self.vw / (1.0 - self.b2 ** self.t)
        return w - self.lr * mhat / (np.sqrt(vhat) + self.eps)


def train_one(w0, X, y, loss, cfg):
    from scipy.optimize import minimize
    w = w0.copy()
    lam, n = cfg.lam, X.shape[0]
    info = {"adam_steps_used": 0, "lbfgs_nit": 0, "status": "ok",
            "loss_init": None, "loss_final": None, "grad_norm_Lmean": np.nan,
            "converged": False}
    opt = Adam(cfg.adam_lr, cfg.adam_beta1, cfg.adam_beta2, cfg.adam_eps)
    prev_objs = []
    for it in range(cfg.adam_steps):
        lval, grad = forward(w, X, y, loss, cfg)
        w = opt.step(w, grad)
        prev_objs.append(lval)
        if len(prev_objs) > cfg.obj_window:
            prev_objs.pop(0)
        if len(prev_objs) == cfg.obj_window:
            span = abs(prev_objs[-1] - prev_objs[0])
            denom = 1.0 + abs(prev_objs[-1])
            if span / denom <= cfg.obj_tol:
                info["adam_steps_used"] = it + 1
                break
    else:
        info["adam_steps_used"] = cfg.adam_steps
    if info["loss_init"] is None:
        info["loss_init"] = float(forward(w0, X, y, loss, cfg)[0])
    info["loss_after_adam"] = float(forward(w, X, y, loss, cfg)[0])

    def fun_and_jac(ww):
        return forward(ww, X, y, loss, cfg)

    res = minimize(fun_and_jac, w, method="L-BFGS-B", jac=True,
                   options={"maxiter": cfg.lbfgs_maxiter, "ftol": cfg.lbfgs_ftol,
                            "gtol": cfg.lbfgs_gtol, "maxls": 40})
    w = res.x.astype(np.float64)
    info["lbfgs_nit"] = int(res.nit)
    info["lbfgs_status"] = int(res.status)
    info["lbfgs_message"] = str(res.message)
    loss_final, grad_final = forward(w, X, y, loss, cfg)
    info["loss_final"] = float(loss_final)
    info["grad_norm_Lmean"] = float(np.linalg.norm(grad_final))
    info["grad_norm_Lsum_rel"] = float(np.linalg.norm(n * grad_final) / (1.0 + np.linalg.norm(w)))
    info["converged"] = info["grad_norm_Lsum_rel"] <= cfg.grad_tol
    return w, info


def orient(w, X, y):
    S = float(np.sum(y * (X @ w)))
    flipped = S < 0.0
    winfo = {"S_train_before": S, "flipped": bool(flipped),
             "S_train_after": -S if flipped else S}
    if flipped:
        w = -w
    return w, winfo


def evaluate(w, x_test, y_test):
    h = x_test @ w
    emb = np.tanh(h)
    acc = float(np.mean((np.sign(h) == y_test).astype(float)))
    plus = emb[y_test > 0]
    minus = emb[y_test < 0]
    dplus2 = 0.5 * (2.0 * np.var(plus, ddof=1) + 2.0 * np.var(minus, ddof=1))
    dminus2 = (np.var(plus, ddof=0) + np.var(minus, ddof=0)
               + (plus.mean() - minus.mean()) ** 2)
    N = w.shape[0]
    M_emp = float(w.mean())
    Q_emp = float(w @ w / N)
    align = float(M_emp / math.sqrt(Q_emp)) if Q_emp > 0 else float("nan")
    return dict(Acc=acc, Dplus2=float(dplus2), Dminus2=float(dminus2),
                M_emp=M_emp, Q_emp=Q_emp, align=align)


def run_cell(alpha, Delta, N, repeat, encoding, loss, cfg, kappa=None):
    """One training: one seeded dataset/init/test, one supervised objective."""
    import dataclasses as _dc
    xa, xp, xn, ya, P = make_triplets(alpha, Delta, N, repeat)
    X, y, n_train = encode_dataset(encoding, xa, xp, xn, ya)
    x_test, y_test = make_test(Delta, N, repeat, cfg.test_per_class)
    w0 = make_init(N, alpha, Delta, repeat)
    if kappa is not None:
        cfg = _dc.replace(cfg, kappa=kappa)
    w, info = train_one(w0, X, y, loss, cfg)
    w, winfo = orient(w, X, y)
    ev = evaluate(w, x_test, y_test)
    return dict(alpha=alpha, Delta=Delta, N=N, P=P, n_train=n_train,
                repeat=repeat, encoding=encoding, loss=loss,
                kappa=float(getattr(cfg, "kappa", 1.0)), w0=w0, w=w, info=info,
                winfo=winfo, **ev)


if __name__ == "__main__":
    print("e4_common.py: import me (see e4_run_experiment.py)")
