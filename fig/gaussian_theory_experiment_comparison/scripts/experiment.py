#!/usr/bin/env python3
"""Core experiment routines for the Gaussian triplet-loss perceptron.

Self-contained implementation of the model, loss, data generation, training and
evaluation defined in PLAN.md (and AGENTS.md).  Everything is float64 and
full-batch.  No network beyond a bias-free N -> 1 linear map with scalar tanh.

Model (PLAN.md Sec. 4.2):
    h_w(x) = w^T x,  f_w(x) = tanh(h_w(x)),  w in R^N,  bias=False.

Data (PLAN.md Sec. 4.1), P = alpha N independent fixed triplets, per mu:
    y^mu ~ {+1,-1} balanced;  xi_A, xi_P, xi_N ~ N(0, I_N) independent;
    x_A = (m y / N) 1 + (Delta / sqrt(N)) xi_A
    x_P = (m y / N) 1 + (Delta / sqrt(N)) xi_P
    x_N = (-m y / N) 1 + (Delta / sqrt(N)) xi_N

Loss (PLAN.md Sec. 4.3):
    d_plus[mu]  = (f(x_A[mu]) - f(x_P[mu]))^2
    d_minus[mu] = (f(x_A[mu]) - f(x_N[mu]))^2
    g[mu]       = d_plus[mu] - d_minus[mu] + d_F
    phi_tau(g)  = tau * softplus(g / tau)
    L_sum(w)    = sum_mu phi_tau(g[mu]) + (lambda/2) ||w||^2
    L_mean(w)   = L_sum(w) / P = mean_mu phi_tau(g[mu]) + (lambda/(2P)) ||w||^2

Only L_mean is minimized (same argmin as L_sum); the regularizer in the mean
loss is exactly lambda ||w||^2 / (2P) as required by AGENTS.md.

Orientation uses TRAINING labels only (PLAN.md Sec. 6.3):
    S_train = sum over 3P labelled training vectors of y_j h_w(x_j);
    if S_train < 0 the weight is flipped globally.

Test set (PLAN.md Sec. 6.4): 10,000 independent inputs per class with the same
m, Delta, N scaling, shared across all margins within a repeat.

Author: gaussian_theory_experiment_comparison task, 2026-09-21.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, asdict

import numpy as np


@dataclass(frozen=True)
class Config:
    m: float = 1.0
    lam: float = 0.8
    tau: float = 0.25
    reference_beta: float = 20.0
    alphas: tuple = (0.3, 1.2)
    deltas: tuple = (0.3, 0.6)
    Ns: tuple = (100, 200, 500)
    dF_values: tuple = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5)
    repeats: tuple = tuple(range(10))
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
    init_scale: float = 1.0

    def to_dict(self):
        return asdict(self)


CFG = Config()


def derive_seed(kind, alpha, Delta, N, repeat,
                base="gaussian_theory_experiment_comparison_v1") -> int:
    s = base + "|" + kind + "|alpha=" + repr(alpha) + "|Delta=" + repr(Delta)
    s += "|N=" + repr(N) + "|repeat=" + repr(repeat)
    return int(hashlib.sha256(s.encode()).hexdigest()[:16], 16) % (2 ** 31)


def rng_for(kind, alpha, Delta, N, repeat):
    return np.random.default_rng(derive_seed(kind, alpha, Delta, N, repeat))


def sample_gaussian(labels, N, m, Delta, rng):
    y = labels.reshape(-1, 1).astype(np.float64)
    mean = (m * y / N) * np.ones((y.shape[0], N), dtype=np.float64)
    noise = (Delta / math.sqrt(N)) * rng.standard_normal((y.shape[0], N))
    return (mean + noise).astype(np.float64)


def make_triplets(alpha, Delta, N, repeat):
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


def forward(w, xa, xp, xn, dF, tau):
    ha = xa @ w
    hp = xp @ w
    hn = xn @ w
    fa = np.tanh(ha)
    fp = np.tanh(hp)
    fn = np.tanh(hn)
    da = 1.0 - fa * fa
    dp = 1.0 - fp * fp
    dn = 1.0 - fn * fn
    d_plus = (fa - fp) ** 2
    d_minus = (fa - fn) ** 2
    g = d_plus - d_minus + dF
    phi = softplus(g, tau)
    s = sigmoid(g / tau)
    P = xa.shape[0]
    c_a = s * da * (fn - fp)
    c_p = -s * dp * (fa - fp)
    c_n = s * dn * (fa - fn)
    grad_emp = (2.0 / P) * (xa.T @ c_a + xp.T @ c_p + xn.T @ c_n)
    grad = grad_emp + (CFG.lam / P) * w
    loss_mean = float(phi.mean()) + (CFG.lam / (2.0 * P)) * float(w @ w)
    return loss_mean, grad, (ha, hp, hn, g, phi, d_plus, d_minus)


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


def train_one(w0, xa, xp, xn, dF, cfg):
    from scipy.optimize import minimize
    w = w0.copy()
    tau, lam, P = cfg.tau, cfg.lam, xa.shape[0]
    info = {"adam_steps_used": 0, "lbfgs_nit": 0, "status": "ok",
            "loss_init": None, "loss_final": None, "grad_norm_Lmean": np.nan,
            "converged": False}
    opt = Adam(cfg.adam_lr, cfg.adam_beta1, cfg.adam_beta2, cfg.adam_eps)
    prev_objs = []
    for it in range(cfg.adam_steps):
        loss, grad, _d = forward(w, xa, xp, xn, dF, tau)
        w = opt.step(w, grad)
        prev_objs.append(loss)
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
        info["loss_init"] = float(forward(w0, xa, xp, xn, dF, tau)[0])
    info["loss_after_adam"] = float(forward(w, xa, xp, xn, dF, tau)[0])

    def fun_and_jac(ww):
        loss, grad, _d = forward(ww, xa, xp, xn, dF, tau)
        return loss, grad

    res = minimize(fun_and_jac, w, method="L-BFGS-B", jac=True,
                   options={"maxiter": cfg.lbfgs_maxiter, "ftol": cfg.lbfgs_ftol,
                            "gtol": cfg.lbfgs_gtol, "maxls": 40})
    w = res.x.astype(np.float64)
    info["lbfgs_nit"] = int(res.nit)
    info["lbfgs_status"] = int(res.status)
    info["lbfgs_message"] = str(res.message)
    loss_final, grad_final, _d = forward(w, xa, xp, xn, dF, tau)
    info["loss_final"] = float(loss_final)
    info["grad_norm_Lmean"] = float(np.linalg.norm(grad_final))
    info["grad_norm_Lsum_rel"] = float(np.linalg.norm(P * grad_final) / (1.0 + np.linalg.norm(w)))
    info["converged"] = info["grad_norm_Lsum_rel"] <= cfg.grad_tol
    return w, info


def orient(w, xa, xp, xn, ya):
    ha = xa @ w
    hp = xp @ w
    hn = xn @ w
    S = float(np.sum(ya * (ha + hp - hn)))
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
    return dict(Acc=float(acc), Dplus2=float(dplus2), Dminus2=float(dminus2),
                M_emp=M_emp, Q_emp=Q_emp)


def run_repeat(alpha, Delta, N, repeat, cfg):
    xa, xp, xn, ya, P = make_triplets(alpha, Delta, N, repeat)
    x_test, y_test = make_test(Delta, N, repeat, cfg.test_per_class)
    w0 = make_init(N, alpha, Delta, repeat)
    margins = []
    for dF in cfg.dF_values:
        w, info = train_one(w0, xa, xp, xn, dF, cfg)
        w_or, winfo = orient(w, xa, xp, xn, ya)
        ev = evaluate(w_or, x_test, y_test)
        M_or = float(w_or.mean())
        Q_or = float(w_or @ w_or / N)
        margins.append({
            "alpha": alpha, "Delta": Delta, "N": N, "P": P, "repeat": repeat,
            "dF": float(dF), "converged": bool(info["converged"]),
            "grad_norm_Lsum_rel": info["grad_norm_Lsum_rel"],
            "loss_final": info["loss_final"],
            "adam_steps_used": info["adam_steps_used"],
            "lbfgs_nit": info["lbfgs_nit"], "lbfgs_status": info["lbfgs_status"],
            "flipped": winfo["flipped"], "S_train_after": winfo["S_train_after"],
            "M_emp_before": float(w.mean()), "M_emp": M_or, "Q_emp": Q_or,
            "Acc": ev["Acc"], "Dplus2": ev["Dplus2"], "Dminus2": ev["Dminus2"],
            "w": w_or.copy(),
        })
    return {"alpha": alpha, "Delta": Delta, "N": N, "P": P, "repeat": repeat,
            "w0": w0, "ya": ya, "margins": margins}


if __name__ == "__main__":
    print("experiment.py: import me (see run_trial.py / run_experiment.py)")
