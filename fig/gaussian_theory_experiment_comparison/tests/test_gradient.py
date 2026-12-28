"""Gradient check for the manual gradient in experiment.forward()."""
import sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import experiment as E

np.random.seed(0)
alpha, Delta, N, repeat = 0.3, 0.3, 30, 0
xa, xp, xn, ya, P = E.make_triplets(alpha, Delta, N, repeat)
w0 = E.make_init(N, alpha, Delta, repeat)
dF = 1.5

loss, grad, _ = E.forward(w0, xa, xp, xn, dF, E.CFG.tau)
print("loss_mean =", loss)

# finite differences
eps = 1e-6
num = np.zeros_like(w0)
for i in range(N):
    wp = w0.copy(); wp[i] += eps
    wm = w0.copy(); wm[i] -= eps
    lp, _, _ = E.forward(wp, xa, xp, xn, dF, E.CFG.tau)
    lm, _, _ = E.forward(wm, xa, xp, xn, dF, E.CFG.tau)
    num[i] = (lp - lm) / (2 * eps)
err = np.abs(num - grad)
rel = err / (1.0 + np.abs(num))
print("max abs err vs FD =", err.max(), " max rel =", rel.max())

# torch autograd cross-check
import torch
torch.set_default_dtype(torch.float64)
w = torch.tensor(w0, dtype=torch.float64, requires_grad=True)
Xa = torch.tensor(xa); Xp = torch.tensor(xp); Xn = torch.tensor(xn)
fa = torch.tanh(Xa @ w); fp = torch.tanh(Xp @ w); fn = torch.tanh(Xn @ w)
g = (fa - fp) ** 2 - (fa - fn) ** 2 + dF
emp = torch.nn.functional.softplus(g / E.CFG.tau).mean() * E.CFG.tau
reg = (E.CFG.lam / (2.0 * P)) * torch.sum(w * w)
loss_t = emp + reg
loss_t.backward()
err_t = np.abs(w.grad.numpy() - grad)
print("max abs err vs torch =", err_t.max())
assert rel.max() < 1e-5 and err_t.max() < 1e-9, "Gradient check failed"
print("OK")
