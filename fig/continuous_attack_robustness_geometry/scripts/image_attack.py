#!/usr/bin/env python3
"""Image attacks: FGSM / PGD / Gaussian sweeps and geometry + margin metrics.

FGSM:  true-label cross-entropy, single-step, untargeted, no random start, full
       backprop through flatten/encoder/L2-norm/classifier.
PGD:   true-label cross-entropy, 'steps' iterations x 'restarts' random restarts,
       step eps/steps, random init uniform(-eps,eps) then clip to [0,1], each
       step projected to the intersection of the L_inf ball around the original
       and [0,1].  Per-sample candidate pool = clean + FGSM + every restart/step;
       selection prefers misclassification, then larger cross-entropy, then
       earlier appearance.  A separate "pure PGD" success flag uses only
       restart/step candidates.
Gaussian: per-pixel independent noise, K realisations averaged.

Metrics (all samples, true labels, float64 accumulation for distances):
  Acc, D_-^2, D_+^2, classification margin s = logit_y - max_{j != y} logit_j
  (mean, p10/p50/p90), per-sample correctness, per-class accuracy, confusion.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from gaussian_core import distance_moments_general


@torch.no_grad()
def forward(enc, clf, x, batch_size=512):
    enc.eval(); clf.eval()
    Zs, Ls = [], []
    for i in range(0, x.shape[0], batch_size):
        xb = x[i:i + batch_size]
        zb = enc(xb)
        lb = clf(zb)
        Zs.append(zb); Ls.append(lb)
    return torch.cat(Zs, dim=0), torch.cat(Ls, dim=0)


def classification_margin(logits, labels):
    n, C = logits.shape
    idx = torch.arange(C, device=logits.device).unsqueeze(0)
    mask = (idx == labels.unsqueeze(1))
    logit_y = logits.gather(1, labels.unsqueeze(1)).squeeze(1)
    other = logits.masked_fill(mask, float("-inf"))
    max_other = other.max(dim=1).values
    return logit_y - max_other


def _metrics_from_logits(logits, labels):
    pred = logits.argmax(dim=1)
    correct = (pred == labels)
    acc = float(correct.float().mean().item())
    s = classification_margin(logits, labels)
    s_np = s.double().cpu().numpy()
    margin_mean = float(s_np.mean())
    margin_p10 = float(np.percentile(s_np, 10))
    margin_p50 = float(np.percentile(s_np, 50))
    margin_p90 = float(np.percentile(s_np, 90))
    per_class = np.zeros(10)
    for c in range(10):
        m = (labels == c)
        if m.any():
            per_class[c] = float(correct[m].float().mean().item())
    cm = np.zeros((10, 10), dtype=np.int64)
    np.add.at(cm, (labels.cpu().numpy().astype(np.int64), pred.cpu().numpy().astype(np.int64)), 1)
    return dict(acc=acc, margin_mean=margin_mean, margin_p10=margin_p10,
                margin_p50=margin_p50, margin_p90=margin_p90,
                correct=correct.cpu().numpy().astype(np.uint8),
                margin=s_np.astype(np.float32),
                per_class=per_class, confusion=cm)


def _geometry(emb, labels):
    Z = emb.double().cpu().numpy()
    lb = labels.cpu().numpy()
    Dp2, Dm2 = distance_moments_general(Z, lb)
    classes = np.unique(lb)
    class_n = np.zeros(10, dtype=np.int64)
    class_T = np.zeros((10, Z.shape[1]), dtype=np.float64)
    class_S = np.zeros(10, dtype=np.float64)
    for c in classes:
        Zc = Z[lb == c]
        class_n[c] = Zc.shape[0]
        class_T[c] = Zc.sum(axis=0)
        class_S[c] = float((Zc * Zc).sum())
    return dict(Dplus2=float(Dp2), Dminus2=float(Dm2), class_n=class_n,
                class_T=class_T, class_S=class_S)


def fgsm_batch(enc, clf, x, y, eps):
    xb = x.clone().requires_grad_(True)
    logits = clf(enc(xb))
    loss = F.cross_entropy(logits, y, reduction="none")
    grad = torch.autograd.grad(loss.sum(), xb)[0]
    x_adv = torch.clamp(x.detach() + eps * grad.sign(), 0.0, 1.0)
    return x_adv, loss.detach(), grad


def pgd_batch(enc, clf, x, y, eps, steps, restarts, step_size, randinit_gens):
    n = x.shape[0]
    device = x.device
    with torch.no_grad():
        lc = clf(enc(x))
    ce_clean = F.cross_entropy(lc, y, reduction="none")
    wrong_clean = (lc.argmax(1) != y)
    x_f, _clean_ce, _grad = fgsm_batch(enc, clf, x, y, eps)
    with torch.no_grad():
        lf = clf(enc(x_f))
    # Bug fix (PLAN Sec. 12.2 item 4): the FGSM candidate's cross-entropy must be
    # evaluated on the *attacked* input x_f, not on the clean input.  fgsm_batch
    # returns the clean cross-entropy (used only for the gradient), which was
    # previously mistaken for the attacked candidate's cross-entropy in the
    # candidate-selection tie-break.
    ce_f = F.cross_entropy(lf, y, reduction="none")
    wrong_f = (lf.argmax(1) != y)

    best_x = x.clone()
    best_logits = lc.detach()
    best_wrong = wrong_clean.clone()
    best_ce = ce_clean.detach().clone()
    best_src = torch.zeros(n, dtype=torch.int32, device=device)
    pure_wrong = torch.zeros(n, dtype=torch.bool, device=device)

    def consider(cand_x, logits, ce, src, is_pure):
        wrong = (logits.argmax(1) != y)
        better = (wrong & (~best_wrong)) | ((wrong == best_wrong) & (ce > best_ce))
        if better.any():
            best_x[better] = cand_x[better]
            best_logits[better] = logits[better]
            best_wrong[better] = wrong[better]
            best_ce[better] = ce[better]
            best_src[better] = src
        if is_pure:
            pure_wrong.copy_(pure_wrong | wrong)

    consider(x, lc.detach(), ce_clean, 0, False)
    consider(x_f, lf.detach(), ce_f, 1, False)

    zero_grad_count = 0
    lo = torch.clamp(x - eps, 0.0, 1.0)
    hi = torch.clamp(x + eps, 0.0, 1.0)
    for r in range(restarts):
        # Random init is drawn from the CPU generator (identical to the CPU
        # reference) and moved to the device, so GPU runs reproduce the same
        # seeded uniform(-eps, eps) restart noise as the local CPU protocol.
        noise = (2.0 * torch.rand(n, *x.shape[1:], generator=randinit_gens[r]) - 1.0) * eps
        noise = noise.to(device)
        xa = torch.clamp(x + noise, 0.0, 1.0)
        for s in range(steps):
            xr = xa.detach().requires_grad_(True)
            logits = clf(enc(xr))
            ce = F.cross_entropy(logits, y, reduction="none")
            ce.sum().backward()
            grad = xr.grad
            gmax = grad.view(n, -1).abs().max(dim=1).values
            zero_grad_count += int((gmax <= 1e-12).sum().item())
            consider(xr.detach(), logits.detach(), ce.detach(), 2 + r * steps + s, True)
            xa = torch.clamp(xr.detach() + step_size * grad.sign(), lo, hi)

    with torch.no_grad():
        best_z = enc(best_x)
        best_logits = clf(best_z)
    return dict(
        best_x=best_x.detach(), best_z=best_z.detach(), best_logits=best_logits.detach(),
        best_ce=best_ce, best_src=best_src, pure_success=pure_wrong,
        zero_grad_count=zero_grad_count,
    )


def attack_norms(x_adv, x_orig):
    d = (x_adv - x_orig).double()
    linf = float(d.abs().max().item())
    l2 = float((d * d).sum(dim=1).sqrt().mean().item())
    clip_frac = float(((x_adv <= 0.0) | (x_adv >= 1.0)).float().mean().item())
    return linf, l2, clip_frac


if __name__ == "__main__":
    print("image_attack.py: import me")
