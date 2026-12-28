#!/usr/bin/env python3
"""Attack-level unit tests: image gradient (finite difference), budget, candidate.

Standalone runner.  Mirrors acceptance N04 / N06 / A01.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import image_core as ic
import image_attack as ia

REPO = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
RUNS = os.path.join(REPO, "fig", "mnist_fashionmnist_robustness_geometry", "data", "runs")


def models(margin):
    """Exercise a saved run if available, otherwise test the same architecture."""
    if os.path.isfile(os.path.join(RUNS, "MNIST_r0.npz")):
        return ic.load_model(RUNS, "MNIST", 0, margin, torch.device("cpu"))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42 + margin)
        return ic.Encoder(), ic.LinearClassifier()


def test_gradient():
    enc, clf = models(2)
    enc.eval(); clf.eval()
    torch.manual_seed(0)
    # Dense noise can deactivate every ReLU of a trained digit encoder.
    # Use a localized foreground and double precision for central differences.
    enc.double()
    clf.double()
    x = torch.zeros(1, 28, 28, dtype=torch.float64)
    x[:, 5:23, 12:16] = torch.rand(1, 18, 4, dtype=torch.float64)
    x = x.reshape(1, 784).requires_grad_(True)
    y = torch.tensor([3])
    logits = clf(enc(x))
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    g_auto = x.grad.detach().clone()
    e = torch.zeros_like(x)
    max_rel = 0.0
    n_checked = 0
    for i in range(10):
        idx = int((i * 137 + 11) % 784)
        if float(g_auto[0, idx].abs()) < 1e-6:
            continue
        e.zero_(); e[0, idx] = 1.0
        h = 1e-5
        with torch.no_grad():
            lp = torch.nn.functional.cross_entropy(clf(enc(x + h * e)), y)
            lm = torch.nn.functional.cross_entropy(clf(enc(x - h * e)), y)
        g_fd = (lp - lm) / (2 * h)
        rel = abs(float(g_fd) - float(g_auto[0, idx])) / max(abs(float(g_fd)), abs(float(g_auto[0, idx])), 1e-6)
        max_rel = max(max_rel, rel)
        n_checked += 1
    assert n_checked >= 5 and max_rel <= 0.02, f"rel={max_rel:.4f} checked={n_checked}"
    print(f"[ok] gradient finite-diff rel={max_rel:.4f} ({n_checked} dirs)", flush=True)


def test_budget():
    enc, clf = models(0)
    enc.eval(); clf.eval()
    x = torch.rand(64, 784)
    y = torch.randint(0, 10, (64,))
    for eps in (0.1, 0.2, 0.4):
        x_f, ce, _ = ia.fgsm_batch(enc, clf, x, y, eps)
        lo = torch.clamp(x - eps, 0, 1); hi = torch.clamp(x + eps, 0, 1)
        assert (x_f >= lo - 1e-6).all() and (x_f <= hi + 1e-6).all()
    print("[ok] FGSM budget L_inf <= eps and pixels in [0,1]", flush=True)


def test_pgd_inclusion():
    enc, clf = models(0)
    enc.eval(); clf.eval()
    x = torch.rand(64, 784); y = torch.randint(0, 10, (64,))
    eps = 0.2
    gens = [torch.Generator().manual_seed(s) for s in (11, 22, 33, 44, 55)]
    res = ia.pgd_batch(enc, clf, x, y, eps, 20, 5, eps / 20, gens)
    pgd_wrong = (res["best_logits"].argmax(1) != y)
    with torch.no_grad():
        clean_wrong = (clf(enc(x)).argmax(1) != y)
    x_f, ce, _ = ia.fgsm_batch(enc, clf, x, y, eps)
    with torch.no_grad():
        fgsm_wrong = (clf(enc(x_f)).argmax(1) != y)
    assert (clean_wrong & (~pgd_wrong)).sum().item() == 0
    assert (fgsm_wrong & (~pgd_wrong)).sum().item() == 0
    print("[ok] PGD error set includes clean and FGSM error sets", flush=True)


if __name__ == "__main__":
    test_gradient()
    test_budget()
    test_pgd_inclusion()
    print("ALL attack tests passed", flush=True)
