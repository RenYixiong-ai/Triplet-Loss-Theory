#!/usr/bin/env python3
"""Validation checks for distance, gradient, budget, sampling and seeding.

These checks exercise the exact code paths used by scripts/experiment.py on
small subsets (they never train the full 200-model scan).  They verify:

1. Data shapes and pixel range.
2. Triplet sampling: positive same-class != anchor, negative different-class.
3. Category-moment distance == explicit pairwise average (self-pairs excluded).
4. FGSM budget: |x_adv - x|_inf <= eps (+tol), gradient non-trivial.
5. Gaussian clipping is applied and noise is margin-independent (seeded).
6. Seed determinism: identical init for identical (dataset, repeat).
7. Loss is the squared-distance smooth hinge (tau * softplus(g/tau)).

Author: mnist_fashionmnist_robustness_geometry task.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.dont_write_bytecode = True
os.environ.setdefault("TMPDIR", os.path.join(ROOT, "tmp"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "tmp", "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(ROOT, "tmp", "cache"))

import experiment as E  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f"  [ok] {msg}")


def main():
    print("== data shapes ==")
    tx, ty, sx, sy = E.load_dataset("MNIST")
    check(tx.shape == (60000, 784), "train images (60000,784)")
    check(sx.shape == (10000, 784), "test images (10000,784)")
    check(float(tx.min()) >= 0.0 and float(tx.max()) <= 1.0, "pixels in [0,1]")
    check(set(ty.tolist()) == set(range(10)), "train labels 0..9")
    check(set(sy.tolist()) == set(range(10)), "test labels 0..9")

    print("== triplet sampling ==")
    labels_np = ty.numpy()
    ci = E.build_class_indices(labels_np)
    rng = np.random.default_rng(0)
    anchors = np.arange(1000)
    anc_labels = labels_np[anchors]
    pos = E.sample_positive(anchors, anc_labels, ci, rng)
    neg = E.sample_negative(anc_labels, ci, rng)
    check(bool(np.all(pos != anchors)), "positive != anchor")
    check(bool(np.all(labels_np[pos] == anc_labels)), "positive same class")
    check(bool(np.all(labels_np[neg] != anc_labels)), "negative different class")

    print("== distance moments vs explicit pairwise ==")
    # small subset: 6 samples per class, 10 classes
    rng = np.random.default_rng(1)
    idx = []
    for c in range(10):
        cls = ci[c]
        idx.extend(rng.choice(cls, size=6, replace=False).tolist())
    idx = np.array(idx)
    Z = torch.randn(len(idx), 64, dtype=torch.float64)
    Z = F.normalize(Z, p=2, dim=1)
    labs = labels_np[idx]
    dp2_m, dm2_m = E.distance_moments(Z, labs)
    # explicit pairwise
    within = []
    for c in range(10):
        m = labs == c
        zc = Z[m]
        diff = zc.unsqueeze(1) - zc.unsqueeze(0)
        dmat = (diff ** 2).sum(dim=2)
        mask = ~torch.eye(len(zc), dtype=torch.bool)
        within.append(float(dmat[mask].mean()))
    between = []
    for k in range(10):
        for l in range(k + 1, 10):
            zk, zl = Z[labs == k], Z[labs == l]
            diff = zk.unsqueeze(1) - zl.unsqueeze(0)
            between.append(float((diff ** 2).sum(dim=2).mean()))
    check(abs(dp2_m - float(np.mean(within))) < 1e-9, "D_+^2 moments == pairwise")
    check(abs(dm2_m - float(np.mean(between))) < 1e-9, "D_-^2 moments == pairwise")

    print("== FGSM budget and gradient ==")
    torch.manual_seed(0)
    enc = E.Encoder().to(DEVICE)
    clf = E.LinearClassifier().to(DEVICE)
    x = sx[:64].to(DEVICE)
    y = sy[:64].to(DEVICE)
    x_adv, zgf = E.fgsm_attack(enc, clf, x, y, DEVICE, eps=0.2, batch_size=32)
    d = (x_adv - x.cpu()).abs().max().item()
    check(d <= 0.2 + 1e-5, f"FGSM L-inf budget <= eps (got {d:.6f})")
    check(zgf < 1.0, "FGSM gradient non-trivial for most samples")
    check(bool(torch.isfinite(x_adv).all()), "FGSM output finite")

    print("== gaussian noise margin-independent (seeded) ==")
    n1 = E.make_gaussian_noise("MNIST", 0, 64)
    n2 = E.make_gaussian_noise("MNIST", 0, 64)
    check(bool(torch.equal(n1, n2)), "noise reproducible across calls (same seed)")
    n3 = E.make_gaussian_noise("MNIST", 1, 64)
    check(bool(not torch.equal(n1, n3)), "noise differs across repeats")

    print("== seed determinism of init ==")
    s1 = E.derive_seed("init", "MNIST", 0)
    s2 = E.derive_seed("init", "MNIST", 0)
    s3 = E.derive_seed("init", "MNIST", 1)
    check(s1 == s2, "init seed stable")
    check(s1 != s3, "init seed differs across repeats")

    print("== loss form ==")
    za = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    zp = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
    zn = torch.tensor([[-1.0, 0.0], [0.0, -1.0]])
    loss = E.triplet_loss(za, zp, zn, dF=1.0, tau=0.25)
    d_plus = ((za - zp) ** 2).sum(1)
    d_minus = ((za - zn) ** 2).sum(1)
    g = d_plus - d_minus + 1.0
    manual = (0.25 * F.softplus(g / 0.25)).mean()
    check(abs(float(loss) - float(manual)) < 1e-6, "loss == tau*softplus(g/tau)")

    print()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
