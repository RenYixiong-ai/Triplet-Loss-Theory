#!/usr/bin/env python3
"""Regression tests for the E6 K-subset experiment (pre-registered design checks).

Run:  python tests/test_subset_geometry.py
Checks:
  1. b_K = 2K/(K-1) bound is saturated by collapsed zero-mean configurations
     and respected by random configurations (numerical verification).
  2. merged-class configurations also saturate the bound (second equality case).
  3. K=2 negative sampling picks the only other class.
  4. Gram matrix is symmetric; D_->^2 estimator matches the brute-force value.
  5. Margin grids contain the pre-registered b_K +/- 0.2 refinement points.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PKG, "scripts"))

import e6_subset_experiment as e6  # noqa: E402


def collapsed_config(K, n, rng, merge_pairs=0):
    """K class centres on the unit sphere with zero mean; optional merged classes."""
    centres = []
    for a in range(K):
        if merge_pairs and a in merge_pairs:
            centres.append(centres[merge_pairs[a]])
        else:
            centres.append(rng.normal(size=64))
    C = np.array(centres)
    C = (C - C.mean(axis=0))
    C = C / np.linalg.norm(C, axis=1, keepdims=True)
    # enforce exact zero mean by projecting one direction out (keep on sphere by renormalising)
    for _ in range(3):
        m = C.mean(axis=0)
        C = C - m
        C = C / np.linalg.norm(C, axis=1, keepdims=True)
    return C


def sample_data(C, n, rng, spread=1e-3):
    K = len(C)
    labels = np.repeat(np.arange(K), n)
    Z = C[labels] + spread * rng.normal(size=(K * n, 64))
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    return torch.tensor(Z, dtype=torch.float32), torch.tensor(labels), K


def test_bound():
    rng = np.random.default_rng(0)
    for K in (2, 3, 5, 10):
        n = 50
        C = collapsed_config(K, n, rng)
        Z, y, _ = sample_data(C, n, rng)
        dm = e6.distance_moments(Z, y, K)
        b = 2.0 * K / (K - 1)
        assert abs(dm["Dminus2"] - b) / b < 0.01, (K, dm["Dminus2"], b)
        assert dm["mu2"] < 1e-3, (K, dm["mu2"])


def test_merged_saturates():
    """Merged classes still saturate the bound (K=4: {1,2}->e, {3,4}->-e)."""
    rng = np.random.default_rng(1)
    K, n = 4, 60
    C = np.zeros((K, 64))
    C[0] = C[1] = np.eye(64)[0]
    C[2] = C[3] = -np.eye(64)[0]
    Z, y, _ = sample_data(C, n, rng)
    dm = e6.distance_moments(Z, y, K)
    b = 2.0 * K / (K - 1)
    assert abs(dm["Dminus2"] - b) / b < 0.01, dm["Dminus2"]
    assert dm["mmin"] < 1e-3, dm["mmin"]  # collapsed pair detected


def test_random_upper_bound():
    rng = np.random.default_rng(2)
    for K in (2, 3, 5, 10):
        n = 40
        Z = rng.normal(size=(K * n, 64))
        Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        labels = torch.tensor(np.repeat(np.arange(K), n))
        dm = e6.distance_moments(torch.tensor(Z, dtype=torch.float32), labels, K)
        b = 2.0 * K / (K - 1)
        assert dm["Dminus2"] <= b + 1e-6, (K, dm["Dminus2"], b)


def test_k2_negative_sampling():
    rng = np.random.default_rng(3)
    labels = np.array([0, 0, 1, 1])
    class_indices = {0: np.array([0, 1]), 1: np.array([2, 3])}
    neg = e6.sample_negative(labels, class_indices, rng, K=2)
    assert np.all(labels[neg] != labels), "negative must be from the other class"


def test_gram_symmetry_and_estimator():
    rng = np.random.default_rng(4)
    K, n = 3, 30
    Z = torch.tensor(rng.normal(size=(K * n, 64)), dtype=torch.float32)
    Z = torch.nn.functional.normalize(Z, dim=1)
    y = torch.tensor(np.repeat(np.arange(K), n))
    dm = e6.distance_moments(Z, y, K)
    G = dm["Gram"]
    assert np.allclose(G, G.T), "Gram matrix not symmetric"
    # brute-force D_->^2
    vals = []
    Zn = Z.numpy()
    for a in range(K):
        for b in range(a + 1, K):
            d = ((Zn[a * n:(a + 1) * n, None, :] - Zn[b * n:(b + 1) * n, None, :] if False else
                 Zn[a * n:(a + 1) * n][:, None, :] - Zn[b * n:(b + 1) * n][None, :, :]) ** 2).sum(-1)
            vals.append(d.mean())
    assert abs(dm["Dminus2"] - np.mean(vals)) < 1e-3


def test_margin_grids():
    for sid, pts in (("K2_H", [3.8, 4.2]), ("K3_H", [2.8, 3.2]), ("K5_H", [2.3, 2.7])):
        grid = e6.margins_for(sid)
        for p in pts:
            assert p in grid, (sid, p, grid)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[ok] {name}")
    print("all tests passed")
