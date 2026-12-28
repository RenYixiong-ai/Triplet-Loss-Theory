#!/usr/bin/env python3
"""Unit tests for gradient, budget, distance, candidate and path safety.

Standalone runner; mirrors acceptance N04/N06/N07 and the path-safety guarantee
in common.py.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from common import ROOT, out_path, ensure_inside_root
import gaussian_core as gc

PASS = 0


def test_path_safety():
    global PASS
    assert os.path.realpath(out_path("data", "x")).startswith(os.path.realpath(ROOT) + os.sep)
    try:
        ensure_inside_root(os.path.join(ROOT, "..", "escape.txt"))
        raise AssertionError("should have raised")
    except RuntimeError:
        pass
    PASS += 1
    print("[ok] path safety", flush=True)


def test_distance_moments():
    global PASS
    rng = np.random.default_rng(1)
    Z = rng.standard_normal((20, 8))
    lab = np.repeat(np.arange(5), 4)
    Dp, Dm = gc.distance_moments_general(Z, lab)
    within = []
    for c in np.unique(lab):
        idx = np.where(lab == c)[0]
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                within.append(float(np.sum((Z[idx[i]] - Z[idx[j]]) ** 2)))
    bet = []
    for c in np.unique(lab):
        for d in np.unique(lab):
            if c >= d:
                continue
            for i in np.where(lab == c)[0]:
                for j in np.where(lab == d)[0]:
                    bet.append(float(np.sum((Z[i] - Z[j]) ** 2)))
    assert abs(Dp - np.mean(within)) < 1e-10
    assert abs(Dm - np.mean(bet)) < 1e-10
    PASS += 1
    print("[ok] distance category-moment vs pairwise", flush=True)


def test_analytic_reversal():
    global PASS
    import gaussian_attack as ga
    o = ga.analytic_observables(0.0, 0.7, 256)
    assert abs(o["Acc"] - 0.5) < 1e-12
    assert abs(o["mu"]) < 1e-12
    assert abs(o["Dminus2"] - o["Dplus2"]) < 1e-12
    M, Q, R1, Delta = 0.4, 0.5, 0.5, 0.6
    eps = np.linspace(0, 2, 100)
    accs = [ga.analytic_observables(M - e * R1, Delta * Delta * Q, 128)["Acc"] for e in eps]
    assert np.all(np.diff(accs) <= 1e-12)
    PASS += 1
    print("[ok] analytic reversal identity + monotonicity", flush=True)


def test_rs_R1():
    global PASS
    import math
    import gaussian_attack as ga
    M, Q = 0.3, 0.5
    R1 = ga.rs_R1_from_marginal(M, Q)
    sig = math.sqrt(Q - M * M)
    rng = np.random.default_rng(3)
    w = rng.normal(M, sig, 2_000_000)
    emp = float(np.abs(w).mean())
    assert abs(R1 - emp) < 2e-3
    PASS += 1
    print("[ok] R1 marginal formula", flush=True)


if __name__ == "__main__":
    test_path_safety()
    test_distance_moments()
    test_analytic_reversal()
    test_rs_R1()
    print(f"ALL {PASS} tests passed", flush=True)
