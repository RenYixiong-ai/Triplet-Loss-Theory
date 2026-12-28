#!/usr/bin/env python3
"""Closed-form analytic references for E4: oracle and sample-mean classifier.

oracle (direction known, evaluated on the ORIGINAL test distribution):
    Acc_oracle = Phi(m/Delta)
    [aggregated-distribution test: Phi(sqrt(3) m/Delta)]

sample-mean classifier  w_hat = (1/n_train) sum_mu y_mu x_mu, tested on the
ORIGINAL distribution (noise Delta).  Field w_hat.x_test has mean m^2/N and
variance (verified by Monte Carlo, /tmp/mc2.py):

    Var = m^2 Delta^2 / N^2          (test noise x E[w_hat])
        + Delta_s^2 m^2 / (N^2 P)    (train noise x signal)
        + Delta_s^2 Delta^2 / (N P)  (train x test noise)

with (alpha_s, Delta_s) = (alpha, Delta/sqrt(3)) for the aggregated encoding
and (3 alpha, Delta) for the raw3p encoding, P = alpha_s N.  Leading order:

    SNR^2 = m^4 / [ Delta^2 (m^2 + Delta_s^2 / alpha_s) ]   (N-independent)

The two encodings produce the IDENTICAL estimator (and identical SNR):
(1/P) sum (xA+xP-xN)/3 == (1/(3P)) sum over the 3P raw samples of y x
(checked numerically in e4_check_numbers.py).
"""
from __future__ import annotations

import csv
import math
import os

from scipy.special import erf


def norm_cdf(x):
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def mean_snr2(alpha_s, Delta_s, N, m=1.0, Delta=None):
    P = alpha_s * N
    var = (m ** 2 * Delta ** 2) / N ** 2
    var += (Delta_s ** 2 * m ** 2) / (N ** 2 * P)
    var += (Delta_s ** 2 * Delta ** 2) / (N * P)
    return (m ** 4 / N ** 2) / var


def main():
    ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    out_dir = os.path.join(ROOT, "data", "processed", "E4_supervised_baseline",
                           "2026-11-18_main")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for alpha in (0.3, 1.2):
        for Delta in (0.3, 0.6):
            row = dict(alpha=alpha, Delta=Delta,
                       oracle_orig=norm_cdf(1.0 / Delta),
                       oracle_aggtest=norm_cdf(math.sqrt(3.0) / Delta))
            for enc, (alpha_s, Delta_s) in (
                    ("aggregated", (alpha, Delta / math.sqrt(3.0))),
                    ("raw3p", (3.0 * alpha, Delta))):
                for N in (100, 200, 500):
                    snr2 = mean_snr2(alpha_s, Delta_s, N, 1.0, Delta)
                    row[f"mean_{enc}_N{N}"] = norm_cdf(math.sqrt(snr2))
            rows.append(row)
    path = os.path.join(out_dir, "analytic_references.csv")
    with open(path, "w", newline="") as fh:
        dw = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        dw.writeheader()
        dw.writerows(rows)
    print(f"[e4_mean_classifier] wrote {path}")
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
