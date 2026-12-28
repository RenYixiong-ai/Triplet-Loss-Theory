#!/usr/bin/env python3
"""Image core: MNIST/FashionMNIST data, frozen encoder + classifier, geometry.

Reproduces the sibling image task's data loader and model definitions
(784 -> 256 -> 64, ReLU, final L2-normalize, bias=True; 10-class linear readout)
and restores the trained float32 weights from the saved NPZ (stored as float64
containers, restored to float32).

Provenance (read-only source):
  fig/mnist_fashionmnist_robustness_geometry/scripts/experiment.py
    functions: _read_idx3, _read_idx1, load_dataset, Encoder, LinearClassifier,
               distance_moments, make_gaussian_noise, derive_seed
  fig/mnist_fashionmnist_robustness_geometry/data/datasets/{MNIST,FashionMNIST}/raw/
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SEED_BASE = "mnist_fashionmnist_robustness_geometry_v1"


def derive_seed(kind: str, dataset: str, repeat: int) -> int:
    s = SEED_BASE + "|" + kind + "|dataset=" + dataset + "|repeat=" + repr(repeat)
    return int(hashlib.sha256(s.encode()).hexdigest()[:16], 16) % (2 ** 31)


def _read_idx3(path: str) -> np.ndarray:
    with open(path, "rb") as fh:
        magic = int.from_bytes(fh.read(4), "big")
        assert magic == 2051, f"bad magic {magic} in {path}"
        n = int.from_bytes(fh.read(4), "big")
        rows = int.from_bytes(fh.read(4), "big")
        cols = int.from_bytes(fh.read(4), "big")
        buf = np.frombuffer(fh.read(), dtype=np.uint8)
    return buf.reshape(n, rows, cols)


def _read_idx1(path: str) -> np.ndarray:
    with open(path, "rb") as fh:
        magic = int.from_bytes(fh.read(4), "big")
        assert magic == 2049, f"bad magic {magic} in {path}"
        n = int.from_bytes(fh.read(4), "big")
        buf = np.frombuffer(fh.read(), dtype=np.uint8)
    return buf.astype(np.int64)


def load_dataset(datasets_dir, dataset: str):
    base = os.path.join(datasets_dir, dataset, "raw")
    train_x = _read_idx3(os.path.join(base, "train-images-idx3-ubyte"))
    train_y = _read_idx1(os.path.join(base, "train-labels-idx1-ubyte"))
    test_x = _read_idx3(os.path.join(base, "t10k-images-idx3-ubyte"))
    test_y = _read_idx1(os.path.join(base, "t10k-labels-idx1-ubyte"))
    train_x = (train_x.astype(np.float32) / 255.0).reshape(len(train_x), -1)
    test_x = (test_x.astype(np.float32) / 255.0).reshape(len(test_x), -1)
    return (torch.from_numpy(train_x), torch.from_numpy(train_y),
            torch.from_numpy(test_x), torch.from_numpy(test_y))


class Encoder(nn.Module):
    def __init__(self, input_dim=784, hidden_dim=256, emb_dim=64, eps=1e-12):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, emb_dim, bias=True)
        self.eps = eps

    def forward(self, x):
        x = x.view(x.size(0), -1)
        h = F.relu(self.fc1(x))
        z = self.fc2(h)
        z = F.normalize(z, p=2, dim=1, eps=self.eps)
        return z


class LinearClassifier(nn.Module):
    def __init__(self, emb_dim=64, num_classes=10):
        super().__init__()
        self.fc = nn.Linear(emb_dim, num_classes, bias=True)

    def forward(self, z):
        return self.fc(z)


def load_model(runs_dir, dataset, repeat, margin_idx, device):
    """Restore encoder + classifier for one (dataset, repeat, margin) as float32."""
    fn = os.path.join(runs_dir, f"{dataset}_r{repeat}.npz")
    z = np.load(fn, allow_pickle=False)
    enc = Encoder(784, 256, 64, 1e-12).to(device)
    clf = LinearClassifier(64, 10).to(device)
    with torch.no_grad():
        enc.fc1.weight.copy_(torch.from_numpy(z["fc1_w"][margin_idx].astype(np.float32)))
        enc.fc1.bias.copy_(torch.from_numpy(z["fc1_b"][margin_idx].astype(np.float32)))
        enc.fc2.weight.copy_(torch.from_numpy(z["fc2_w"][margin_idx].astype(np.float32)))
        enc.fc2.bias.copy_(torch.from_numpy(z["fc2_b"][margin_idx].astype(np.float32)))
        clf.fc.weight.copy_(torch.from_numpy(z["clf_w"][margin_idx].astype(np.float32)))
        clf.fc.bias.copy_(torch.from_numpy(z["clf_b"][margin_idx].astype(np.float32)))
    enc.eval(); clf.eval()
    return enc, clf


def make_gaussian_noise(dataset, repeat, n_test, K, input_dim=784):
    """Reuses the sibling noise_k seeds so sigma=0.2 reproduces the old point."""
    noises = []
    for k in range(K):
        seed = derive_seed(f"noise_k{k}", dataset, repeat)
        gen = torch.Generator().manual_seed(seed)
        noises.append(torch.randn(n_test, input_dim, generator=gen))
    return torch.stack(noises, dim=0)  # (K, N, 784)


def data_hashes(datasets_dir, dataset):
    base = os.path.join(datasets_dir, dataset, "raw")
    h = {}
    for fn in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
               "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"):
        p = os.path.join(base, fn)
        h[fn] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return h


if __name__ == "__main__":
    print("image_core.py: import me")
