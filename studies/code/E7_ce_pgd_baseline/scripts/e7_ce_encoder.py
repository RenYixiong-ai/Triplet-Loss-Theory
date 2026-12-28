#!/usr/bin/env python3
"""Train the image encoder end-to-end with cross-entropy (R1-m14).

This baseline uses the same
784-256-64 encoder, data, normalization, optimizer and 50-epoch budget as the
triplet-loss image experiments, but with a ten-class cross-entropy objective.
Ten independent repeats are trained for MNIST and FashionMNIST.

Usage:
    python scripts/e7_ce_encoder.py [--config config/ce_encoder.json]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
PR_ROOT = HERE.parents[3]
REPO_ROOT = HERE.parents[4]


def derive_seed(seed_base: str, dataset: str, repeat: int) -> int:
    key = f"{seed_base}|ce|dataset={dataset}|repeat={repeat}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16) % (2 ** 31)


def read_idx3(path: Path) -> np.ndarray:
    with path.open("rb") as fh:
        magic = int.from_bytes(fh.read(4), "big")
        assert magic == 2051, f"bad magic {magic} in {path}"
        n = int.from_bytes(fh.read(4), "big")
        rows = int.from_bytes(fh.read(4), "big")
        cols = int.from_bytes(fh.read(4), "big")
        buf = np.frombuffer(fh.read(), dtype=np.uint8)
    return buf.reshape(n, rows, cols)


def read_idx1(path: Path) -> np.ndarray:
    with path.open("rb") as fh:
        magic = int.from_bytes(fh.read(4), "big")
        assert magic == 2049, f"bad magic {magic} in {path}"
        n = int.from_bytes(fh.read(4), "big")
        buf = np.frombuffer(fh.read(), dtype=np.uint8)
    return buf.astype(np.int64)


def load_dataset(root: Path, dataset: str):
    base = root / dataset / "raw"
    train_x = read_idx3(base / "train-images-idx3-ubyte")
    train_y = read_idx1(base / "train-labels-idx1-ubyte")
    test_x = read_idx3(base / "t10k-images-idx3-ubyte")
    test_y = read_idx1(base / "t10k-labels-idx1-ubyte")
    train_x = (train_x.astype(np.float32) / 255.0).reshape(len(train_x), -1)
    test_x = (test_x.astype(np.float32) / 255.0).reshape(len(test_x), -1)
    return (
        torch.from_numpy(train_x), torch.from_numpy(train_y),
        torch.from_numpy(test_x), torch.from_numpy(test_y),
    )


class Encoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, emb_dim: int, eps: float):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, emb_dim, bias=True)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        h = F.relu(self.fc1(x))
        z = self.fc2(h)
        return F.normalize(z, p=2, dim=1, eps=self.eps)


class LinearClassifier(nn.Module):
    def __init__(self, emb_dim: int = 64, num_classes: int = 10):
        super().__init__()
        self.fc = nn.Linear(emb_dim, num_classes, bias=True)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(z)


@torch.no_grad()
def test_accuracy(encoder: Encoder, clf: LinearClassifier,
                  test_x: torch.Tensor, test_y: torch.Tensor,
                  device: torch.device) -> float:
    encoder.eval()
    clf.eval()
    correct = 0
    total = 0
    for i in range(0, len(test_x), 512):
        xb = test_x[i:i + 512].to(device)
        yb = test_y[i:i + 512].to(device)
        correct += int((clf(encoder(xb)).argmax(dim=1) == yb).sum().item())
        total += xb.size(0)
    return correct / total


def train_one(train_x: torch.Tensor, train_y: torch.Tensor,
              test_x: torch.Tensor, test_y: torch.Tensor,
              cfg: dict, seed: int, device: torch.device) -> float:
    torch.manual_seed(seed)
    m = cfg["model"]
    tr = cfg["training"]
    encoder = Encoder(m["input_dim"], m["hidden_dim"], m["embedding_dim"],
                      m["normalize_eps"]).to(device)
    clf = LinearClassifier(m["embedding_dim"], 10).to(device)
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(clf.parameters()),
        lr=tr["lr"], weight_decay=tr["weight_decay"])
    n = len(train_x)
    for _epoch in range(tr["epochs"]):
        encoder.train()
        clf.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, tr["batch_size"]):
            idx = perm[i:i + tr["batch_size"]]
            xb = train_x[idx].to(device)
            yb = train_y[idx].to(device)
            logits = clf(encoder(xb))
            loss = F.cross_entropy(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return test_accuracy(encoder, clf, test_x, test_y, device)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path,
                    default=PKG / "config/ce_encoder.json")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    data_root = REPO_ROOT / cfg["datasets_root"]
    out_dir = PR_ROOT / cfg["output"]["data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    t0 = time.time()
    for dataset in cfg["datasets"]:
        train_x, train_y, test_x, test_y = load_dataset(data_root, dataset)
        train_x = train_x.to(device)
        train_y = train_y.to(device)
        for repeat in cfg["repeats"]:
            seed = derive_seed(cfg["seed_base"], dataset, repeat)
            start = time.time()
            acc = train_one(train_x, train_y, test_x, test_y,
                            cfg, seed, device)
            elapsed = time.time() - start
            rows.append({
                "dataset": dataset,
                "repeat": repeat,
                "seed": seed,
                "acc_clean": acc,
                "elapsed_s": round(elapsed, 2),
            })
            print(f"{dataset} repeat={repeat} acc={acc:.6f} "
                  f"({elapsed:.1f}s)", flush=True)
    with (out_dir / "ce_baseline_runs.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for dataset in cfg["datasets"]:
        vals = np.array([r["acc_clean"] for r in rows
                         if r["dataset"] == dataset], dtype=float)
        summary.append({
            "dataset": dataset,
            "mean_acc": float(vals.mean()),
            "sd_acc": float(vals.std(ddof=1)),
            "n": int(len(vals)),
        })
    with (out_dir / "ce_baseline_summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    meta = {
        "task": cfg["task"],
        "config": cfg,
        "device": str(device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "elapsed_s": round(time.time() - t0, 1),
        "outputs": ["ce_baseline_runs.csv", "ce_baseline_summary.csv"],
    }
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("saved", out_dir)


if __name__ == "__main__":
    sys.exit(main())
