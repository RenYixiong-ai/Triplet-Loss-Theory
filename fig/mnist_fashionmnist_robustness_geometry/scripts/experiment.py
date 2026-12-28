#!/usr/bin/env python3
"""Core experiment routines for MNIST / FashionMNIST triplet-loss geometry.

Self-contained implementation of data loading, the multi-layer encoder, the
frozen linear classifier, the squared-distance smooth-hinge triplet loss, the
three test conditions (Clean / Gaussian / FGSM) and the category-moment
distance estimators defined in PLAN.md (and AGENTS.md).

Model (PLAN.md Sec. 4.2):
    x in [0,1]^(784)
    flatten -> Linear(784,256,bias=True) -> ReLU
             -> Linear(256,64,bias=True) -> L2-normalize (eps=1e-12)
    z = f_theta(x) in R^64

Loss (PLAN.md Sec. 5.1):
    d_plus  = ||f(x_a)-f(x_p)||^2
    d_minus = ||f(x_a)-f(x_n)||^2
    g       = d_plus - d_minus + d_F
    L       = mean[ tau * softplus(g / tau) ],  tau = 0.25

This is the *new* predetermined smooth loss; it differs from the legacy
hard ReLU hinge used by the old image experiments, and from the un-squared
distance triplet API.  Distances are always measured in the final 64-dim
L2-normalized embedding and grouped by TRUE labels (equal weight over the 10
classes for D_+^2 and over the 45 unordered class pairs for D_-^2), excluding
self-pairs, with float64 accumulation (PLAN.md Sec. 7).

FGSM uses the true-label cross-entropy of the frozen classifier, single-step,
untargeted, no random start, with full backpropagation to the input through the
whole path (flatten/encoder/normalization/classifier) (PLAN.md Sec. 6.3).

Author: mnist_fashionmnist_robustness_geometry task.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DATASETS_DIR = os.path.join(ROOT, "data", "datasets")
RUNS_DIR = os.path.join(ROOT, "data", "runs")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

with open(os.path.join(ROOT, "config", "config.json")) as _fh:
    CFG = json.load(_fh)

SEED_BASE = CFG["seed_base"]
MARGIN_GRID = [float(v) for v in CFG["margin_grid"]]
REPEATS = [int(v) for v in CFG["repeats"]]
SIGMA = float(CFG["sigma_image"])
EPS = float(CFG["eps_image"])
K_GAUSSIAN = int(CFG["K_gaussian"])
TAU = float(CFG["loss"]["tau"])

M = CFG["model"]
TR = CFG["training"]
CL = CFG["classifier"]


def derive_seed(kind: str, dataset: str, repeat: int) -> int:
    s = SEED_BASE + "|" + kind + "|dataset=" + dataset + "|repeat=" + repr(repeat)
    return int(hashlib.sha256(s.encode()).hexdigest()[:16], 16) % (2 ** 31)


# ---------------------------------------------------------------------------
# Data loading (IDX ubyte files; read-only, no torchvision download/cache)
# ---------------------------------------------------------------------------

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


def load_dataset(dataset: str):
    """Return (train_x, train_y, test_x, test_y) as float32 [0,1] / int64."""
    base = os.path.join(DATASETS_DIR, dataset, "raw")
    train_x = _read_idx3(os.path.join(base, "train-images-idx3-ubyte"))
    train_y = _read_idx1(os.path.join(base, "train-labels-idx1-ubyte"))
    test_x = _read_idx3(os.path.join(base, "t10k-images-idx3-ubyte"))
    test_y = _read_idx1(os.path.join(base, "t10k-labels-idx1-ubyte"))
    # pixels -> float32 [0,1]; no mean/std normalization (PLAN.md Sec. 4.1)
    train_x = (train_x.astype(np.float32) / 255.0).reshape(len(train_x), -1)
    test_x = (test_x.astype(np.float32) / 255.0).reshape(len(test_x), -1)
    return (
        torch.from_numpy(train_x), torch.from_numpy(train_y),
        torch.from_numpy(test_x), torch.from_numpy(test_y),
    )


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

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


def triplet_loss(z_a, z_p, z_n, dF, tau=TAU):
    d_plus = (z_a - z_p).pow(2).sum(dim=1)
    d_minus = (z_a - z_n).pow(2).sum(dim=1)
    g = d_plus - d_minus + dF
    return (tau * F.softplus(g / tau)).mean()


# ---------------------------------------------------------------------------
# Triplet sampling (numpy RNG, deterministic per dataset/repeat, shared across
# margins so the same anchor/positive/negative sequence is reused)
# ---------------------------------------------------------------------------

def build_class_indices(labels_np: np.ndarray):
    return {c: np.where(labels_np == c)[0] for c in range(10)}


def sample_positive(anchor_idx, anc_labels, class_indices, rng):
    B = len(anchor_idx)
    pos = np.empty(B, dtype=np.int64)
    for c in range(10):
        m = anc_labels == c
        if not m.any():
            continue
        cls_idx = class_indices[c]
        n_c = len(cls_idx)
        anchor_pos = np.searchsorted(cls_idx, anchor_idx[m])
        k = rng.integers(0, n_c - 1, size=int(m.sum()))
        k = k + (k >= anchor_pos).astype(np.int64)
        pos[m] = cls_idx[k]
    return pos


def sample_negative(anc_labels, class_indices, rng):
    B = len(anc_labels)
    neg = np.empty(B, dtype=np.int64)
    off = rng.integers(1, 10, size=B)  # uniform class offset 1..9 (the other 9 classes)
    neg_cls = (anc_labels + off) % 10
    for c in range(10):
        m = neg_cls == c
        if not m.any():
            continue
        cls_idx = class_indices[c]
        neg[m] = cls_idx[rng.integers(0, len(cls_idx), size=int(m.sum()))]
    return neg


# ---------------------------------------------------------------------------
# Encoder training (float32, Adam, no warm start across margins)
# ---------------------------------------------------------------------------

def train_encoder(images, labels_np, dF, device, init_seed, data_seed, epochs=None):
    if epochs is None:
        epochs = TR["epochs"]
    torch.manual_seed(init_seed)
    model = Encoder(M["input_dim"], M["hidden_dim"], M["embedding_dim"], M["normalize_eps"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=TR["lr"], weight_decay=TR["weight_decay"])
    rng = np.random.default_rng(data_seed)
    class_indices = build_class_indices(labels_np)
    n = len(images)
    bs = TR["batch_size"]
    traj = []
    for epoch in range(epochs):
        model.train()
        perm = rng.permutation(n)
        epoch_loss = 0.0
        nb = 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            anc_labels = labels_np[idx]
            pos_idx = sample_positive(idx, anc_labels, class_indices, rng)
            neg_idx = sample_negative(anc_labels, class_indices, rng)
            xa = images[idx].to(device)
            xp = images[pos_idx].to(device)
            xn = images[neg_idx].to(device)
            za = model(xa)
            zp = model(xp)
            zn = model(xn)
            loss = triplet_loss(za, zp, zn, dF)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(idx)
            nb += len(idx)
        traj.append(epoch_loss / nb)
    model.eval()
    return model, traj


# ---------------------------------------------------------------------------
# Frozen classifier fitting (clean train embeddings, float32, 100 epochs)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_embeddings(encoder, images, device, batch_size=512):
    encoder.eval()
    outs = []
    for i in range(0, len(images), batch_size):
        xb = images[i:i + batch_size].to(device)
        outs.append(encoder(xb).cpu())
    return torch.cat(outs, dim=0)


def fit_classifier(encoder, train_z, train_y, device, cls_seed):
    torch.manual_seed(cls_seed)
    clf = LinearClassifier(CL["input_dim"], CL["num_classes"]).to(device)
    optimizer = torch.optim.Adam(clf.parameters(), lr=CL["lr"], weight_decay=CL["weight_decay"])
    n = len(train_z)
    bs = CL["batch_size"]
    Z = train_z.to(device)
    Y = train_y.to(device)
    for _epoch in range(CL["epochs"]):
        clf.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            logits = clf(Z[idx])
            loss = F.cross_entropy(logits, Y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    clf.eval()
    return clf


# ---------------------------------------------------------------------------
# Distance estimators (category moments, float64, full test set)
# ---------------------------------------------------------------------------

def distance_moments(Z, labels, n_classes=10):
    Z = Z.double()
    labels_np = labels.numpy() if not isinstance(labels, np.ndarray) else labels
    T = []
    S = []
    n = []
    within = np.zeros(n_classes)
    for c in range(n_classes):
        mask = labels_np == c
        Zc = Z[mask]
        nk = int(mask.sum())
        assert nk >= 2, f"class {c} has <2 samples"
        Tk = Zc.sum(dim=0)
        Sk = float((Zc * Zc).sum())
        T.append(Tk)
        S.append(Sk)
        n.append(nk)
        within[c] = 2.0 * (nk * Sk - float((Tk * Tk).sum())) / (nk * (nk - 1))
    D_plus2 = float(np.mean(within))
    between = []
    for k in range(n_classes):
        for l in range(k + 1, n_classes):
            val = S[k] / n[k] + S[l] / n[l] - 2.0 * float(torch.dot(T[k], T[l])) / (n[k] * n[l])
            between.append(val)
    D_minus2 = float(np.mean(between))
    return D_plus2, D_minus2


def accuracy(logits, labels):
    return float((logits.argmax(dim=1) == labels).float().mean().item())


# ---------------------------------------------------------------------------
# FGSM attack (full backprop to input)
# ---------------------------------------------------------------------------

def fgsm_attack(encoder, clf, images, labels, device, eps=EPS, batch_size=512):
    encoder.eval()
    clf.eval()
    n = len(images)
    x_adv = torch.empty_like(images)
    zero_grad = 0
    total = 0
    for i in range(0, n, batch_size):
        xb = images[i:i + batch_size].to(device).clone().requires_grad_(True)
        yb = labels[i:i + batch_size].to(device)
        logits = clf(encoder(xb))
        loss = F.cross_entropy(logits, yb)
        grad = torch.autograd.grad(loss, xb)[0]
        gnorm = grad.view(grad.size(0), -1).abs().max(dim=1).values
        zero_grad += int((gnorm <= 1e-12).sum().item())
        total += xb.size(0)
        x_adv[i:i + batch_size] = torch.clamp(xb.detach() + eps * grad.sign(), 0.0, 1.0).cpu()
    return x_adv, zero_grad / max(1, total)


# ---------------------------------------------------------------------------
# Evaluation of one condition
# ---------------------------------------------------------------------------

@torch.no_grad()
def _forward(encoder, clf, images, device, batch_size=512):
    encoder.eval()
    clf.eval()
    Zs, Ls = [], []
    for i in range(0, len(images), batch_size):
        xb = images[i:i + batch_size].to(device)
        zb = encoder(xb)
        lb = clf(zb)
        Zs.append(zb.cpu())
        Ls.append(lb.cpu())
    return torch.cat(Zs, dim=0), torch.cat(Ls, dim=0)


def evaluate_clean(encoder, clf, test_x, test_y, device):
    Z, L = _forward(encoder, clf, test_x, device)
    acc = accuracy(L, test_y)
    Dp2, Dm2 = distance_moments(Z, test_y)
    return {"Acc": acc, "Dminus2": Dm2, "Dplus2": Dp2}


def evaluate_gaussian(encoder, clf, test_x, test_y, noise, device):
    """noise: (K, N, 784) float32 precomputed; average K realisations."""
    K = noise.shape[0]
    accs, dm2s, dp2s = [], [], []
    linf_list, l2_list, clip_list = [], [], []
    for k in range(K):
        delta = SIGMA * noise[k]
        xg = torch.clamp(test_x + delta, 0.0, 1.0)
        Z, L = _forward(encoder, clf, xg, device)
        accs.append(accuracy(L, test_y))
        dp2, dm2 = distance_moments(Z, test_y)
        dp2s.append(dp2)
        dm2s.append(dm2)
        # perturbation norm diagnostics (float64)
        d = (xg - test_x).double()
        linf_list.append(float(d.abs().max()))
        l2_list.append(float((d * d).sum(dim=1).sqrt().mean()))
        clip_list.append(float(((xg <= 0.0) | (xg >= 1.0)).float().mean()))
    return {
        "Acc": float(np.mean(accs)),
        "Dminus2": float(np.mean(dm2s)),
        "Dplus2": float(np.mean(dp2s)),
        "per_Acc": accs, "per_Dminus2": dm2s, "per_Dplus2": dp2s,
        "gauss_linf": float(np.mean(linf_list)), "gauss_l2": float(np.mean(l2_list)),
        "gauss_clip_frac": float(np.mean(clip_list)),
    }


def evaluate_fgsm(encoder, clf, test_x, test_y, device):
    x_adv, zero_grad_frac = fgsm_attack(encoder, clf, test_x, test_y, device)
    Z, L = _forward(encoder, clf, x_adv, device)
    acc = accuracy(L, test_y)
    Dp2, Dm2 = distance_moments(Z, test_y)
    d = (x_adv - test_x).double()
    linf = float(d.abs().max())
    l2 = float((d * d).sum(dim=1).sqrt().mean())
    clip_frac = float(((x_adv <= 0.0) | (x_adv >= 1.0)).float().mean())
    return {"Acc": acc, "Dminus2": Dm2, "Dplus2": Dp2,
            "fgsm_linf": linf, "fgsm_l2": l2, "fgsm_clip_frac": clip_frac,
            "fgsm_zero_grad_frac": zero_grad_frac}


# ---------------------------------------------------------------------------
# Gaussian noise (shared across margins within a repeat)
# ---------------------------------------------------------------------------

def make_gaussian_noise(dataset, repeat, n_test):
    noises = []
    for k in range(K_GAUSSIAN):
        seed = derive_seed(f"noise_k{k}", dataset, repeat)
        gen = torch.Generator().manual_seed(seed)
        noises.append(torch.randn(n_test, M["input_dim"], generator=gen))
    return torch.stack(noises, dim=0)  # (K, N, 784)


# ---------------------------------------------------------------------------
# Job runner: one (dataset, repeat) trains all margins from the same init/data
# stream (no warm start across margins) and evaluates all three conditions.
# ---------------------------------------------------------------------------

def run_job(dataset, repeat, device, margins=None):
    if margins is None:
        margins = MARGIN_GRID
    train_x, train_y, test_x, test_y = load_dataset(dataset)
    labels_np = train_y.numpy()
    init_seed = derive_seed("init", dataset, repeat)
    data_seed = derive_seed("data", dataset, repeat)
    cls_seed = derive_seed("cls", dataset, repeat)

    noise = make_gaussian_noise(dataset, repeat, len(test_x))

    n_margin = len(margins)
    result = {
        "dataset": dataset, "repeat": repeat,
        "dF": np.array(margins),
        "init_seed": init_seed, "data_seed": data_seed, "cls_seed": cls_seed,
    }
    cols = {}
    per_noise = {}
    enc_w = {}
    clf_w = {}
    train_loss = np.zeros((n_margin, TR["epochs"]))
    for j, dF in enumerate(margins):
        t0 = time.time()
        model, traj = train_encoder(train_x, labels_np, dF, device, init_seed, data_seed)
        train_loss[j] = np.array(traj)
        train_z = compute_embeddings(model, train_x, device)
        clf = fit_classifier(model, train_z, train_y, device, cls_seed)

        ev_clean = evaluate_clean(model, clf, test_x, test_y, device)
        ev_gauss = evaluate_gaussian(model, clf, test_x, test_y, noise, device)
        ev_fgsm = evaluate_fgsm(model, clf, test_x, test_y, device)

        for cond, ev in (("clean", ev_clean), ("gaussian", ev_gauss), ("fgsm", ev_fgsm)):
            for obs in ("Acc", "Dminus2", "Dplus2"):
                cols.setdefault(f"{obs}_{cond}", np.zeros(n_margin))[j] = ev[obs]
        for obs in ("per_Acc", "per_Dminus2", "per_Dplus2"):
            per_noise.setdefault(obs, np.zeros((n_margin, K_GAUSSIAN)))[j] = ev_gauss[obs]
        for key in ("gauss_linf", "gauss_l2", "gauss_clip_frac",
                    "fgsm_linf", "fgsm_l2", "fgsm_clip_frac", "fgsm_zero_grad_frac"):
            cols.setdefault(key, np.zeros(n_margin))[j] = ev_gauss.get(key, ev_fgsm.get(key))
        cols.setdefault("train_loss_final", np.zeros(n_margin))[j] = traj[-1]

        # capture weights (float32)
        sd = model.state_dict()
        enc_w.setdefault("fc1_w", np.zeros((n_margin, M["hidden_dim"], M["input_dim"])))[j] = sd["fc1.weight"].cpu().numpy()
        enc_w.setdefault("fc1_b", np.zeros((n_margin, M["hidden_dim"])))[j] = sd["fc1.bias"].cpu().numpy()
        enc_w.setdefault("fc2_w", np.zeros((n_margin, M["embedding_dim"], M["hidden_dim"])))[j] = sd["fc2.weight"].cpu().numpy()
        enc_w.setdefault("fc2_b", np.zeros((n_margin, M["embedding_dim"])))[j] = sd["fc2.bias"].cpu().numpy()
        csd = clf.state_dict()
        clf_w.setdefault("clf_w", np.zeros((n_margin, CL["num_classes"], CL["input_dim"])))[j] = csd["fc.weight"].cpu().numpy()
        clf_w.setdefault("clf_b", np.zeros((n_margin, CL["num_classes"])))[j] = csd["fc.bias"].cpu().numpy()

        print(f"[{dataset} r{repeat}] dF={dF:g} cleanAcc={ev_clean['Acc']:.4f} "
              f"gaussAcc={ev_gauss['Acc']:.4f} fgsmAcc={ev_fgsm['Acc']:.4f} "
              f"({time.time()-t0:.1f}s)", flush=True)

    result.update(cols)
    result.update(per_noise)
    result.update(enc_w)
    result.update(clf_w)
    result["train_loss"] = train_loss
    result["data_hashes"] = json.dumps(_data_hashes(dataset))
    return result


def _data_hashes(dataset):
    base = os.path.join(DATASETS_DIR, dataset, "raw")
    h = {}
    for fn in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
               "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"):
        p = os.path.join(base, fn)
        h[fn] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return h


def save_job(res, path):
    np.savez_compressed(path, **res)


def job_path(dataset, repeat):
    return os.path.join(RUNS_DIR, f"{dataset}_r{repeat}.npz")


if __name__ == "__main__":
    print("experiment.py: import me (see run_experiment.py)")
