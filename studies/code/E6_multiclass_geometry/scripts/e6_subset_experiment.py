#!/usr/bin/env python3
"""E6 — K-class subset experiment for the multiclass distance bound b_K = 2K/(K-1).

Adapted (K-generalised) from the original image experiment:
    fig/mnist_fashionmnist_robustness_geometry/scripts/experiment.py   (read-only reference)

Protocol changes relative to the original K=10 run (all pre-registered in
code/E6_multiclass_geometry/config/config.json and README.md):
  * class subsets, labels remapped to 0..K-1;
  * negative sampling over the other K-1 classes;
  * linear classifier / distance moments for K classes;
  * fixed total number of optimiser updates (target_steps = 11750) instead of
    fixed epochs, so all K see the same number of gradient steps;
  * extra geometry diagnostics: class centres, Gram matrix, min inter-class
    distance, zero-mean quantity, hinge-active fraction, confusion matrix.

Run one job = one (subset, repeat): trains all margins from the same init/data
seed pair and evaluates clean / Gaussian / FGSM conditions plus diagnostics.

Usage:
    python scripts/e6_subset_experiment.py --stage smoke   # H subsets, repeat 0
    python scripts/e6_subset_experiment.py --stage main --workers 4
    python scripts/e6_subset_experiment.py --subset K5_H --repeat 0 --margins 0 2.5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)                      # code/E6_multiclass_geometry
PR_ROOT = os.path.abspath(os.path.join(PKG, "..", ".."))   # studies
REPO_ROOT = os.path.abspath(os.path.join(PR_ROOT, ".."))  # repository root

with open(os.path.join(PKG, "config", "config.json")) as _fh:
    CFG = json.load(_fh)

SEED_BASE = CFG["seed_base"]
TAU = float(CFG["loss"]["tau"])
M = CFG["model"]
TR = CFG["training"]
CL = CFG["classifier"]
SIGMA = float(CFG["perturbation"]["gaussian"]["sigma_image"])
K_GAUSS = int(CFG["perturbation"]["gaussian"]["K"])
EPS = float(CFG["perturbation"]["fgsm"]["eps_image"])
DATASETS_DIR = os.path.join(REPO_ROOT, CFG["datasets_root"])

DATA_ROOT = os.environ.get("E6_DATA_ROOT") or os.path.join(PR_ROOT, "data", "processed", "E6_multiclass_geometry")
FIG_ROOT = os.path.join(PR_ROOT, "figure", "E6_multiclass_geometry")


# ---------------------------------------------------------------------------
# Seeds / config helpers
# ---------------------------------------------------------------------------

def derive_seed(kind: str, subset_id: str, repeat: int) -> int:
    s = SEED_BASE + "|" + kind + "|subset=" + subset_id + "|repeat=" + repr(int(repeat))
    return int(hashlib.sha256(s.encode()).hexdigest()[:16], 16) % (2 ** 31)


def K_of_subset(subset_id: str) -> int:
    return int(subset_id[1:].split("_")[0])


def margins_for(subset_id: str):
    K = K_of_subset(subset_id)
    base = [float(v) for v in CFG["margin_base"]]
    refine = [float(v) for v in CFG["margin_refine"].get(f"K{K}", [])]
    grid = sorted(set(base + refine))
    return grid


def bK_of(K: int) -> float:
    return 2.0 * K / (K - 1)


# ---------------------------------------------------------------------------
# Data loading (IDX files, read-only from the original task's dataset folder)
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


def load_dataset_raw(dataset: str):
    base = os.path.join(DATASETS_DIR, dataset, "raw")
    train_x = _read_idx3(os.path.join(base, "train-images-idx3-ubyte"))
    train_y = _read_idx1(os.path.join(base, "train-labels-idx1-ubyte"))
    test_x = _read_idx3(os.path.join(base, "t10k-images-idx3-ubyte"))
    test_y = _read_idx1(os.path.join(base, "t10k-labels-idx1-ubyte"))
    train_x = (train_x.astype(np.float32) / 255.0).reshape(len(train_x), -1)
    test_x = (test_x.astype(np.float32) / 255.0).reshape(len(test_x), -1)
    return (
        torch.from_numpy(train_x), torch.from_numpy(train_y),
        torch.from_numpy(test_x), torch.from_numpy(test_y),
    )


def subset_data(dataset: str, classes):
    tr_x, tr_y, te_x, te_y = load_dataset_raw(dataset)
    classes = list(classes)
    remap = {c: i for i, c in enumerate(classes)}
    tr_mask = np.isin(tr_y.numpy(), classes)
    te_mask = np.isin(te_y.numpy(), classes)
    tr_y2 = np.vectorize(remap.get)(tr_y.numpy()[tr_mask])
    te_y2 = np.vectorize(remap.get)(te_y.numpy()[te_mask])
    return (
        tr_x[tr_mask], torch.from_numpy(tr_y2.astype(np.int64)),
        te_x[te_mask], torch.from_numpy(te_y2.astype(np.int64)),
    )


# ---------------------------------------------------------------------------
# Models / loss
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
        return F.normalize(z, p=2, dim=1, eps=self.eps)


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
# Triplet sampling (K-generalised)
# ---------------------------------------------------------------------------

def build_class_indices(labels_np: np.ndarray, K: int):
    return {c: np.where(labels_np == c)[0] for c in range(K)}


def sample_positive(anchor_idx, anc_labels, class_indices, rng, K):
    B = len(anchor_idx)
    pos = np.empty(B, dtype=np.int64)
    for c in range(K):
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


def sample_negative(anc_labels, class_indices, rng, K):
    B = len(anc_labels)
    neg = np.empty(B, dtype=np.int64)
    if K == 2:
        neg_cls = 1 - anc_labels
    else:
        off = rng.integers(1, K, size=B)
        neg_cls = (anc_labels + off) % K
    for c in range(K):
        m = neg_cls == c
        if not m.any():
            continue
        cls_idx = class_indices[c]
        neg[m] = cls_idx[rng.integers(0, len(cls_idx), size=int(m.sum()))]
    return neg


# ---------------------------------------------------------------------------
# Training with a fixed total number of optimiser updates
# ---------------------------------------------------------------------------

def train_encoder(images, labels_np, dF, device, init_seed, data_seed, K, target_steps=None):
    if target_steps is None:
        target_steps = int(TR["target_steps"])
    torch.manual_seed(init_seed)
    model = Encoder(M["input_dim"], M["hidden_dim"], M["embedding_dim"], M["normalize_eps"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=TR["lr"], weight_decay=TR["weight_decay"])
    rng = np.random.default_rng(data_seed)
    class_indices = build_class_indices(labels_np, K)
    n = len(images)
    bs = TR["batch_size"]
    # keep the training images resident on the device: saves three host->device
    # copies per step (semantics unchanged; no model/optimizer change)
    images_dev = images.to(device)
    steps_per_epoch = int(np.ceil(n / bs))
    epochs = int(np.ceil(target_steps / steps_per_epoch))
    traj = []
    steps = 0
    for epoch in range(epochs):
        model.train()
        perm = rng.permutation(n)
        epoch_loss = 0.0
        nb = 0
        for i in range(0, n, bs):
            if steps >= target_steps:
                break
            idx = perm[i:i + bs]
            anc_labels = labels_np[idx]
            pos_idx = sample_positive(idx, anc_labels, class_indices, rng, K)
            neg_idx = sample_negative(anc_labels, class_indices, rng, K)
            bi = torch.as_tensor(idx, device=device)
            bp = torch.as_tensor(pos_idx, device=device)
            bn = torch.as_tensor(neg_idx, device=device)
            # single fused forward pass over the concatenated (anchor, positive,
            # negative) batch; mathematically identical, 3x fewer kernel launches
            zcat = model(torch.cat([images_dev[bi], images_dev[bp], images_dev[bn]], dim=0))
            za, zp, zn = zcat.split(len(idx))
            loss = triplet_loss(za, zp, zn, dF)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(idx)
            nb += len(idx)
            steps += 1
        if nb:
            traj.append(epoch_loss / nb)
        if steps >= target_steps:
            break
    model.eval()
    return model, traj, steps, epochs


# ---------------------------------------------------------------------------
# Embeddings / classifier
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_embeddings(encoder, images, device, batch_size=512):
    encoder.eval()
    outs = []
    for i in range(0, len(images), batch_size):
        outs.append(encoder(images[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


def fit_classifier(encoder, train_z, train_y, device, cls_seed, K):
    torch.manual_seed(cls_seed)
    clf = LinearClassifier(CL["input_dim"], K).to(device)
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
            loss = F.cross_entropy(clf(Z[idx]), Y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    clf.eval()
    return clf


# ---------------------------------------------------------------------------
# Distance moments + geometry diagnostics
# ---------------------------------------------------------------------------

def distance_moments(Z, labels, K):
    Z = Z.double()
    labels_np = labels.numpy() if not isinstance(labels, np.ndarray) else labels
    T, S, n, within, centers = [], [], [], np.zeros(K), []
    for c in range(K):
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
        centers.append(Tk / nk)
    centers = torch.stack(centers)                     # (K, d)
    D_plus2 = float(np.mean(within))
    between = []
    G = centers @ centers.t()
    Mmat = torch.zeros(K, K, dtype=torch.float64)
    for k in range(K):
        for l in range(k + 1, K):
            val = S[k] / n[k] + S[l] / n[l] - 2.0 * float(torch.dot(T[k], T[l])) / (n[k] * n[l])
            between.append(val)
            Mmat[k, l] = Mmat[l, k] = val
    D_minus2 = float(np.mean(between))
    mu = centers.mean(dim=0)
    mu2 = float((mu * mu).sum())
    off = Mmat[~torch.eye(K, dtype=torch.bool)]
    mmin = float(off.min()) if K > 1 else float("nan")
    gram_eigs = torch.linalg.eigvalsh(G).numpy()
    return {
        "Dplus2": D_plus2, "Dminus2": D_minus2,
        "within": within, "centers": centers.numpy(),
        "Gram": G.numpy(), "Mmat": Mmat.numpy(), "mu2": mu2, "mmin": mmin,
        "gram_eigs": gram_eigs,
    }


def hinge_active_fraction(Z, labels, dF, seed, n_triplets=None):
    if n_triplets is None:
        n_triplets = int(CFG["diagnostics"]["hinge_triplets"])
    labels_np = labels.numpy() if not isinstance(labels, np.ndarray) else labels
    K = int(labels_np.max()) + 1
    rng = np.random.default_rng(seed)
    n = len(Z)
    # sample anchors uniformly, positive same class, negative other class
    a = rng.integers(0, n, size=n_triplets)
    y = labels_np[a]
    p = np.empty(n_triplets, dtype=np.int64)
    neg = np.empty(n_triplets, dtype=np.int64)
    class_idx = {c: np.where(labels_np == c)[0] for c in range(K)}
    for c in range(K):
        m = y == c
        if not m.any():
            continue
        ci = class_idx[c]
        pos_local = np.searchsorted(ci, a[m])
        k = rng.integers(0, len(ci) - 1, size=int(m.sum()))
        k = k + (k >= pos_local).astype(np.int64)
        p[m] = ci[k]
        other = (np.arange(K) != c)
        neg_cls = rng.choice(np.where(other)[0], size=int(m.sum()))
        neg[m] = [class_idx[cc][rng.integers(0, len(class_idx[cc]))] for cc in neg_cls]
    Zt = Z.double()
    d_plus = ((Zt[torch.from_numpy(a)] - Zt[torch.from_numpy(p)]) ** 2).sum(dim=1).numpy()
    d_minus = ((Zt[torch.from_numpy(a)] - Zt[torch.from_numpy(neg)]) ** 2).sum(dim=1).numpy()
    g = d_plus - d_minus + dF
    return float((g > 0).mean()), float(g.mean())


# ---------------------------------------------------------------------------
# FGSM / evaluation
# ---------------------------------------------------------------------------

def fgsm_attack(encoder, clf, images, labels, device, eps=EPS, batch_size=512):
    encoder.eval()
    clf.eval()
    x_adv = torch.empty_like(images)
    zero_grad = 0
    total = 0
    for i in range(0, len(images), batch_size):
        xb = images[i:i + batch_size].to(device).clone().requires_grad_(True)
        yb = labels[i:i + batch_size].to(device)
        loss = F.cross_entropy(clf(encoder(xb)), yb)
        grad = torch.autograd.grad(loss, xb)[0]
        gnorm = grad.view(grad.size(0), -1).abs().max(dim=1).values
        zero_grad += int((gnorm <= 1e-12).sum().item())
        total += xb.size(0)
        x_adv[i:i + batch_size] = torch.clamp(xb.detach() + eps * grad.sign(), 0.0, 1.0).cpu()
    return x_adv, zero_grad / max(1, total)


@torch.no_grad()
def _forward(encoder, clf, images, device, batch_size=512):
    encoder.eval()
    clf.eval()
    Zs, Ls = [], []
    for i in range(0, len(images), batch_size):
        xb = images[i:i + batch_size].to(device)
        zb = encoder(xb)
        Zs.append(zb.cpu())
        Ls.append(clf(zb).cpu())
    return torch.cat(Zs, dim=0), torch.cat(Ls, dim=0)


def accuracy(logits, labels):
    return float((logits.argmax(dim=1) == labels).float().mean().item())


def evaluate_condition(encoder, clf, images, labels, device, K):
    Z, L = _forward(encoder, clf, images, device)
    dm = distance_moments(Z, labels, K)
    return {"Acc": accuracy(L, labels), **{k: dm[k] for k in ("Dplus2", "Dminus2")}}, Z, L


def confusion_matrix(L, labels, K):
    pred = L.argmax(dim=1).numpy()
    y = labels.numpy()
    C = np.zeros((K, K), dtype=np.int64)
    for t, p in zip(y, pred):
        C[t, p] += 1
    return C


# ---------------------------------------------------------------------------
# Job runner: one (subset, repeat) trains all margins, evaluates all conditions
# ---------------------------------------------------------------------------

def result_path(subset_id, repeat):
    return os.path.join(DATA_ROOT, CFG.get("run_tag", "run"), f"MNIST_{subset_id}_r{repeat}.npz")


def run_job(dataset, subset_id, repeat, device="cpu", margins=None):
    K = K_of_subset(subset_id)
    subset = CFG["subsets"][dataset][subset_id]
    tr_x, tr_y, te_x, te_y = subset_data(dataset, subset["classes"])
    labels_np = tr_y.numpy()
    init_seed = derive_seed("init", subset_id, repeat)
    data_seed = derive_seed("data", subset_id, repeat)
    cls_seed = derive_seed("cls", subset_id, repeat)
    diag_seed = derive_seed("diag", subset_id, repeat)

    gen = torch.Generator().manual_seed(derive_seed("noise", subset_id, repeat))
    noise = torch.stack([torch.randn(len(te_x), M["input_dim"], generator=gen) for _ in range(K_GAUSS)])

    if margins is None:
        margins = margins_for(subset_id)
    n_margin = len(margins)
    res = {
        "dataset": "MNIST", "subset_id": subset_id, "classes": np.array(subset["classes"]),
        "K": K, "repeat": repeat, "dF": np.array(margins), "bK": bK_of(K),
        "init_seed": init_seed, "data_seed": data_seed, "cls_seed": cls_seed,
        "target_steps": int(TR["target_steps"]),
    }
    cols = {}
    for j, dF in enumerate(margins):
        t0 = time.time()
        model, traj, steps, epochs = train_encoder(tr_x, labels_np, dF, device, init_seed, data_seed, K)
        train_z = compute_embeddings(model, tr_x, device)
        clf = fit_classifier(model, train_z, tr_y, device, cls_seed, K)

        ev_clean, Z_clean, L_clean = evaluate_condition(model, clf, te_x, te_y, device, K)
        # Gaussian: average over K_GAUSS noise realisations
        g_accs, g_dm2, g_dp2 = [], [], []
        for k in range(K_GAUSS):
            xg = torch.clamp(te_x + SIGMA * noise[k], 0.0, 1.0)
            ev, _, _ = evaluate_condition(model, clf, xg, te_y, device, K)
            g_accs.append(ev["Acc"]); g_dm2.append(ev["Dminus2"]); g_dp2.append(ev["Dplus2"])
        ev_gauss = {"Acc": float(np.mean(g_accs)), "Dminus2": float(np.mean(g_dm2)),
                    "Dplus2": float(np.mean(g_dp2)), "per_Acc": g_accs,
                    "per_Dminus2": g_dm2, "per_Dplus2": g_dp2}
        # FGSM
        x_adv, zero_grad_frac = fgsm_attack(model, clf, te_x, te_y, device)
        ev_fgsm, _, _ = evaluate_condition(model, clf, x_adv, te_y, device, K)

        # diagnostics on clean embeddings
        dm = distance_moments(Z_clean, te_y, K)
        haf, haf_mean = hinge_active_fraction(Z_clean, te_y, dF, diag_seed, )
        conf = confusion_matrix(L_clean, te_y, K)
        gram = dm["Gram"]

        for cond, ev in (("clean", ev_clean), ("gaussian", ev_gauss), ("fgsm", ev_fgsm)):
            for obs in ("Acc", "Dminus2", "Dplus2"):
                cols.setdefault(f"{obs}_{cond}", np.zeros(n_margin))[j] = ev[obs]
        cols.setdefault("mu2_clean", np.zeros(n_margin))[j] = dm["mu2"]
        cols.setdefault("mmin_clean", np.zeros(n_margin))[j] = dm["mmin"]
        cols.setdefault("hinge_active_clean", np.zeros(n_margin))[j] = haf
        cols.setdefault("hinge_content_clean", np.zeros(n_margin))[j] = haf_mean
        cols.setdefault("train_loss_final", np.zeros(n_margin))[j] = traj[-1] if traj else np.nan
        cols.setdefault("steps", np.zeros(n_margin))[j] = steps
        cols.setdefault("epochs", np.zeros(n_margin))[j] = epochs
        cols.setdefault("fgsm_zero_grad_frac", np.zeros(n_margin))[j] = zero_grad_frac
        cols.setdefault("confusion_clean", np.zeros((n_margin, K, K), dtype=np.int64))[j] = conf
        cols.setdefault("gram_eigs_clean", np.zeros((n_margin, K)))[j] = dm["gram_eigs"]
        cols.setdefault("centers_clean", np.zeros((n_margin, K, M["embedding_dim"])))[j] = dm["centers"]

        print(f"[{subset_id} r{repeat}] dF={dF:g} clean={ev_clean['Acc']:.4f} "
              f"gauss={ev_gauss['Acc']:.4f} fgsm={ev_fgsm['Acc']:.4f} "
              f"Dm2={ev_clean['Dminus2']:.3f} mu2={dm['mu2']:.3f} mmin={dm['mmin']:.3f} "
              f"haf={haf:.2f} ({time.time()-t0:.1f}s)", flush=True)

    res.update(cols)
    os.makedirs(os.path.dirname(result_path(subset_id, repeat)), exist_ok=True)
    np.savez_compressed(result_path(subset_id, repeat), **res)
    return subset_id, repeat


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _stage_jobs(stage):
    jobs = []
    if stage == "smoke":
        for sid in ("K2_H", "K3_H", "K5_H"):
            jobs.append(("MNIST", sid, 0))
    elif stage == "main":
        for sid in ("K2_E", "K2_H", "K3_E", "K3_H", "K5_E", "K5_H"):
            for r in CFG["seeds"]["primary_repeats"]:
                jobs.append(("MNIST", sid, int(r)))
    else:
        raise ValueError(f"unknown stage {stage}")
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "main"], default=None)
    ap.add_argument("--subset", default=None)
    ap.add_argument("--repeat", type=int, default=None)
    ap.add_argument("--margins", type=float, nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--run-tag", default=None)
    ap.add_argument("--shard", default=None, help="i/n : run jobs[i::n] of the selected stage")
    args = ap.parse_args(argv)

    if args.run_tag:
        os.environ["E6_DATA_ROOT"] = os.path.join(PR_ROOT, "data", "processed", "E6_multiclass_geometry")
        global DATA_ROOT
        DATA_ROOT = os.environ["E6_DATA_ROOT"]
        CFG["run_tag"] = args.run_tag
    torch.set_num_threads(args.threads)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {args.device}", flush=True)
    if args.device == "cuda":
        print(f"[gpu] {torch.cuda.get_device_name(0)}  mem={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB", flush=True)

    if args.subset is not None:
        jobs = [("MNIST", args.subset, args.repeat if args.repeat is not None else 0)]
    else:
        jobs = _stage_jobs(args.stage or "main")
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        jobs = jobs[i::n]
        print(f"[shard] {i}/{n}: {len(jobs)} jobs", flush=True)

    t_start = time.time()
    # Serial execution: CUDA + fork is unsafe, so we run one job at a time.
    for ds, sid, r in jobs:
        t0 = time.time()
        run_job(ds, sid, r, device=args.device, margins=args.margins)
        print(f"[done] {sid} r{r} in {time.time()-t0:.0f}s (elapsed {time.time()-t_start:.0f}s)", flush=True)
    print(f"[finished] {len(jobs)} jobs in {time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
