#!/usr/bin/env python3
"""Run the image continuous-attack sweep for one (dataset, repeat, condition).

Condition in {fgsm, pgd, gaussian}; strength grid 0..0.40 step 0.02 (21 points).
Saves one npz per (dataset, repeat, condition, margin) under
data/raw/image/ so PGD can resume at margin granularity.  Atomic save.

For Gaussian the K base noise realisations reuse the sibling noise_k seeds so
the sigma=0.2 point reproduces the old experiment.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, out_path, derive_seed, sha256_arrays, atomic_write_bytes, load_config
import image_core as ic
import image_attack as ia

# Remote (AGENTS.md Sec. 3.1) lets us relocate the read-only source repo via env
# var; the default keeps the local sibling-task layout unchanged.
REPO = os.environ.get("DSH_REPO_ROOT") or os.path.realpath(os.path.join(ROOT, "..", ".."))
IMAGE_RUNS = os.path.join(REPO, "fig", "mnist_fashionmnist_robustness_geometry",
                          "data", "runs")
DATASETS_DIR = os.path.join(REPO, "fig", "mnist_fashionmnist_robustness_geometry",
                            "data", "datasets")


def margin_output_path(dataset, repeat, condition, margin_idx):
    return out_path("data", "raw", "image",
                    f"{condition}_{dataset}_r{repeat}_m{margin_idx}.npz")


def run_fgsm(enc, clf, test_x, test_y, strengths, device, batch=512):
    n_str = len(strengths)
    n = test_x.shape[0]
    acc = np.zeros(n_str); dp = np.zeros(n_str); dm = np.zeros(n_str)
    margin_mean = np.zeros(n_str); mp10 = np.zeros(n_str)
    mp50 = np.zeros(n_str); mp90 = np.zeros(n_str)
    per_correct = np.zeros((n_str, n), dtype=np.float32)
    per_margin = np.zeros((n_str, n), dtype=np.float32)
    linf = np.zeros(n_str); l2 = np.zeros(n_str); clip = np.zeros(n_str)
    zg = np.zeros(n_str)
    class_T = np.zeros((n_str, 10, 64), dtype=np.float64)
    class_S = np.zeros((n_str, 10), dtype=np.float64)
    class_n = np.zeros(10, dtype=np.int64)
    for j, eps in enumerate(strengths):
        x_adv = torch.empty_like(test_x)
        zero_grad = 0
        total = 0
        for i in range(0, n, batch):
            xb = test_x[i:i + batch].to(device).clone().requires_grad_(True)
            yb = test_y[i:i + batch].to(device)
            logits = clf(enc(xb))
            loss = torch.nn.functional.cross_entropy(logits, yb)
            grad = torch.autograd.grad(loss, xb)[0]
            gmax = grad.view(grad.size(0), -1).abs().max(dim=1).values
            zero_grad += int((gmax <= 1e-12).sum().item())
            total += xb.size(0)
            x_adv[i:i + batch] = torch.clamp(xb.detach() + eps * grad.sign(), 0.0, 1.0).cpu()
        with torch.no_grad():
            Z, L = ia.forward(enc, clf, x_adv.to(device), batch)
            Z = Z.cpu(); L = L.cpu()
        m = ia._metrics_from_logits(L, test_y)
        g = ia._geometry(Z, test_y)
        acc[j] = m["acc"]; dp[j] = g["Dplus2"]; dm[j] = g["Dminus2"]
        margin_mean[j] = m["margin_mean"]; mp10[j] = m["margin_p10"]
        mp50[j] = m["margin_p50"]; mp90[j] = m["margin_p90"]
        per_correct[j] = m["correct"].astype(np.float32)
        per_margin[j] = m["margin"]
        class_T[j] = g["class_T"]; class_S[j] = g["class_S"]
        class_n = g["class_n"]
        linf[j], l2[j], clip[j] = ia.attack_norms(x_adv, test_x)
        zg[j] = zero_grad / max(1, total)
    return dict(acc=acc, Dplus2=dp, Dminus2=dm, margin_mean=margin_mean,
                margin_p10=mp10, margin_p50=mp50, margin_p90=mp90,
                per_correct=per_correct, per_margin=per_margin,
                class_T=class_T, class_S=class_S, class_n=class_n,
                linf=linf, l2=l2, clip_frac=clip, zero_grad_frac=zg)


def run_gaussian(enc, clf, test_x, test_y, strengths, noise, device, batch=512):
    n_str = len(strengths)
    n = test_x.shape[0]
    K = noise.shape[0]
    acc = np.zeros(n_str); dp = np.zeros(n_str); dm = np.zeros(n_str)
    margin_mean = np.zeros(n_str); mp10 = np.zeros(n_str)
    mp50 = np.zeros(n_str); mp90 = np.zeros(n_str)
    per_correct = np.zeros((n_str, n), dtype=np.float32)
    per_margin = np.zeros((n_str, n), dtype=np.float32)
    linf = np.zeros(n_str); l2 = np.zeros(n_str); clip = np.zeros(n_str)
    for j, sigma in enumerate(strengths):
        accs = []; dps = []; dms = []; mmeans = []
        p10 = []; p50 = []; p90 = []; linfs = []; l2s = []; clips = []
        corr_acc = np.zeros(n); marg_acc = np.zeros(n)
        for k in range(K):
            delta = sigma * noise[k]
            xg = torch.clamp(test_x + delta, 0.0, 1.0)
            with torch.no_grad():
                Z, L = ia.forward(enc, clf, xg.to(device), batch)
                Z = Z.cpu(); L = L.cpu()
            m = ia._metrics_from_logits(L, test_y)
            g = ia._geometry(Z, test_y)
            accs.append(m["acc"]); dps.append(g["Dplus2"]); dms.append(g["Dminus2"])
            mmeans.append(m["margin_mean"]); p10.append(m["margin_p10"])
            p50.append(m["margin_p50"]); p90.append(m["margin_p90"])
            corr_acc += m["correct"].astype(np.float64)
            marg_acc += m["margin"].astype(np.float64)
            linfs.append(ia.attack_norms(xg, test_x)[0])
            l2s.append(ia.attack_norms(xg, test_x)[1])
            clips.append(ia.attack_norms(xg, test_x)[2])
        acc[j] = float(np.mean(accs)); dp[j] = float(np.mean(dps)); dm[j] = float(np.mean(dms))
        margin_mean[j] = float(np.mean(mmeans)); mp10[j] = float(np.mean(p10))
        mp50[j] = float(np.mean(p50)); mp90[j] = float(np.mean(p90))
        per_correct[j] = (corr_acc / K).astype(np.float32)
        per_margin[j] = (marg_acc / K).astype(np.float32)
        linf[j] = float(np.mean(linfs)); l2[j] = float(np.mean(l2s)); clip[j] = float(np.mean(clips))
    return dict(acc=acc, Dplus2=dp, Dminus2=dm, margin_mean=margin_mean,
                margin_p10=mp10, margin_p50=mp50, margin_p90=mp90,
                per_correct=per_correct, per_margin=per_margin,
                linf=linf, l2=l2, clip_frac=clip)


def run_pgd(enc, clf, test_x, test_y, strengths, cfg, dataset, repeat, margin_idx, device, batch=512,
            steps=None, restarts=None):
    if steps is None:
        steps = int(cfg["image"]["pgd"]["steps"])
    if restarts is None:
        restarts = int(cfg["image"]["pgd"]["restarts"])
    n_str = len(strengths)
    n = test_x.shape[0]
    acc = np.zeros(n_str); dp = np.zeros(n_str); dm = np.zeros(n_str)
    margin_mean = np.zeros(n_str); mp10 = np.zeros(n_str)
    mp50 = np.zeros(n_str); mp90 = np.zeros(n_str)
    per_correct = np.zeros((n_str, n), dtype=np.float32)
    per_margin = np.zeros((n_str, n), dtype=np.float32)
    pure_success = np.zeros((n_str, n), dtype=np.uint8)
    cand_source = np.zeros((n_str, n), dtype=np.int16)
    src_counts = np.zeros((n_str, 5), dtype=np.int64)
    linf = np.zeros(n_str); l2 = np.zeros(n_str); clip = np.zeros(n_str)
    zg = np.zeros(n_str)
    class_T = np.zeros((n_str, 10, 64), dtype=np.float64)
    class_S = np.zeros((n_str, 10), dtype=np.float64)
    class_n = np.zeros(10, dtype=np.int64)
    randinit_seeds = [derive_seed(cfg["image"]["seed_base"], "pgd_randinit",
                                 dataset=dataset, repeat=repeat, restart=r)
                     for r in range(restarts)]
    for j, eps in enumerate(strengths):
        gens = [torch.Generator().manual_seed(s) for s in randinit_seeds]
        # PLAN step size: eps/10 for 40 steps, eps/25 for 100, eps/50 for 200,
        # eps/100 for 400 (divisor = steps/4).  NOT eps/steps.
        step_size = 4.0 * eps / steps
        best_x = torch.empty_like(test_x)
        best_z = torch.empty(n, 64, dtype=torch.float32)
        best_logits = torch.empty(n, 10, dtype=torch.float32)
        pure_succ = np.zeros(n, dtype=np.uint8)
        csrc = np.zeros(n, dtype=np.int16)
        zero_grad = 0
        for i in range(0, n, batch):
            xb = test_x[i:i + batch].to(device)
            yb = test_y[i:i + batch].to(device)
            res = ia.pgd_batch(enc, clf, xb, yb, eps, steps, restarts, step_size, gens)
            best_x[i:i + batch] = res["best_x"].cpu()
            best_z[i:i + batch] = res["best_z"].cpu()
            best_logits[i:i + batch] = res["best_logits"].cpu()
            pure_succ[i:i + batch] = res["pure_success"].cpu().numpy().astype(np.uint8)
            csrc[i:i + batch] = res["best_src"].cpu().numpy().astype(np.int16)
            zero_grad += res["zero_grad_count"]
        m = ia._metrics_from_logits(best_logits, test_y)
        g = ia._geometry(best_z, test_y)
        acc[j] = m["acc"]; dp[j] = g["Dplus2"]; dm[j] = g["Dminus2"]
        margin_mean[j] = m["margin_mean"]; mp10[j] = m["margin_p10"]
        mp50[j] = m["margin_p50"]; mp90[j] = m["margin_p90"]
        per_correct[j] = m["correct"].astype(np.float32)
        per_margin[j] = m["margin"]
        pure_success[j] = pure_succ
        cand_source[j] = csrc
        for s in range(5):
            src_counts[j, s] = int((csrc == s).sum())
        class_T[j] = g["class_T"]; class_S[j] = g["class_S"]
        class_n = g["class_n"]
        linf[j], l2[j], clip[j] = ia.attack_norms(best_x, test_x)
        zg[j] = zero_grad / (n * steps * restarts)
    return dict(acc=acc, Dplus2=dp, Dminus2=dm, margin_mean=margin_mean,
                margin_p10=mp10, margin_p50=mp50, margin_p90=mp90,
                per_correct=per_correct, per_margin=per_margin,
                pure_success=pure_success, cand_source=cand_source,
                src_counts=src_counts, class_T=class_T, class_S=class_S,
                class_n=class_n, linf=linf, l2=l2, clip_frac=clip,
                zero_grad_frac=zg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--repeat", required=True, type=int)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--margin-start", type=int, default=0)
    ap.add_argument("--margin-end", type=int, default=10)
    ap.add_argument("--pgd-steps", type=int, default=None,
                    help="override PGD steps (default from config: 40)")
    ap.add_argument("--pgd-restarts", type=int, default=None,
                    help="override PGD restarts (default from config: 5)")
    ap.add_argument("--strengths", type=str, default=None,
                    help="comma-separated strength list overriding the config grid, e.g. 0,0.05,0.1,0.2")
    args = ap.parse_args()

    cfg = load_config()
    torch.set_num_threads(int(os.environ.get("DSH_TORCH_THREADS", cfg["environment"]["torch_threads"])))
    device = torch.device(os.environ.get("DSH_DEVICE", "cpu"))
    batch = int(os.environ.get("DSH_BATCH", "512"))
    if args.strengths is not None:
        strengths = np.asarray([float(s) for s in args.strengths.split(",") if s != ""])
    else:
        strengths = np.arange(cfg["image"]["strength_grid"]["start"],
                              cfg["image"]["strength_grid"]["stop"] + 1e-12,
                              cfg["image"]["strength_grid"]["step"])
    K = int(cfg["image"]["K_gaussian"])

    _train_x, _train_y, test_x, test_y = ic.load_dataset(DATASETS_DIR, args.dataset)
    noise = None
    if args.condition == "gaussian":
        noise = ic.make_gaussian_noise(args.dataset, args.repeat, len(test_x), K)

    t0 = time.time()
    for midx in range(args.margin_start, args.margin_end):
        out = margin_output_path(args.dataset, args.repeat, args.condition, midx)
        if os.path.exists(out):
            continue
        enc, clf = ic.load_model(IMAGE_RUNS, args.dataset, args.repeat, midx, device)
        enc.eval(); clf.eval()
        t1 = time.time()
        if args.condition == "fgsm":
            res = run_fgsm(enc, clf, test_x, test_y, strengths, device)
        elif args.condition == "gaussian":
            res = run_gaussian(enc, clf, test_x, test_y, strengths, noise, device)
        elif args.condition == "pgd":
            res = run_pgd(enc, clf, test_x, test_y, strengths, cfg, args.dataset, args.repeat, midx, device,
                          batch=batch, steps=args.pgd_steps, restarts=args.pgd_restarts)
        else:
            raise ValueError(args.condition)
        dF = cfg["image"]["margins"][midx]
        payload = dict(
            dataset=args.dataset, repeat=args.repeat, condition=args.condition,
            margin_idx=midx, dF=float(dF), strengths=strengths, K=K,
        )
        payload.update(res)
        if args.condition == "pgd":
            _steps = args.pgd_steps if args.pgd_steps is not None else int(cfg["image"]["pgd"]["steps"])
            _restarts = args.pgd_restarts if args.pgd_restarts is not None else int(cfg["image"]["pgd"]["restarts"])
        else:
            _steps = 1
            _restarts = 1
        payload["meta"] = json.dumps(dict(
            task="continuous_attack_robustness_geometry", steps=_steps, restarts=_restarts,
            batch=batch))
        import io
        buf = io.BytesIO()
        np.savez_compressed(buf, **payload)
        atomic_write_bytes(out, buf.getvalue())
        print(f"[{args.dataset} r{args.repeat} {args.condition} m{midx}] done "
              f"({time.time()-t1:.1f}s)", flush=True)
    print(f"[{args.dataset} r{args.repeat} {args.condition}] finished in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
