import os
import json
import hashlib
import itertools
from multiprocessing import Pool
from multiprocessing import Process
import time
from functools import partial
import torch.multiprocessing as mp

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import ImageFolder

import random
from tqdm import tqdm
import numpy as np

from utils import *
from structure import *
from train import *

def get_hash_from_args(args_dict, length=6):
    """将输入参数字典哈希化为固定长度字符串"""
    json_str = json.dumps(args_dict, sort_keys=True)
    h = hashlib.sha256(json_str.encode()).hexdigest()
    return h[:length]

def main(
    num_epochs=2,
    distance_fn="cosine",
    batch_size=128,
    dF=1.0,
    embedding_dim=64,
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    lr=1e-3,
    max_samples_per_class=1000,
    data_root="./data",
    save_root="./runs",
    datatype="MNIST",
    repeat_times=0,
):
    # ========= 参数打包并哈希化 =========
    args = dict(
        num_epochs=num_epochs,
        distance_fn=distance_fn,
        batch_size=batch_size,
        dF=dF,
        embedding_dim=embedding_dim,
        lr=lr,
        max_samples_per_class=max_samples_per_class,
        repeat_times=repeat_times,
        datatype=datatype,
    )
    hash_str = get_hash_from_args(args)
    save_path = os.path.join(os.path.join(save_root, datatype), hash_str)
    os.makedirs(save_path, exist_ok=True)
    print(f"[INFO] Save path created: {save_path}")

    # ========= 数据加载 =========
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    if datatype == "MNIST":
        train_dataset_raw = datasets.MNIST(root=data_root, train=True, download=True, transform=transform)
        test_dataset_raw  = datasets.MNIST(root=data_root, train=False, download=True, transform=transform)
    elif datatype == "FashionMNIST":
        train_dataset_raw = datasets.FashionMNIST(root=data_root, train=True, download=True, transform=transform)
        test_dataset_raw = datasets.FashionMNIST(root=data_root, train=False, download=True, transform=transform)
    elif datatype == "CIFAR10_mnist_style":
        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),  # 强制为单通道
            transforms.ToTensor(),  # 会转为 [1, 28, 28]
        ])

        train_folder = ImageFolder(os.path.join(data_root, "cifar10_mnist_style/train"), transform=transform)
        test_folder = ImageFolder(os.path.join(data_root, "cifar10_mnist_style/test"), transform=transform)
        train_dataset_raw = FolderDatasetWrapper(train_folder)
        test_dataset_raw = FolderDatasetWrapper(test_folder)
    elif datatype == "CIFAR10":
        transform = transforms.Compose([
            transforms.ToTensor(),  # 会转为 [3, 32, 32]
        ])
        train_dataset_raw = datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform)
        test_dataset_raw = datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform)

    train_dataset = Triplet_datasets(train_dataset_raw)
    test_dataset  = Triplet_datasets(test_dataset_raw)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # ========= 模型与损失 =========
    if datatype == "CIFAR10":
        model = LightCNN(embedding_dim=embedding_dim).to(device)
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.1,
            momentum=0.9,
            weight_decay=5e-4
        )
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[60, 120],
            gamma=0.1
        )
    else:
        model = MLPEmbeddingNet(embedding_dim=embedding_dim).to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)

    loss_fn = TripletLoss(dF=dF, distance_fn=distance_fn)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[60, 120],
        gamma=0.1
    )
    # ========= Triplet 网络训练 =========
    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0
        for (anchor, positive, negative, _) in tqdm(train_loader, desc=f"Epoch {epoch}"):
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)

            emb_a = model(anchor)
            emb_p = model(positive)
            emb_n = model(negative)

            loss = loss_fn(emb_a, emb_p, emb_n)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch}/{num_epochs}, Average Loss = {avg_loss:.4f}")

    # ========= 读出头训练 =========
    readout_head = ReadoutHead(embedding_dim=embedding_dim, num_classes=10).to(device)
    trained_head = train_readout_head(
        model_encoder=model,
        model_head=readout_head,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        lr=1e-3,
        num_epochs=np.min([15, num_epochs])
    )

    # ========= 计算结果指标 =========
    knn_acc = evaluate_knn_accuracy(model, train_loader, test_loader, device, distance=distance_fn)
    final_acc = evaluate_classifier(model, trained_head, test_loader, device)

    # 计算距离
    test_emb, test_labels = compute_embeddings(model, test_loader, device)
    D_intra, D_inter = compute_classwise_distances(test_emb, test_labels, max_samples_per_class=max_samples_per_class, distance=distance_fn)

    # ========= 保存结果 =========
    results = {
        "args": args,
        "knn_acc": knn_acc,
        "final_acc": final_acc,
        "D_intra": D_intra,
        "D_inter": D_inter,
    }

    result_path = os.path.join(save_path, "results.json")
    with open(result_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"[INFO] Results saved to {result_path}")

    # ========= 保存模型参数 =========
    torch.save(model.state_dict(), os.path.join(save_path, "model_encoder.pt"))
    torch.save(readout_head.state_dict(), os.path.join(save_path, "readout_head.pt"))
    print(f"[INFO] Model weights saved to {save_path}")

    return results

def run_experiment(args, gpu_id):
    print(f"[PID {os.getpid()}] Visible GPU = {gpu_id}, params = {args}")

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    args["device"] = device
    return main(**args)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Triplet embedding training grid")
    parser.add_argument("--dry-run", action="store_true", help="Print the grid size without downloading data or training")
    parser.add_argument("--dataset", nargs="+", choices=["MNIST", "FashionMNIST", "CIFAR10"],
                        default=["CIFAR10", "FashionMNIST", "MNIST"])
    parser.add_argument("--margin", nargs="+", type=float, default=np.round(np.arange(0.1, 5.0, 0.1), 2).tolist())
    parser.add_argument("--repeat", nargs="+", type=int, default=[6, 7, 8])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--jobs", type=int, default=10)
    options = parser.parse_args()
    if options.jobs < 1 or options.epochs < 1:
        parser.error("jobs and epochs must be positive")
    param_grid = {
        "num_epochs": [options.epochs],
        "distance_fn": ["euclidean"],
        "batch_size": [64],
        "dF": options.margin,
        "embedding_dim": [64],
        "lr": [0.001],
        "max_samples_per_class": [1000],
        "datatype": options.dataset,
        "save_root": ["./runs"],
        "repeat_times": options.repeat,
    }
    mp.set_start_method("spawn", force=True)

    keys, values = zip(*param_grid.items())
    param_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    print(f"[INFO] Total experiments to run: {len(param_combinations)}")

    if options.dry_run:
        raise SystemExit(0)

    # ======== 检测 GPU 数量 ========
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        print("[WARN] No GPU detected. Running on CPU only.")
    else:
        print(f"[INFO] Detected {num_gpus} GPU(s)")

    # ======== 分配 GPU 给每个实验 ========
    gpu_assignments = [i % max(1, num_gpus) for i in range(len(param_combinations))]
    print("GPU count=", num_gpus)
    print(gpu_assignments)

    # ======== 启动并行任务 ========
    n_jobs = min(len(param_combinations), options.jobs)
    print(f"[INFO] Launching {n_jobs} parallel processes")
    processes = []
    for args, gpu_id in zip(param_combinations, gpu_assignments):

        # 如果当前运行的进程数达到上限 → 等待其中一个结束
        while len(processes) >= n_jobs:
            for p in processes:
                if not p.is_alive():   # 发现有进程结束
                    p.join()
                    processes.remove(p)
                    if p.exitcode:
                        raise SystemExit(p.exitcode)
            time.sleep(0.1)  # 避免忙等

        # 创建并启动新进程
        p = Process(target=run_experiment, args=(args, gpu_id))
        p.start()
        processes.append(p)

    # 等全部任务结束
    for p in processes:
        p.join()
    if any(p.exitcode for p in processes):
        raise SystemExit(1)
