import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F

import random
from tqdm import tqdm
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from itertools import product

# ==============================
#  Triplet 数据集定义
# ==============================
class Triplet_datasets(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.data = dataset.data
        self.targets = dataset.targets

        # 自动推断类别数量
        self.n_classes = len(torch.unique(self.targets))

        # 将每个类别的索引存下来，方便快速采样正负样本
        self.class_indices = {}
        for idx, label in enumerate(self.targets):
            label = int(label)
            if label not in self.class_indices:
                self.class_indices[label] = []
            self.class_indices[label].append(idx)

    def __getitem__(self, index):
        # anchor
        anchor_img, anchor_label = self.dataset[index]
        anchor_label = int(anchor_label)

        # positive: 与 anchor 同类
        positive_idx = random.choice(self.class_indices[anchor_label])
        while positive_idx == index:  # 防止同一张图
            positive_idx = random.choice(self.class_indices[anchor_label])
        positive_img, _ = self.dataset[positive_idx]

        # negative: 与 anchor 不同类
        negative_label = random.choice([l for l in range(self.n_classes) if l != anchor_label])
        negative_idx = random.choice(self.class_indices[negative_label])
        negative_img, _ = self.dataset[negative_idx]

        return anchor_img, positive_img, negative_img, anchor_label

    def __len__(self):
        return len(self.dataset)

class GaussianMixtureDataset(Dataset):
    def __init__(self, n_samples=60000, k_dim=10, mu1=None, sigma1=None, mu2=None, sigma2=None):
        self.n_samples = n_samples
        self.k_dim = k_dim
        
        # 默认均值和方差
        if mu1 is None: mu1 = np.zeros(k_dim) * (-1)
        if mu2 is None: mu2 = np.ones(k_dim) * 1.0
        if sigma1 is None: sigma1 = np.eye(k_dim) * 0.5
        if sigma2 is None: sigma2 = np.eye(k_dim) * 0.5
        
        # 各类样本数量
        n1 = n_samples // 2
        n2 = n_samples - n1
        
        # 类别 0: N(mu1, sigma1)
        x1 = np.random.multivariate_normal(mu1, sigma1, size=n1)
        y1 = np.zeros(n1, dtype=np.int64)
        
        # 类别 1: N(mu2, sigma2)
        x2 = np.random.multivariate_normal(mu2, sigma2, size=n2)
        y2 = np.ones(n2, dtype=np.int64)
        
        # 拼接
        self.X = np.concatenate([x1, x2], axis=0)
        self.y = np.concatenate([y1, y2], axis=0)
        
        # 打乱
        perm = np.random.permutation(n_samples)
        self.X = self.X[perm]
        self.y = self.y[perm]

        # 转为Tensor
        self.X = torch.tensor(self.X, dtype=torch.float32)
        self.y = torch.tensor(self.y, dtype=torch.long)

        self.data = self.X
        self.targets = self.y

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def get_gaussian_triplet_datasets(k_dim=10, mu1=1, sigma1=1.0, mu2=-1, sigma2=1.0):
    # 生成高斯混合训练集与测试集
    train_dataset_raw = GaussianMixtureDataset(
        n_samples=60000, k_dim=k_dim,
        mu1=np.zeros(k_dim) + mu1,
        sigma1=np.eye(k_dim) * sigma1,
        mu2=np.zeros(k_dim) + mu2,
        sigma2=np.eye(k_dim) * sigma2
    )
    test_dataset_raw = GaussianMixtureDataset(
        n_samples=10000, k_dim=k_dim,
        mu1=np.zeros(k_dim) + mu1,
        sigma1=np.eye(k_dim) * sigma1,
        mu2=np.zeros(k_dim) + mu2,
        sigma2=np.eye(k_dim) * sigma2
    )

    # 转为Triplet格式
    train_triplet = Triplet_datasets(train_dataset_raw)
    test_triplet = Triplet_datasets(test_dataset_raw)

    return train_triplet, test_triplet

class MLPEmbeddingNet(nn.Module):
    def __init__(self, input_dim=784, embedding_dim=64):
        super(MLPEmbeddingNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, embedding_dim)

    def forward(self, x):
        # 展平: [B, 1, 28, 28] -> [B, 784]
        x = x.view(x.size(0), -1)
        # 隐藏层 + Tanh
        x = F.tanh(self.fc1(x))

        #x = F.relu(x)
        return x

class ReadoutHead(nn.Module):
    def __init__(self, embedding_dim=64, num_classes=10):
        super(ReadoutHead, self).__init__()
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        return self.fc(x)
    
class TripletLoss(nn.Module):
    def __init__(self, dF=1.0, distance_fn='euclidean'):
        """
        dF: margin (间隔参数)
        distance_fn: 'euclidean' 或 'cosine' 距离
        """
        super(TripletLoss, self).__init__()
        self.dF = dF
        self.distance_fn = distance_fn

    def forward(self, anchor, positive, negative):
        if self.distance_fn == 'euclidean':
            # 欧式距离平方
            d_pos = torch.sum((anchor - positive) ** 2, dim=1)
            d_neg = torch.sum((anchor - negative) ** 2, dim=1)
        elif self.distance_fn == 'cosine':
            # 余弦距离 (1 - cosine similarity)
            d_pos = 1 - F.cosine_similarity(anchor, positive)
            d_neg = 1 - F.cosine_similarity(anchor, negative)
        else:
            raise ValueError("Unsupported distance function")

        # Triplet Loss 主公式
        losses = F.relu(d_pos - d_neg + self.dF)
        return losses.mean()


# ==============================
# 计算嵌入函数
# ==============================
def compute_embeddings(model, dataloader, device):
    model.eval()
    embeddings, labels = [], []
    with torch.no_grad():
        for (img, _, _, label) in tqdm(dataloader, desc="Embedding"):
            img = img.to(device)
            emb = model(img)
            embeddings.append(emb.cpu())
            labels.append(label)
    embeddings = torch.cat(embeddings)
    labels = torch.cat(labels)
    return embeddings, labels


# ==============================
# 最近邻分类准确率
# ==============================
def evaluate_knn_accuracy(model, train_loader, test_loader, device, distance='euclidean'):
    """
    使用最近邻分类 (1-NN) 测试 Triplet 网络的分类准确率
    """
    # 获取训练集与测试集的 embedding
    train_emb, train_labels = compute_embeddings(model, train_loader, device)
    test_emb, test_labels = compute_embeddings(model, test_loader, device)

    correct = 0
    total = 0

    # 逐个测试样本进行最近邻分类
    for i in tqdm(range(len(test_emb)), desc="Evaluating"):
        if distance == 'euclidean':
            dist = torch.sum((train_emb - test_emb[i]) ** 2, dim=1)
            nn_index = torch.argmin(dist)
        elif distance == 'cosine':
            sim = torch.nn.functional.cosine_similarity(train_emb, test_emb[i].unsqueeze(0))
            nn_index = torch.argmax(sim)
        else:
            raise ValueError("Unsupported distance metric")

        pred_label = train_labels[nn_index]
        if pred_label == test_labels[i]:
            correct += 1
        total += 1

    acc = 100.0 * correct / total
    return acc


def evaluate_classifier(model_encoder, model_head, dataloader, device):
    """
    在冻结 encoder 的情况下评估分类准确率
    """
    model_encoder.eval()
    model_head.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for (img, _, _, label) in dataloader:
            img = img.to(device)
            label = label.to(device)

            # 获取嵌入特征
            emb = model_encoder(img)
            # 分类预测
            logits = model_head(emb)
            preds = torch.argmax(logits, dim=1)

            correct += (preds == label).sum().item()
            total += label.size(0)

    acc = 100.0 * correct / total
    return acc

def train_readout_head(model_encoder, model_head, train_loader, test_loader, device,
                       lr=1e-3, num_epochs=10):
    """
    冻结 Triplet encoder，训练读出头分类器
    """
    # 冻结 encoder 权重
    for param in model_encoder.parameters():
        param.requires_grad = False

    model_encoder.eval()
    model_head.train()

    optimizer = torch.optim.Adam(model_head.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, num_epochs + 1):
        total_loss = 0.0
        for (img, _, _, label) in train_loader:
            img, label = img.to(device), label.to(device)

            with torch.no_grad():  # encoder 不更新
                emb = model_encoder(img)

            logits = model_head(emb)
            loss = criterion(logits, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        acc = evaluate_classifier(model_encoder, model_head, test_loader, device)
        #print(f"Epoch {epoch}/{num_epochs}, Loss={avg_loss:.4f}, Test Acc={acc:.2f}%")

    return model_head

def compute_classwise_distances(embeddings, labels, max_samples_per_class=400, distance='euclidean'):
    """
    计算 Triplet 网络 embedding 空间的类内距离 D_b 与类间距离 D_f

    参数:
        embeddings: 隐藏层表示
        labels: 数据标签
        max_samples_per_class: 每类采样上限，避免 O(N^2) 计算爆炸
        distance: 'euclidean' 或 'cosine'
    返回:
        D_b, D_f
    """

    # 按类别分组
    num_classes = labels.max().item() + 1
    class_embeddings = []
    for c in range(num_classes):
        idx = (labels == c).nonzero(as_tuple=True)[0]
        if len(idx) > max_samples_per_class:
            idx = idx[torch.randperm(len(idx))[:max_samples_per_class]]
        class_embeddings.append(embeddings[idx])

    # 计算类内距离 D_intra
    intra_dists = []
    for emb_c in class_embeddings:
        if len(emb_c) < 2:
            continue
        diff = emb_c.unsqueeze(1) - emb_c.unsqueeze(0)
        if distance == 'euclidean':
            dist_matrix = torch.sum(diff ** 2, dim=2)
        elif distance == 'cosine':
            sim_matrix = F.cosine_similarity(emb_c.unsqueeze(1), emb_c.unsqueeze(0), dim=2)
            dist_matrix = 1 - sim_matrix
        else:
            raise ValueError("Unsupported distance metric")
        mask = torch.ones_like(dist_matrix, dtype=bool)
        mask.fill_diagonal_(False)
        intra_dists.append(dist_matrix[mask])
    D_intra = torch.cat(intra_dists).mean().item()

    # 计算类间距离 D_inter
    inter_dists = []
    for i in range(num_classes):
        for j in range(i + 1, num_classes):
            emb_i, emb_j = class_embeddings[i], class_embeddings[j]
            diff = emb_i.unsqueeze(1) - emb_j.unsqueeze(0)
            if distance == 'euclidean':
                dist_matrix = torch.sum(diff ** 2, dim=2)
            elif distance == 'cosine':
                sim_matrix = F.cosine_similarity(emb_i.unsqueeze(1), emb_j.unsqueeze(0), dim=2)
                dist_matrix = 1 - sim_matrix
            inter_dists.append(dist_matrix.flatten())
    D_inter = torch.cat(inter_dists).mean().item()

    return D_intra, D_inter

import pynvml
def get_free_gpu():
    if not torch.cuda.is_available():
        return "cpu"

    pynvml.nvmlInit()
    device_count = torch.cuda.device_count()

    min_used = float("inf")
    best_gpu = 0

    for i in range(device_count):
        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)  # total, free, used
        used = mem_info.used

        if used < min_used:
            min_used = used
            best_gpu = i

    pynvml.nvmlShutdown()
    return f"cuda:{best_gpu}"

def get_acc_distance(sigma, dF, embedding_dim=64):
    train_triplet, test_triplet = get_gaussian_triplet_datasets(k_dim=1, sigma1=sigma, sigma2=sigma)
    train_loader = DataLoader(train_triplet, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_triplet, batch_size=64, shuffle=True)

    device = get_free_gpu()
    model = MLPEmbeddingNet(input_dim=1, embedding_dim=embedding_dim).to(device)
    loss_fn = TripletLoss(dF=dF, distance_fn='euclidean')
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    num_epochs = 20

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0
        for (anchor, positive, negative, _) in train_loader:
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)

            emb_a = model(anchor)
            emb_p = model(positive)
            emb_n = model(negative)

            loss = loss_fn(emb_a, emb_p, emb_n)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        #print(f"Epoch {epoch}/{num_epochs}, Average Loss = {avg_loss:.4f}")

    # 假设 model 是已经训练好的 Triplet 网络
    readout_head = ReadoutHead(embedding_dim=embedding_dim, num_classes=2).to(device)

    # 训练读出头
    trained_head = train_readout_head(
        model_encoder=model,
        model_head=readout_head,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        lr=1e-3,
        num_epochs=20
    )

    # 最终准确率
    final_acc = evaluate_classifier(model, trained_head, test_loader, device)
    print(f"\nFinal classification accuracy: {final_acc:.2f}%")

    test_emb, test_labels = compute_embeddings(model, test_loader, device)
    D_intra, D_inter = compute_classwise_distances(test_emb, test_labels, max_samples_per_class=1000, distance='euclidean')
    print(f"Intra-class distance D_intra = {D_intra:.4f}")
    print(f"Inter-class distance D_inter = {D_inter:.4f}")
    print(f"Separation ratio D_inter / D_intra = {D_inter / D_intra:.2f}")

    return final_acc, D_intra, D_inter

import hashlib
import json
import os
from multiprocessing import Pool, cpu_count
import socket

# -----------------------------
# 单个任务的计算函数（由子进程执行）
# -----------------------------
def run_single_task(dF, sigma, embedding_dim):
    """
    并行执行一个 (dF, sigma) 的计算，并写入 JSON 文件
    """
    # 计算嵌入与准确率
    final_acc, D_intra, D_inter = get_acc_distance(sigma, dF, embedding_dim=embedding_dim)

    # ====== 生成文件 hash ======
    hash_input = f"{dF:.6f}_{sigma:.6f}_{k}"
    hash_id = hashlib.sha256(hash_input.encode()).hexdigest()[:9]
    json_path = f"./gaussian_data/{hash_id}.json"
    os.makedirs("./gaussian_data", exist_ok=True)

    # ====== 写入 JSON ======
    data = {
        "params": {
            "dF": float(dF),
            "sigma": float(sigma),
            "k": k,
            "embedding_dim": embedding_dim
        },
        "results": {
            "D_inter": float(D_inter),
            "D_intra": float(D_intra),
            "acc": float(final_acc),
        }
    }

    with open(json_path, "w") as f:
        json.dump(data, f, indent=4)

    return (dF, D_inter, D_intra, final_acc, json_path)


# -----------------------------
# 主程序：多进程并行
# -----------------------------
if __name__ == "__main__":

    # -----------------------------
    # 超参数设定
    # -----------------------------
    k = socket.gethostname()
    embedding_dim = 2

    # -----------------------------
    # 扫描区间
    # -----------------------------
    dF_list = np.linspace(0.01, 5, 100) 
    sigma_list = np.linspace(0.01, 2.5, 100)

    # 若没有 ./data 则新建
    os.makedirs("./data", exist_ok=True)

    # 产生所有任务参数组合
    tasks = [(dF, sigma, embedding_dim) for dF, sigma in product(dF_list, sigma_list)]

    print(f"启动并行任务，共 {len(tasks)} 个任务，使用 {cpu_count()} 个 CPU 核心")

    # 创建进程池
    with Pool(20) as pool:
        results = pool.starmap(run_single_task, tasks)

    # 汇总打印
    for dF, delta, e_g, d_g, acc_val, path in results:
        print(f"[DONE] dF={dF:.3f}, delta={delta:.3f}  → saved: {path}")
