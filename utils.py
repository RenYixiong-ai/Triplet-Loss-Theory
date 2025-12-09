import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F

import random
from tqdm import tqdm



# ==============================
# Triplet 数据集定义
# ==============================
class Triplet_datasets(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.data = dataset.data
        self.targets = dataset.targets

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

        # positive: 与 anchor 同类
        positive_idx = random.choice(self.class_indices[anchor_label])
        while positive_idx == index:  # 防止同一张图
            positive_idx = random.choice(self.class_indices[anchor_label])
        positive_img, _ = self.dataset[positive_idx]

        # negative: 与 anchor 不同类
        negative_label = random.choice([l for l in range(10) if l != anchor_label])
        negative_idx = random.choice(self.class_indices[negative_label])
        negative_img, _ = self.dataset[negative_idx]

        return anchor_img, positive_img, negative_img, anchor_label

    def __len__(self):
        return len(self.dataset)
    
# ==============================
# 针对 ImageFolder 数据集的包装类
# ==============================
class FolderDatasetWrapper(Dataset):
    def __init__(self, imagefolder):
        self.imagefolder = imagefolder

        # data = list of image paths
        self.data = [path for path, _ in imagefolder.samples]

        # targets = list of labels
        self.targets = [label for _, label in imagefolder.samples]

    def __getitem__(self, idx):
        # 调 ImageFolder 的 __getitem__
        return self.imagefolder[idx]

    def __len__(self):
        return len(self.imagefolder)

    
# ==============================
# Triplet Loss with margin = dF
# ==============================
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


# ==============================
# 标签分类准确率
# ==============================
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


# ==============================
# 计算类内与类间距离
# ==============================
def compute_classwise_distances(embeddings, labels, max_samples_per_class=500, distance='euclidean'):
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

