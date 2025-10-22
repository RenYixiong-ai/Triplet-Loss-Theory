import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F

import random
from tqdm import tqdm


class MLPEmbeddingNet(nn.Module):
    def __init__(self, input_dim=784, hidden_dim=256, embedding_dim=64):
        super(MLPEmbeddingNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, x):
        # 展平: [B, 1, 28, 28] -> [B, 784]
        x = x.view(x.size(0), -1)
        # 隐藏层 + ReLU
        x = F.relu(self.fc1(x))
        # 输出嵌入层
        x = self.fc2(x)
        # 归一化: 保持在单位球面上，有助于稳定距离计算
        x = F.normalize(x, p=2, dim=1)

        #x = F.relu(x)
        return x
    
class ReadoutHead(nn.Module):
    def __init__(self, embedding_dim=64, num_classes=10):
        super(ReadoutHead, self).__init__()
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        return self.fc(x)
