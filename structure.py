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

class CIFAR10_CNN(nn.Module):
    def __init__(self, embedding_dim=64):
        super(CIFAR10_CNN, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 6,5),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(6, 16, 5),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, embedding_dim),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.net(x)
        return x
    

class LightCNN(nn.Module):
    def __init__(self, embedding_dim=64):
        super(LightCNN, self).__init__()

        def block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(3, 32),
            nn.MaxPool2d(2),  # 32 → 16

            block(32, 64),
            nn.MaxPool2d(2),  # 16 → 8

            block(64, 128),
            nn.MaxPool2d(2),  # 8 → 4
        )

        self.classifier = nn.Linear(128, embedding_dim)

    def forward(self, x):
        x = self.features(x)        # [B,128,4,4]
        x = F.adaptive_avg_pool2d(x, 1)  # [B,128,1,1]
        x = x.view(x.size(0), -1)   # [B,128]
        x = self.classifier(x)
        x = F.normalize(x, p=2, dim=1)
        return x