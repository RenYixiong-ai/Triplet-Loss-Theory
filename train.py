import torch
from torchvision import datasets, transforms
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F

import random
from tqdm import tqdm

from utils import *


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
        #acc = evaluate_classifier(model_encoder, model_head, test_loader, device)
        print(f"Epoch {epoch}/{num_epochs}, Loss={avg_loss:.4f}%")

    return model_head

