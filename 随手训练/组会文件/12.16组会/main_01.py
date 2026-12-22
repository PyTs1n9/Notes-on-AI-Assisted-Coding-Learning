# 数字识别数据集
from torchvision.datasets import MNIST, CIFAR10, CocoCaptions

# 提供深度学习中经典网络架构，预训练好的模型
from torchvision.models import ResNet

# *** 图像变换，数据转换，图像变换工具箱            *** 单个变换的函数
from torchvision.transforms import ToTensor, ToPILImage, Compose
from torchvision.transforms.functional import rotate, resize, center_crop, adjust_brightness, hflip
from torchvision.transforms import functional as Tf

# 提供其他工具，数据加载等
from torchvision.utils import save_image

import torch
from torch import nn
from torchvision import models
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),  # 转为 [C, H, W] 的张量
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])

train_data = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform,
)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 10)  # CIFAR10 有 10 类
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for images, labels in train_loader:
    images, labels = images.to(device), labels.to(device)

    optimizer.zero_grad()
    logits = model(images)
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()


    