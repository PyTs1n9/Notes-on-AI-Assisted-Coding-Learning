import torch, os
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import transforms, models

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
base = os.path.dirname(os.path.abspath(__file__))
train_dataset_path = os.path.join(base, 'flowers_dataset', 'train')
val_dataset_path = os.path.join(base, 'flowers_dataset', 'val')

weights = models.ResNet18_Weights.IMAGENET1K_V1
transform = weights.transforms()
# transform = transforms.Compose([
#     transforms.Resize(256,
#         interpolation=transforms.InterpolationMode.BILINEAR,
#         antialias=True,
#     ),
#     transforms.CenterCrop(224),
#     transforms.ToTensor(),
#     transforms.Normalize(
#         mean=[0.485, 0.456, 0.406],
#         std=[0.229, 0.224, 0.225],
#     ),
# ])
train_dataset = ImageFolder(train_dataset_path, transform=transform)
val_dataset = ImageFolder(val_dataset_path, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

model = models.resnet18(weights=weights)
model.fc = nn.Linear(512, 5)
model = model.to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(30):
	model.train()

	total_loss = 0
	for images, labels in train_loader:
		images = images.to(device)
		labels = labels.to(device)

		optimizer.zero_grad()
		logits = model(images)
		loss = loss_fn(logits, labels)
		loss.backward()
		optimizer.step()

		total_loss += loss.item()
	print(f"Epoch {epoch + 1}, Avg_Loss: {total_loss / len(train_loader)}")

	model.eval()
	correct = 0

	with torch.no_grad():
		for images, labels in val_loader:
			images = images.to(device)
			labels = labels.to(device)

			logits = model(images)
			predicted = logits.argmax(dim=1)
			correct += (predicted == labels).sum().item()
		accuracy = correct / len(val_dataset)
	print(f"Epoch {epoch + 1}, Loss: {total_loss:.3f}, Accuracy: {accuracy:.2%}")

torch.save(model.state_dict(), "flowers_class.pth")

# train_dataset_path = r'D:\Code\Python\人工智能基础\考试\第三次考试\flowers_dataset\train'
# val_dataset_path = r'D:\Code\Python\人工智能基础\考试\第三次考试\flowers_dataset\val'

# transform = transforms.Compose([
# 	transforms.Resize((256, 256)),      # ResNet 通常用 224×224
# 	transforms.ToTensor(),
# ])

# 清空上一批次留下的梯度——梯度清零
# 根据当前权重预测——前向传播
# 计算预测与真实标签的误差——误差计算
# 计算每个权重的梯度——反向传播
# 根据梯度更新权重

# 1 0.3984482070574394
# Epoch 1, Loss: 103.597, Accuracy: 97.72%
# 2 0.12557998232436007
# Epoch 2, Loss: 32.651, Accuracy: 99.06%
# 3 0.07278303188415101
# Epoch 3, Loss: 18.924, Accuracy: 99.23%
# 4 0.06514876574465933
# Epoch 4, Loss: 16.939, Accuracy: 99.09%
# 5 0.0462976950135691
# Epoch 5, Loss: 12.037, Accuracy: 99.21%
# 6 0.029854949943882485
# Epoch 6, Loss: 7.762, Accuracy: 99.62%
# 7 0.031693410777370444
# Epoch 7, Loss: 8.240, Accuracy: 99.52%
# 8 0.029060199182780567                    *****
# Epoch 8, Loss: 7.556, Accuracy: 99.54%    *****
# 9 0.03380668741458347
# Epoch 9, Loss: 8.790, Accuracy: 98.75%
# 10 0.03502687326948105
# Epoch 10, Loss: 9.107, Accuracy: 99.23%
