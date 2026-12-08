import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights

# 1. 处理图片
transform = transforms.Compose([
	transforms.Resize((224, 224)),
	transforms.ToTensor(),
	transforms.Normalize([0.485, 0.456, 0.406],
	                     [0.229, 0.224, 0.225]),
])

# 2. 读取猫狗数据集
train_data = datasets.ImageFolder(
	r"D:/桌面/cat_dog_dataset/cat_dog_dataset/train", transform
)
val_data = datasets.ImageFolder(
	r"D:/桌面/cat_dog_dataset/cat_dog_dataset/val", transform
)

train_loader = DataLoader(train_data, batch_size=8, shuffle=True)
val_loader = DataLoader(val_data, batch_size=8)

# 3. 构建 ResNet18，并把最后一层改成猫狗二分类
weights = ResNet18_Weights.IMAGENET1K_V1
model = models.resnet18(weights=weights)
model.fc = nn.Linear(512, 2)  # 全连接分类层,resnet18固定512，输出由类别决定

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# 4. 设置损失函数和优化器
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# 5. 开始训练
for epoch in range(10):
	model.train()
	total_loss = 0

	for images, labels in train_loader:
		images = images.to(device)
		labels = labels.to(device)

		optimizer.zero_grad()
		logits = model(images)  # 前向计算
		loss = loss_fn(logits, labels)  # 计算误差
		loss.backward()  # 计算梯度
		optimizer.step()  # 更新权重

		total_loss += loss.item()

	model.eval()
	correct = 0

	with torch.no_grad():
		for images, labels in val_loader:
			images = images.to(device)
			labels = labels.to(device)

			logits = model(images)
			predicted = logits.argmax(dim=1)
			correct += (predicted == labels).sum().item()

	accuracy = correct / len(val_data)
	print(f"Epoch {epoch + 1}, Loss: {total_loss:.3f}, Accuracy: {accuracy:.2%}")

torch.save(model.state_dict(), "cat_dog_resnet18.pth")
print("训练完成，权重已保存")
