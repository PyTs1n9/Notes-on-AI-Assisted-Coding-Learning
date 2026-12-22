from pathlib import Path
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from torchvision.models import ResNet18_Weights
from tqdm import tqdm

base = Path(__file__).resolve().parent
resource_dir = base.parents[2] / '练习资源'
dataset_dir = resource_dir / '花卉分类'
weight_path = resource_dir / '预训练权重' / 'resnet18-f37072fd.pth'
output_dir = base
output_dir.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
default = ResNet18_Weights.DEFAULT.transforms()

train_transform = transforms.Compose([
	transforms.RandomResizedCrop(224),
	transforms.RandomHorizontalFlip(),
	transforms.ToTensor(),
	transforms.Normalize(default.mean, default.std)
])

train_data = datasets.ImageFolder(dataset_dir, transform=train_transform)
val_data = datasets.ImageFolder(dataset_dir, transform=default)

train_indices, val_indices = train_test_split(
	range(len(train_data)),
	test_size=0.2,
	random_state=42,
	stratify=train_data.targets
)

train_loader = DataLoader(Subset(train_data, train_indices), batch_size=32, shuffle=True)
val_loader = DataLoader(Subset(val_data, val_indices), batch_size=32)

model = models.resnet18(weights=None)
model.load_state_dict(
	torch.load(weight_path, map_location='cpu', weights_only=True)
)

model.requires_grad_(False)
model.fc = nn.Linear(model.fc.in_features, len(train_data.classes))
model.to(device)
model.eval()

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
epochs = 5
best_acc = -1.0
history = []

for epoch in range(1, epochs + 1):
	metrics = {}

	for phase, loader in (('train', train_loader), ('val', val_loader)):
		training = phase == "train"
		model.fc.train(training)
		total_loss = 0
		correct = 0

		with torch.set_grad_enabled(training):
			for images, labels in tqdm(
					loader, desc=f"第 {epoch} / {epochs} 轮 {phase}", leave=False
			):
				images = images.to(device)
				labels = labels.to(device)

				if training:
					optimizer.zero_grad()
				logits = model(images)
				loss = loss_fn(logits, labels)

				if training:
					loss.backward()
					optimizer.step()

				total_loss += loss.item() * labels.size(0)
				correct += (logits.argmax(dim=1) == labels).sum().item()

		count = len(loader.dataset)
		metrics[phase] = total_loss / count, correct / count

	train_loss, train_acc = metrics['train']
	val_loss, val_acc = metrics['val']
	history.append((epoch, train_loss, train_acc, val_loss, val_acc))

	print(
		f"第 {epoch}/{epochs} 轮 | "
		f"训练损失 {train_loss:.4f}，准确率 {train_acc:.2%} | "
		f"验证损失 {val_loss:.4f}，准确率 {val_acc:.2%}"
	)

	if val_acc > best_acc:
		best_acc = val_acc
		torch.save(model.state_dict(), output_dir / "best_resnet18.pth")

# 训练结束后统一写入 CSV。
history_path = output_dir / "resnet18_history.csv"

with history_path.open("w", encoding="utf-8-sig", newline="") as file:
	file.write("epoch,train_loss,train_acc,val_loss,val_acc\n")

	for epoch, train_loss, train_acc, val_loss, val_acc in history:
		file.write(f"{epoch},{train_loss},{train_acc},{val_loss},{val_acc}\n")

print(f"最佳验证准确率 {best_acc:.2%}")
print(f"训练记录已保存到 {history_path}")
