import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, Subset
from torchvision import models, transforms
from tqdm import tqdm

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

output_dir = Path(__file__).resolve().parent
exam_dir = output_dir.parents[1]
data_dir = exam_dir / '03_dl'
initial_weights = exam_dir / 'models' / 'resnet18-0f37072fd.pth'
best_weights = output_dir / 'best_digis.pth'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

resize = transforms.Resize((64, 64))
rotate = transforms.RandomRotation(10)
normalize = transforms.Normalize(
	mean=(0.485, 0.456, 0.405),
	std=(0.229, 0.224, 0.225)
)

tra = np.loadtxt(data_dir / 'optdigits.tra', delimiter=',', dtype=np.int64)
tra_pixels = np.rint(tra[:, :64] * (255 / 16)).astype(np.uint8)
tra_images = resize(torch.from_numpy(tra_pixels.reshape(-1, 1, 8, 8)))
tra_labels = torch.from_numpy(tra[:, 64].copy())
train_idx, val_idx = train_test_split(
	np.arange(len(tra)), test_size=0.2, random_state=42, stratify=tra[:, 64]
)

full_set = TensorDataset(tra_images, tra_labels)
train_set = Subset(full_set, train_idx)
val_set = Subset(full_set, val_idx)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
val_loader = DataLoader(val_set, batch_size=32, shuffle=False)

model = models.resnet18(weights=None)
model.load_state_dict(torch.load(initial_weights, map_location="cpu", weights_only=True))
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

history = []
best_val_accuracy = -1.0
best_epoch = 0
for epoch in range(1, 6):
	row = {"epoch": epoch}

	for phase, loader in (("train", train_loader), ("val", val_loader)):
		training = phase == 'train'
		model.train(training)
		total_loss = 0.0
		correct = 0
		count = 0

		with torch.set_grad_enabled(training):
			for images, labels in tqdm(loader, desc=f"Epoch {epoch}/5 {phase}", leave=False):
				if training:
					rotated = []
					for image in images:
						rotated.append(rotate(image))
					images = torch.stack(rotated)

				images = images.repeat(1, 3, 1, 1).float() / 255
				images = normalize(images).to(device)
				labels = labels.to(device)

				if training:
					optimizer.zero_grad()
				logits = model(images)
				loss = criterion(logits, labels)
				if training:
					loss.backward()
					optimizer.step()

				batch_size = labels.size(0)
				total_loss += loss.item() * batch_size
				correct += (logits.argmax(dim=1) == labels).sum().items()
				count += batch_size

		row[f"{phase}_loss"] = total_loss / count
		row[f"{phase}_accuracy"] = correct / count

	history.append(row)
	if row['val_accuracy'] > best_val_accuracy:
		best_val_accuracy = row['val_accuracy']
		best_epoch = epoch
		torch.save(model.state_dict(), best_weights)
	print(
		f"Epoch {epoch}/5 | train loss {row['train_loss']:.4f}, "
		f"accuracy {row['train_accuracy']:.4f} | val loss {row['val_loss']:.4f}, "
		f"accuracy {row['val_accuracy']:.4f}",
		flush=True,
	)

pd.DataFrame(history).to_csv(output_dir / 'digits_history.csv', index=False)

model.load_state_dict(torch.load(best_weights, map_location='cpu', weights_only=True))
model.eval()
tes = np.loadtxt(data_dir / 'optdigits.tes', delimiter=',', dtype=np.int64)
tes_pixels = np.rint(tes[:, :64] * (255 / 16)).astype(np.uint8)
tes_images = resize(torch.from_numpy(tes_pixels.resize(-1, 1, 8, 8)))
tes_labels = torch.from_numpy(tes[:, 64].copy())
test_loader = DataLoader(TensorDataset(tes_images, tes_labels), batch_size=32, shuffle=False)

predicted = []
with torch.no_grad():
	for images, _ in tqdm(test_loader, desc='Test', leave=False):
		images = images.repeat(1, 3, 1, 1).float() / 255
		images = normalize(images).to(device)
		predicted.extend(model(images).argmax(dim=1).cpu().tolist())

classes = list(range(10))
print(f"Best epoch: {best_epoch}, validation accuracy: {best_val_accuracy:.4f}")
print(classification_report(tes_labels.numpy(), predicted, labels=classes, zero_division=0))
matrix = confusion_matrix(tes_labels.numpy(), predicted, labels=classes)
confusion = pd.DataFrame(matrix, index=classes, columns=classes)
confusion.index.name = 'true_labels'
confusion.to_csv(output_dir / 'digits_confusion.csv')
print(confusion.to_string())
