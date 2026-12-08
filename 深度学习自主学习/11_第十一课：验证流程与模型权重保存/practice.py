import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader


class SmallClassifier(nn.Module):
	def __init__(self):
		super().__init__()
		self.hidden = nn.Linear(2, 4)
		self.activation = nn.ReLU()
		self.output = nn.Linear(4, 2)

	def forward(self, inputs):
		hidden = self.hidden(inputs)
		activated = self.activation(hidden)
		return self.output(activated)


model = SmallClassifier()

data = torch.load(
	r'D:\Code\Python\人工智能基础\深度学习自主学习\11_第十一课：验证流程与模型权重保存\practice_fixture.pt',
	weights_only=True,
	map_location='cpu'
)

# model_A = list(data['candidates'].keys())[0]
# weights_A = data['candidates'][model_A]
val_dataset = TensorDataset(data['val_features'], data['val_targets'])
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, drop_last=False)

best_name = None
best_acc = float('-inf')
best_avg_loss = float('inf')

for _ in data['candidates']:
	weights = data['candidates'][_]
	model.load_state_dict(weights, strict=True)

	model.eval()
	loss_fn = nn.CrossEntropyLoss()

	total_loss = 0
	total = 0
	correct = 0
	batch_loss_sum = 0

	with torch.no_grad():
		for features, targets in val_loader:
			logits = model(features)
			pred = logits.argmax(dim=1)
			correct += (pred == targets).sum().item()
			total += targets.size(0)
			loss = loss_fn(logits, targets)
			total_loss += loss.item() * len(targets)
			batch_loss_sum += loss.item()

	acc = correct / total
	avg_loss = total_loss / len(val_dataset)
	avg_batch_loss = batch_loss_sum / len(val_loader)

	print(f'{_} 总损失：{total_loss}')
	print(f'{_} 验证平均损失：{avg_loss}')
	print(f'{_} 按批次平均损失：{avg_batch_loss}')
	print(f'{_} 样本总数：{total}')
	print(f'{_} 预测正确数：{correct}')
	print(f'{_} 准确率：{acc:.2%}')
	print()

	if acc > best_acc or (acc == best_acc and avg_loss < best_avg_loss):
		best_name = _
		best_acc = acc
		best_avg_loss = avg_loss


print(f'最佳候选：{best_name}')
print(f'最佳准确率：{best_acc:.2%}')
print(f'最佳按样本平均损失：{best_avg_loss}')

weights = data['candidates'][best_name]
model.load_state_dict(weights, strict=True)
torch.save(model.state_dict(),'practice_best.pt')


# weights_A = data['candidates']['A']
# model.load_state_dict(weights_A, strict=True)
#
# val_dataset = TensorDataset(data['val_features'], data['val_targets'])
# val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, drop_last=False)
# print(val_dataset.tensors[0].shape, val_dataset.tensors[1].shape)
#
# model.eval()
# loss_fn = nn.CrossEntropyLoss()
#
# total_loss = 0
# total = 0
# correct = 0
#
# with torch.no_grad():
# 	for features, targets in val_loader:
# 		logits = model(features)
# 		pred = logits.argmax(dim=1)
# 		correct += (pred == targets).sum().item()
# 		total += targets.size(0)
# 		loss = loss_fn(logits, targets)
# 		total_loss += loss.item() * len(targets)
# acc = correct / total
# avg_loss = total_loss / len(val_dataset)
# print('总损失', total_loss)
# print('验证平均损失', avg_loss)
# print('样本总数', total)
# print('预测正确数', correct)
# print('准确率', acc)


# print('字段名称: ', list(data.keys()))
# # 字段名称： ['val_features', 'val_targets', 'test_features', 'test_targets', 'candidates']
# print('验证特征形状: ', data['val_features'].shape)
# print('验证标签形状: ', data['val_targets'].shape)
# print('测试特征形状: ', data['test_features'].shape)
# print('测试标签形状: ', data['test_targets'].shape)
# print('候选模型名称: ', data['candidates'].keys())
# print('A的权重: ', weights_A)
