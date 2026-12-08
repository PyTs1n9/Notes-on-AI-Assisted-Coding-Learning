import torch
from torchvision.models import resnet18, ResNet18_Weights

# 1. 加载 ResNet18 及预训练权重
weights = ResNet18_Weights.IMAGENET1K_V1
model = resnet18(weights=weights)
model.eval()

# 2. 获取全部权重
state_dict = model.state_dict()
print(state_dict.keys())

# 3. 获取指定层权重
conv1_weight = model.conv1.weight.data
fc_weight = model.fc.weight.data
print(conv1_weight.shape)  # torch.Size([64, 3, 7, 7])
print(fc_weight.shape)     # torch.Size([1000, 512])

# 4. 保存权重
torch.save(state_dict, "resnet18_weights.pth")

# 5. 重新加载权重
new_model = resnet18(weights=None)
new_model.load_state_dict(torch.load("resnet18_weights.pth", weights_only=True))

# 6. 导出为 NumPy 数组
conv1_numpy = conv1_weight.cpu().numpy()
