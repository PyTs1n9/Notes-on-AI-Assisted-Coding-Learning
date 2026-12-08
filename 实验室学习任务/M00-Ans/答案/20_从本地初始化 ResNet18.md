# 20 从本地初始化 ResNet18 · 参考答案

校园快递站派送与异常分流

[对应题目](../../M00-Sub/题目/20_从本地初始化 ResNet18.md) · [答案索引](索引.md)

## 解题思路

先把原始结构和通用权重对上，再按本题类别数换头。用真实小批次验证输出。

## 核心函数

- **名称** `nn.Linear`
- **作用** 把 ResNet18 的最后一层换为题目类别数，保留原头输入维度。
- **本题写法** `model.fc = nn.Linear(model.fc.in_features, class_count)`
- **返回** 一层新的可训练全连接层，被赋给 `model.fc`。
- **常见坑** 本地通用权重尺寸对应原头。先加载，然后才能换头。
- **适用场景** 让预训练分类网络适配自己的类别。

## 参考代码

代码包含本题的入口和核心逻辑。可在 `M00-Ans` 目录下保存为自选文件名运行，或直接用下面的命令。完整源码位置见 [classification.py 第 68 行](../classification.py#L68)。

```python
# 导入本题会用到的 torch。
import torch
# 导入本题会用到的 nn。
from torch import nn
# 导入本题会用到的 models。
from torchvision import models
# 导入本题会用到的 load_json。
from common import load_json
# 导入本题会用到的 local_weight。
from common import local_weight
# 导入本题会用到的 save_json。
from common import save_json
# 导入本题会用到的 work。
from common import work
# 导入本题会用到的 STAGE。
from classification import STAGE
# 导入本题会用到的 class_loader。
from classification import class_loader


# 定义这个步骤的函数 `init_resnet`。
def init_resnet(class_count):
    # 计算或准备 weight_path，供当前步骤继续使用。
    weight_path = local_weight('resnet18-f37072fd.pth')
    # 创建尚未加载参数的标准 ResNet18。
    model = models.resnet18(weights=None)
    # 从可信的本地权重读取参数字典。
    weights = torch.load(weight_path, map_location='cpu', weights_only=True)
    # 原模型头与通用预训练权重尺寸一致，所以此时加载。
    model.load_state_dict(weights)
    # 读取原分类头需要的输入维度。
    in_features = model.fc.in_features
    # 换成能输出本题类别数的线性层。
    model.fc = nn.Linear(in_features, class_count)
    # 把得到的结果返回给调用方。
    return model, weight_path


# 定义这个步骤的函数 `q20`。
def q20():
    # 定位本题的工作目录或成果文件。
    report = load_json(work(STAGE, 'class_data.json'))
    # 计算或准备 names，供当前步骤继续使用。
    names = list(report['class_to_idx'])
    # 计算或准备 (model, weight_path)，供当前步骤继续使用。
    model, weight_path = init_resnet(len(names))
    # 执行这一条操作，参数见下方语句。
    model.eval()
    # 计算或准备 (images, _)，供当前步骤继续使用。
    images, _ = next(iter(class_loader('val')))
    # 开启受控上下文，结束缩进块时自动退出。
    with torch.no_grad():
        # 计算或准备 logits，供当前步骤继续使用。
        logits = model(images)
    # 把当前结果写成便于复核的 UTF-8 JSON。
    save_json(work(STAGE, 'class_model_check.json'), {
        'pretrained_path': weight_path, 'classes': names, 'logits_shape': list(logits.shape),
    })


# 运行第 20 题。
q20()
```

## 运行与实测

在 `M00-Ans` 目录执行 `python run.py 20`。前置要求为第 18–19及本地 ResNet18 权重。

检查批次的类别分数张量形状为 `[8, 3]`。[class_model_check.json](../work/03_dl/class_model_check.json)
