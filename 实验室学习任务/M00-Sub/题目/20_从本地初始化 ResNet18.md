# 20 从本地初始化 ResNet18

03 深度学习 · 校园快递站派送与异常分流

## 练习目标

预训练权重与替换分类头。

## 给定材料

可信本地 `resnet18-f37072fd.pth`、第 18 题的 `class_data.json`、第 19 题的一个批次。

## 任务

先构建原形状的 ResNet18 并读入本地预训练权重，再把输出层换成与本题类别数一致的线性层。用一个小批次检查输出形状，并记录权重实际位置。

## 交付

`work/03_dl/class_model_check.json`，记 `pretrained_path`、`classes`、`logits_shape`。

## 验收点

输出每张图三项原始分数，顺序对齐类别映射。读入本地权重的步骤成功。

## 卡住时再看

可查 `resnet18`、`torch.load`、`load_state_dict`、`torch.nn.Linear`。 建议约 20–40 行核心代码。导入、路径和输出排版不计。

## 我的作答 / 疑问

[返回题目索引](索引.md)
