# 人工智能应用技能操作练习题

**项目名称**　食堂备餐与餐盘回收

食堂每天按预约人数备餐。回收时，带剩菜或遗留餐具的餐盘需另行处理。请根据提供的备餐记录和餐盘图像，完成下列任务。

## 一、给定资料

| `exam/` 下的路径 | 内容 |
|---|---|
| `tables/prep_raw.csv` | 备餐原始记录 |
| `tables/shift_contacts.csv` | 值班交接记录 |
| `tables/return_batches.csv` | 餐盘回收批次记录 |
| `vision/augment/` | 6 张待增强图像 |
| `vision/qc/` | 6 张待检查图像及现有标签 |
| `vision/classification/` | 分类数据，分 train、val、test |
| `vision/detection/` | 检测数据。train、val 附标签，test 用于推理 |
| `replay/events.json` | 餐盘识别记录 |
| `weights/resnet18-f37072fd.pth`、`weights/yolov8n.pt` | 预训练权重，由教师在开练前放入工位 |

## 二、操作任务

### 任务一　数据准备

1. 检查运行环境。记录 Python 版本、环境名称或解释器路径、PyTorch 和 torchvision 版本、CUDA 是否可用。分别检查检测训练集、验证集的图像与标签是否配对，记录文件数量。
2. 清理 `prep_raw.csv`。删除完全重复的记录。预约人数超出 0～500 人、气温超出 −20～50 ℃的值置空，原有缺失保留。保留场次编号、备餐量及各字段原单位。记录清洗前的行数、删去的行数，以及各字段的超界值和清洗后的缺失值数量。
3. 处理 `shift_contacts.csv`。联系号码只保留末四位，其余用星号遮盖。人员代号做 SHA-256 哈希，同一代号对应同一哈希值。保留其他字段，分区域统计脱敏前后的记录数和盘数。
4. 对 `augment/` 中的每张原图分别做 +15° 旋转、水平翻转、缩放至 96×96 像素、居中裁切至 96×96 像素。旋转图和翻转图保持原尺寸，四类结果分目录保存。
5. 检查 `qc/` 中的全部标签，补漏框、删多余框，修正类号和明显偏离目标的边界框。提交 YOLO 标签，类号 0 为剩菜（leftover），类号 1 为蓝色餐具（utensil）。无目标的图也要保留对应的空标签文件。

**提交目录**　`submit/01_data_prepare/`

| 成果 | 文件或目录 |
|---|---|
| 环境及数据检查 | `env.txt`、`data_checks.json` |
| 清洗及脱敏 | `prep_clean.csv`、`contacts_masked.csv`、`privacy_check.csv` |
| 图像增强 | `augment/{rotate,flip,resize,crop}/` |
| 标注 | `qc_labels/` |

另交运行脚本。增强图和标签沿用原图主文件名。

### 任务二　基础算法应用

1. **备餐量预测。**使用任务一的 `prep_clean.csv`，以 `bookings`、`rain`、`temp_c`、`event` 为特征，预测 `portions`。训练集与测试集按 80:20 划分，随机种子为 42。使用中位数填补缺失值，并标准化数值特征。填补及标准化所需的统计量从训练集取得。分别训练线性回归和岭回归（alpha=1.0），计算测试集 MAE、RMSE、R²。逐场次保存实际备餐量和两种模型的预测值。
2. **回收批次分组。**使用 `return_batches.csv` 中的 `trays`、`peak_per_min`、`leftover_kg`。先标准化，再用 KMeans 对 K=2～6 分别聚类，计算簇内平方和与轮廓系数，并绘制两项指标随 K 变化的曲线。确定 K 后，保存各批次所属的簇及各簇按原单位计算的特征均值。

**提交目录**　`submit/02_ml/`

| 成果 | 文件 |
|---|---|
| 回归 | `regression_metrics.csv`、`regression_predictions.csv` |
| 聚类 | `cluster_scores.csv`、`cluster_plot.png`、`cluster_members.csv`、`cluster_profiles.csv` |
| 分析 | `analysis.md`，说明回归模型的选择、确定 K 的依据和各簇特点 |

另交运行脚本。

### 任务三　深度学习应用

1. **餐盘分类。**加载本地预训练 ResNet18，训练模型区分 clean（空餐盘）、leftover（有剩菜）、utensil（有蓝色餐具）。训练时使用随机裁剪、翻转和图像归一化。显示训练进度，每轮记录训练损失、验证损失和验证准确率。选择验证准确率最高的一轮保存权重，同分取最早一轮。重新加载该权重，对分类 test 集输出逐图预测、分类报告和混淆矩阵。
2. **剩菜与餐具检测。**检查训练集、验证集和标签类号，编写本机可读取的 YOLO 数据配置。以本地 `yolov8n.pt` 为初始权重训练，保存训练日志和最佳权重。加载最佳权重，对检测 test 目录中的全部图像进行推理。每张图均保存结果图和检测记录。有检出时在图上画框，无检出时保留空记录。

**提交目录**　`submit/03_dl/`

| 成果 | 文件或目录 |
|---|---|
| 分类 | `class_best.pth`、`class_log.csv`、`class_report.csv`、`class_confusion.csv`、`class_predictions.csv` |
| 检测 | `det.yaml`、`det_best.pt`、`det_log.csv`、`det_predictions.json`、`det_rendered/` |

两项均须提交运行脚本。

### 任务四　自选智能应用

食堂回收岗需要按识别结果分流餐盘。任选 A 或 B，编写可在本机启动的程序。可用命令行或本地网页操作。程序须能读取给定记录，也须能直接识别图片。

| 判定条件（按表中顺序判断） | A．剩菜复核 | B．餐具回收 |
|---|---|---|
| 状态不在 clean、leftover、utensil 中，或置信度不是 0～1 的数值 | `invalid` | `invalid` |
| 置信度低于 0.80 | `manual` | `manual` |
| leftover | `inspect_leftover` | `clean_cycle` |
| utensil | `clean_cycle` | `retrieve_utensil` |
| clean | `release` | `release` |

1. **记录回放。**读取 `replay/events.json`，按原顺序输出每条记录的 `id`、`status`、`confidence` 和 `decision`。另按 `decision` 汇总条数。更换同格式输入文件后，程序仍应能运行。
2. **图片识别。**加载任务三训练的分类权重，从分类 test 集选至少 3 张不同的图片，输出每张图的状态、置信度和分流结果。
3. **运行记录。**写明启动方法。记录实际运行的模式、处理条数和图片识别所用的权重路径。

**提交目录**　`submit/04_app/`

提交 `run.md`、启动入口及源代码、`replay_records.csv`、`replay_summary.json`、`live_records.csv`、`run_log.json`。

### 任务五　综合应用分析

在 `submit/05_report/technical_report.md` 中说明所选方案，以及数据从输入到输出的过程。写明清洗和标注结果、回归模型和 K 值的选择、分类最佳轮次及深度学习测试结果、记录回放和图片识别结果。各项结论注明对应的成果文件或表格。选一个实际遇到的错误、局限或边界样本，说明如何改进。

### 任务六　职业素养

在 `submit/06_team/team_log.md` 中写明各成员的分工，记录至少两次实际交接的文件名、交付人、接收人及时间。整理提交目录，按教师通知停止操作并交卷。

