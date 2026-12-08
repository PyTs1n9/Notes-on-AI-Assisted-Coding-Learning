# 28 从本地权重训练 YOLO · 参考答案

校园快递站派送与异常分流

[对应题目](../../M00-Sub/题目/28_从本地权重训练 YOLO.md) · [答案索引](索引.md)

## 解题思路

从本机预训练权重开始，在 train 上训练，用 val 选择框架记录的最佳权重并保留日志。

## 核心函数

- **名称** `YOLO.train`
- **作用** `data` 指 YAML，`epochs` 控制轮次，`imgsz` 是输入尺寸，`device` 选设备。
- **本题写法** `model.train(data=yaml_path, epochs=epochs, imgsz=128, batch=8, device=device, workers=0)`
- **返回** 训练状态及指标。训练目录含 `results.csv` 和 `weights/best.pt`。
- **常见坑** 通过真实 `.pt` 初始化；框架缓存落在数据副本，原图保持可复用。
- **适用场景** 从本地预训练权重启动检测训练。

## 参考代码

代码包含本题的入口和核心逻辑。可在 `M00-Ans` 目录下保存为自选文件名运行，或直接用下面的命令。完整源码位置见 [detection.py 第 108 行](../detection.py#L108)。

```python
# 导入本题会用到的 os。
import os
# 导入本题会用到的 shutil。
import shutil
# 导入本题会用到的 tempfile。
import tempfile
# 导入本题会用到的 yaml。
import yaml
# 导入本题会用到的 local_weight。
from common import local_weight
# 导入本题会用到的 save_json。
from common import save_json
# 导入本题会用到的 work。
from common import work
# 导入本题会用到的 STAGE。
from detection import STAGE
# 导入本题会用到的 yolo_library。
from detection import yolo_library


# 定义这个步骤的函数 `q28`。
def q28():
    # 载入这个步骤需要的模块或组件。
    import torch
    # 计算或准备 yolo，供当前步骤继续使用。
    yolo = yolo_library()
    # 读取本地通用预训练权重路径。
    initial_weights = local_weight('yolov8n.pt')
    # 开启受控上下文，结束缩进块时自动退出。
    with open(work(STAGE, 'det.yaml'), encoding='utf-8') as f:
        # 计算或准备 config，供当前步骤继续使用。
        config = yaml.safe_load(f)
    # 计算或准备 device，供当前步骤继续使用。
    device = 0 if torch.cuda.is_available() else 'cpu'
    # 计算或准备 epochs，供当前步骤继续使用。
    epochs = int(os.getenv('M_SUB_DET_EPOCHS', '12'))
    # 判断当前输入是否满足下面这个分支的执行条件。
    if epochs < 1:
        # 抛出异常，提示这里遇到的输入或状态问题。
        raise ValueError('检测轮数必须大于 0。')
    # 提取临时副本给 Ultralytics 写 .cache，正式 det.yaml 仍指向原始材料。
    # 开启受控上下文，结束缩进块时自动退出。
    with tempfile.TemporaryDirectory(prefix='det_train_', dir=work(STAGE)) as scratch:
        # 将文件夹与文件名拼成路径。
        data_dir = os.path.join(scratch, 'dataset')
        # 执行这一条操作，参数见下方语句。
        shutil.copytree(config['path'], data_dir)
        # 计算或准备 config['path']，供当前步骤继续使用。
        config['path'] = data_dir
        # 将文件夹与文件名拼成路径。
        yaml_path = os.path.join(scratch, 'det_train.yaml')
        # 开启受控上下文，结束缩进块时自动退出。
        with open(yaml_path, 'w', encoding='utf-8') as f:
            # 执行这一条操作，参数见下方语句。
            yaml.safe_dump(config, f, allow_unicode=True)
        # 构造从预训练开始的 YOLO 模型。
        model = yolo(initial_weights)
        # 执行这一条操作，参数见下方语句。
        model.train(data=yaml_path, epochs=epochs, imgsz=128, batch=8, device=device,
                    workers=0, seed=42, amp=False, plots=False, project=scratch, name='run',
                    close_mosaic=0, mosaic=0.0, cache=False)
        # 训练结束后找实际运行目录。
        run_dir = model.trainer.save_dir
        # 按题设命名交付真实训练记录。
        shutil.copy2(os.path.join(run_dir, 'results.csv'), work(STAGE, 'det_log.csv'))
        # 复制该次训练的最佳权重。
        shutil.copy2(model.trainer.best, work(STAGE, 'det_best.pt'))
    # 把当前结果写成便于复核的 UTF-8 JSON。
    save_json(work(STAGE, 'det_train_info.json'), {'initial_weights': initial_weights,
              'epochs_requested': epochs, 'device': str(device), 'imgsz': 128})


# 运行第 28 题。
q28()
```

## 运行与实测

在 `M00-Ans` 目录执行 `python run.py 28`。前置要求为第 27及本地 YOLOv8n 权重。

以 `yolov8n.pt` 为初始权重，实跑 12 轮。[det_log.csv](../work/03_dl/det_log.csv) · [det_best.pt](../work/03_dl/det_best.pt)
