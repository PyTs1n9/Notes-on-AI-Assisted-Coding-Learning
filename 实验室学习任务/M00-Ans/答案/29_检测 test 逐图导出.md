# 29 检测 test 逐图导出 · 参考答案

校园快递站派送与异常分流

[对应题目](../../M00-Sub/题目/29_检测 test 逐图导出.md) · [答案索引](索引.md)

## 解题思路

一张图写一条记录，也保存一张结果图。检出状态、框坐标和图片名都可追溯。

## 核心函数

- **名称** `YOLO.predict`
- **作用** `source` 是一张图，`conf` 是置信度门槛，`imgsz` 对齐模型输入。
- **本题写法** `model.predict(source=image, conf=0.25, imgsz=128, verbose=False)`
- **返回** 结果列表。单图用第一项，框在该项 `boxes`。
- **常见坑** 框列表为空也保存原图和对应条目。
- **适用场景** 逐图导出检测记录与可视化结果。

## 参考代码

代码包含本题的入口和核心逻辑。可在 `M00-Ans` 目录下保存为自选文件名运行，或直接用下面的命令。完整源码位置见 [detection.py 第 137 行](../detection.py#L137)。

```python
# 导入本题会用到的 os。
import os
# 导入本题会用到的 Image。
from PIL import Image
# 导入本题会用到的 exam。
from common import exam
# 导入本题会用到的 file_names。
from common import file_names
# 导入本题会用到的 save_json。
from common import save_json
# 导入本题会用到的 work。
from common import work
# 导入本题会用到的 STAGE。
from detection import STAGE
# 导入本题会用到的 yolo_library。
from detection import yolo_library


# 定义这个步骤的函数 `q29`。
def q29():
    # 计算或准备 yolo，供当前步骤继续使用。
    yolo = yolo_library()
    # 定位本题的工作目录或成果文件。
    model = yolo(work(STAGE, 'det_best.pt'))
    # 定位本套题的原始材料。
    source = exam('vision', 'detection', 'images', 'test')
    # 定位本题的工作目录或成果文件。
    output = work(STAGE, 'det_rendered')
    # 确保输出目录存在，可以重复运行。
    os.makedirs(output, exist_ok=True)
    # 计算或准备 rows，供当前步骤继续使用。
    rows = []
    # 逐项取出 name，在缩进块中处理。
    for name in file_names(source, '.png'):
        # 将文件夹与文件名拼成路径。
        path = os.path.join(source, name)
        # 开启受控上下文，结束缩进块时自动退出。
        with Image.open(path) as f:
            # 计算或准备 image，供当前步骤继续使用。
            image = f.convert('RGB')
        # 用本地最佳权重推理当前图像。
        results = model.predict(source=image, conf=0.25, imgsz=128, verbose=False)
        # 单张图对应一个推理结果。
        result = results[0]
        # 初始为零检出，正例再附加框。
        detections = []
        # 判断当前输入是否满足下面这个分支的执行条件。
        if result.boxes is not None:
            # 逐项取出 box，在缩进块中处理。
            for box in result.boxes:
                # 计算或准备 class_id，供当前步骤继续使用。
                class_id = int(box.cls.item())
                # 把本次处理的结果添加到列表。
                detections.append({'class_id': class_id, 'class_name': result.names[class_id],
                                   'confidence': float(box.conf.item()), 'xyxy': box.xyxy[0].tolist()})
        # 无框时同样加入逐图记录。
        rows.append({'image': name, 'detections': detections})
        # 获得可直接写盘的框图。
        rendered = result.plot(pil=True)
        # 将文件夹与文件名拼成路径。
        rendered.save(os.path.join(output, name))
    # 把当前结果写成便于复核的 UTF-8 JSON。
    save_json(work(STAGE, 'det_predictions.json'), rows)


# 运行第 29 题。
q29()
```

## 运行与实测

在 `M00-Ans` 目录执行 `python run.py 29`。前置要求为第 28。

测试 14 张，其中 12 张有检出，共 17 框，2 张为空记录。[det_predictions.json](../work/03_dl/det_predictions.json) · [逐图结果图](../work/03_dl/det_rendered)
