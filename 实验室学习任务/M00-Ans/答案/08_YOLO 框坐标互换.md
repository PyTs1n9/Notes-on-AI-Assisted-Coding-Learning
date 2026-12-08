# 08 YOLO 框坐标互换 · 参考答案

校园快递站派送与异常分流

[对应题目](../../M00-Sub/题目/08_YOLO 框坐标互换.md) · [答案索引](索引.md)

## 解题思路

先用中心加减半框宽高得到角点，再用实际图宽高换算。反向求中点和边长，归一化即可。

## 核心函数

- **名称** `Image.Image.size`
- **作用** 获取图像的宽和高。它是属性，无需参数。
- **本题写法** `width, height = image.size`
- **返回** 宽、高两个整数。
- **常见坑** 归一化横坐标用宽，纵坐标用高，非方形输入可暴露换错。
- **适用场景** 把框的相对位置还原为图上的像素位置。

## 参考代码

代码包含本题的入口和核心逻辑。可在 `M00-Ans` 目录下保存为自选文件名运行，或直接用下面的命令。完整源码位置见 [prepare.py 第 143 行](../prepare.py#L143)。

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
from prepare import STAGE
# 导入本题会用到的 read_label_file。
from prepare import read_label_file


# 定义这个步骤的函数 `to_pixels`。
def to_pixels(normalized, width, height):
    # 解包中心横纵坐标以及宽高。
    cx, cy, w, h = normalized
    # 中心向左减半框宽后乘图宽。
    left = (cx - w / 2) * width
    # 中心向上减半框高后乘图高。
    top = (cy - h / 2) * height
    # 计算右边界的像素横坐标。
    right = (cx + w / 2) * width
    # 计算下边界的像素纵坐标。
    bottom = (cy + h / 2) * height
    # 把得到的结果返回给调用方。
    return [left, top, right, bottom]


# 定义这个步骤的函数 `to_yolo`。
def to_yolo(corners, width, height):
    # 计算或准备 (left, top, right, bottom)，供当前步骤继续使用。
    left, top, right, bottom = corners
    # 把得到的结果返回给调用方。
    return [(left + right) / (2 * width), (top + bottom) / (2 * height),
            (right - left) / width, (bottom - top) / height]


# 定义这个步骤的函数 `q08`。
def q08():
    # 定位本套题的原始材料。
    labels = exam('vision', 'detection', 'labels', 'train')
    # 逐项取出 name，在缩进块中处理。
    for name in file_names(labels, '.txt'):
        # 将文件夹与文件名拼成路径。
        rows = read_label_file(os.path.join(labels, name))
        # 判断当前输入是否满足下面这个分支的执行条件。
        if not rows:
            # 开始处理下一项。
            continue
        # 计算或准备 image_name，供当前步骤继续使用。
        image_name = os.path.splitext(name)[0] + '.png'
        # 开启受控上下文，结束缩进块时自动退出。
        with Image.open(exam('vision', 'detection', 'images', 'train', image_name)) as image:
            # 计算或准备 class_id，供当前步骤继续使用。
            class_id = int(rows[0][0])
            # 计算或准备 label，供当前步骤继续使用。
            label = [float(item) for item in rows[0][1:]]
            # 计算或准备 pixels，供当前步骤继续使用。
            pixels = to_pixels(label, image.width, image.height)
            # 计算或准备 normalized，供当前步骤继续使用。
            normalized = to_yolo(pixels, image.width, image.height)
        # 把当前结果写成便于复核的 UTF-8 JSON。
        save_json(work(STAGE, 'box_demo.json'), {
            'image': image_name, 'class_id': class_id, 'label': label,
            'pixel_xyxy': pixels, 'roundtrip': normalized,
        })
        # 把得到的结果返回给调用方。
        return
    # 抛出异常，提示这里遇到的输入或状态问题。
    raise ValueError('训练标签中找不到非空的一行。')


# 运行第 08 题。
q08()
```

## 运行与实测

在 `M00-Ans` 目录执行 `python run.py 08`。可直接运行本题。

样本是 `parcel_train_001.png`，来回换算结果与原标签在容差内一致。[box_demo.json](../work/01_data_prepare/box_demo.json)
