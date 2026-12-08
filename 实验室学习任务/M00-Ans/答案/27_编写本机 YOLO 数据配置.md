# 27 编写本机 YOLO 数据配置 · 参考答案

校园快递站派送与异常分流

[对应题目](../../M00-Sub/题目/27_编写本机 YOLO 数据配置.md) · [答案索引](索引.md)

## 解题思路

正式 YAML 指向原始数据。训练时可以临时复制到独立目录，防止框架在题包写缓存。

## 核心函数

- **名称** `yaml.safe_dump`
- **作用** 把配置字典写入已打开的文本文件 `f`。允许路径用原始中文。
- **本题写法** `yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)`
- **返回** 给出文件对象时，把 YAML 配置文本写入文件。
- **常见坑** `path` 用本机绝对路径；`train`、`val`、`test` 用根目录内的相对路径。
- **适用场景** 把数据、标签结构与检测类别交给框架。

## 参考代码

代码包含本题的入口和核心逻辑。可在 `M00-Ans` 目录下保存为自选文件名运行，或直接用下面的命令。完整源码位置见 [detection.py 第 70 行](../detection.py#L70)。

```python
# 导入本题会用到的 os。
import os
# 导入本题会用到的 yaml。
import yaml
# 导入本题会用到的 DATA。
from common import DATA
# 导入本题会用到的 exam。
from common import exam
# 导入本题会用到的 load_json。
from common import load_json
# 导入本题会用到的 work。
from common import work
# 导入本题会用到的 STAGE。
from detection import STAGE


# 定义这个步骤的函数 `q27`。
def q27():
    # 定位本题的工作目录或成果文件。
    report = load_json(work(STAGE, 'det_label_check.json'))
    # 判断当前输入是否满足下面这个分支的执行条件。
    if report['issues']:
        # 抛出异常，提示这里遇到的输入或状态问题。
        raise ValueError('检测数据核查发现错误，详情见 det_label_check.json。')
    # 定位本套题的原始材料。
    config = {'path': os.path.abspath(exam('vision', 'detection')), 'train': 'images/train',
              'val': 'images/val', 'test': 'images/test', 'names': {0: DATA['a'], 1: DATA['b']}}
    # 为训练声明正式的数据配置文件。
    path = work(STAGE, 'det.yaml')
    # 开启受控上下文，结束缩进块时自动退出。
    with open(path, 'w', encoding='utf-8') as f:
        # 写出有明确类别映射和路径的 YAML。
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    # 开启受控上下文，结束缩进块时自动退出。
    with open(path, encoding='utf-8') as f:
        # 读取刚保存的配置进行校验。
        saved = yaml.safe_load(f)
    # 逐项取出 split，在缩进块中处理。
    for split in ('train', 'val', 'test'):
        # 用根目录和分区相对路径定位实际图片。
        images = os.path.join(saved['path'], saved[split])
        # 判断当前输入是否满足下面这个分支的执行条件。
        if not os.path.isdir(images):
            # 抛出异常，提示这里遇到的输入或状态问题。
            raise FileNotFoundError(images)


# 运行第 27 题。
q27()
```

## 运行与实测

在 `M00-Ans` 目录执行 `python run.py 27`。前置要求为第 26。

已回读三个分区。类号是 `0: damaged` 和 `1: loose_tag`。[det.yaml](../work/03_dl/det.yaml)
