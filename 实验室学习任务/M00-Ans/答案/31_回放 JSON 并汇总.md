# 31 回放 JSON 并汇总 · 参考答案

校园快递站派送与异常分流

[对应题目](../../M00-Sub/题目/31_回放 JSON 并汇总.md) · [答案索引](索引.md)

## 解题思路

更换输入时仍只依赖相同 JSON 格式。输出顺序随输入，汇总条数与逐条记录总数相同。

## 核心函数

- **名称** `collections.Counter`
- **作用** 每处理一条给对应决策加一；`totals` 由 `Counter()` 构造。
- **本题写法** `totals[decision] += 1`
- **返回** 计数保存在以决策名为键的计数器里。
- **常见坑** 汇总是另一个产物，不能因此改变原记录顺序。
- **适用场景** 逐条保存回放的同时计算各决策的次数。

## 参考代码

代码包含本题的入口和核心逻辑。可在 `M00-Ans` 目录下保存为自选文件名运行，或直接用下面的命令。完整源码位置见 [app.py 第 63 行](../app.py#L63)。

```python
# 导入本题会用到的 os。
import os
# 导入本题会用到的 Counter。
from collections import Counter
# 导入本题会用到的 DATA。
from common import DATA
# 导入本题会用到的 SUB。
from common import SUB
# 导入本题会用到的 exam。
from common import exam
# 导入本题会用到的 load_json。
from common import load_json
# 导入本题会用到的 save_json。
from common import save_json
# 导入本题会用到的 work。
from common import work
# 导入本题会用到的 STAGE。
from app import STAGE
# 导入本题会用到的 decide。
from app import decide
# 导入本题会用到的 write_csv。
from app import write_csv


# 定义这个步骤的函数 `run_replay`。
def run_replay(input_path, scheme):
    # 按传入路径读取回放数据。
    events = load_json(input_path)
    # 判断当前输入是否满足下面这个分支的执行条件。
    if not isinstance(events, list):
        # 抛出异常，提示这里遇到的输入或状态问题。
        raise ValueError('回放 JSON 的最外层应为记录列表。')
    # 计算或准备 rows，供当前步骤继续使用。
    rows = []
    # 计算或准备 totals，供当前步骤继续使用。
    totals = Counter()
    # 顺着 JSON 列表的原始顺序处理。
    for event in events:
        # 计算或准备 status，供当前步骤继续使用。
        status = event['status']
        # 计算或准备 confidence，供当前步骤继续使用。
        confidence = event['confidence']
        # 每条记录使用同一个规则函数。
        decision = decide(status, confidence, scheme)
        # 把本次处理的结果添加到列表。
        rows.append({'id': event['id'], 'status': status, 'confidence': confidence, 'decision': decision})
        # 单独累计各项分流决策。
        totals[decision] += 1
    # 计算或准备 fields，供当前步骤继续使用。
    fields = ['id', 'status', 'confidence', 'decision']
    # 定位本题的工作目录或成果文件。
    write_csv(work(STAGE, 'replay_records.csv'), fields, rows)
    # 把当前结果写成便于复核的 UTF-8 JSON。
    save_json(work(STAGE, 'replay_summary.json'), dict(totals))
    # 把得到的结果返回给调用方。
    return len(rows)


# 定义这个步骤的函数 `q31`。
def q31():
    # 定位本套题的原始材料。
    original = exam('replay', 'events.json')
    # 将文件夹与文件名拼成路径。
    alternate = os.path.join(SUB, DATA['replay_alt'])
    # 计算或准备 alt_count，供当前步骤继续使用。
    alt_count = run_replay(alternate, 'A')
    # 计算或准备 main_count，供当前步骤继续使用。
    main_count = run_replay(original, 'A')
    # 把当前结果写成便于复核的 UTF-8 JSON。
    save_json(work(STAGE, 'replay_input_checks.json'), {'main_count': main_count, 'extra_count': alt_count})
    # 在终端输出当前步骤的结果。
    print('回放记录数，主输入', main_count, '更换输入', alt_count)


# 运行第 31 题。
q31()
```

## 运行与实测

在 `M00-Ans` 目录执行 `python run.py 31`。可直接运行本题。

按 A 回放主文件 16 条，补充文件 7 条。[replay_records.csv](../work/04_app/replay_records.csv) · [replay_summary.json](../work/04_app/replay_summary.json)
