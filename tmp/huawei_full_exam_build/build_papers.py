"""Build six full-scope short papers, solve and run them in isolation, then verify ZIPs."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from paper_core import fmt
from papers_j_s import EZ, EZ_DATA, S02, S02_DATA
from papers_q_r import Q03, Q03_DATA, R04, R04_DATA
from papers_v_w import V05, V05_DATA, W06, W06_DATA

BASE = Path(__file__).resolve().parent
REPO = BASE.parents[1]
STAGE = BASE / 'payload'
PRACTICE = Path('D:/Code/HuaWeiBei')
RAW = PRACTICE / 'dataset/student-mat.csv'
MODEL = PRACTICE / 'model/qwen2-0_5b-instruct-q4_k_m.gguf'
PY = Path('D:/Conda_envs/envs/BaiQing3.10AI/python.exe')
ENV = {k: v for k, v in os.environ.items() if k.upper() != 'PYTHONPATH'}
ENV.update(MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1')
TOKEN = re.compile(r'__[JSQRVW]\d\d_\d\d__')
POINTS = ((5, 5, 5), (5, 5, 5), (6, 7, 7), (6, 7, 7), (5, 5, 5), (5, 5, 5))
MINUTES = (7, 8, 10, 13, 11, 11)
MODULES = ('公布样题任务一 §2–6（第 1–2 页）', '公布样题任务二 §7–10（第 3–4 页）',
           '赛项规程第三节第 3 项（特征工程与数据集划分）', '赛项规程第三节第 4 项（分类建模与评估）',
           '赛项规程第三节第 4–5 项（评估、调优或风险画像）', '赛项规程第三节第 6 项（离线报告生成）')
PAPERS = {
    '试题ez': ('J', 'ez', '原始数据代码填空简版', '分层与标准化、逻辑回归、阈值与混淆矩阵', '加载 GGUF、单轮聊天、提取文本', EZ, EZ_DATA),
    '试题new': ('S', '02', '试题new／原赛前样题简版 02', '独热未知类别、逻辑回归对比 LightGBM、增益排名', '构造 system / user 消息与传入画像', S02, S02_DATA),
    '试题03': ('Q', '03', '原赛前样题简版 03', '三路分层、预算约束下选阈值、高风险名单', '两行格式核验与规则回退', Q03, Q03_DATA),
    '试题04': ('R', '04', '原赛前样题简版 04', '折内预处理与网格搜索、跨进程重载、分校漏报', '请求 JSON、核对字段与编号', R04, R04_DATA),
    '试题05': ('V', '05', '原赛前样题简版 05', '只用训练集拟合填补、类别权重、漏报错例筛查', '加载一次模型并分别生成两份建议', V05, V05_DATA),
    '试题06': ('W', '06', '原赛前样题简版 06', '剔除泄漏特征、验证集选双模型、冻结阈值并出画像', '程序保留真实数值，模型填写建议', W06, W06_DATA),
}


def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + '\n', encoding='utf-8', newline='\n')


def get(path):
    return path.read_text(encoding='utf-8')


def json_text(data):
    return json.dumps(data, ensure_ascii=False, indent=2)


def pack(root, output):
    paths = sorted(root.rglob('*'))
    with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
        for path in paths:
            if path.is_file():
                archive.write(path, path.relative_to(root).as_posix())
    with ZipFile(output) as archive:
        assert archive.testzip() is None
        assert sorted(archive.namelist()) == sorted(path.relative_to(root).as_posix() for path in paths if path.is_file())
        assert all(archive.read(name) == (root / name).read_bytes() for name in archive.namelist())


def qnames(prefix):
    return [f'{prefix}{i:02}' for i in range(1, 7)]


def codes(q):
    return [f'__{q}_{i:02}__' for i in range(1, 4)]


def paper_name(entry):
    return f'华为杯全流程简版模拟卷{entry[1]}'


def write_student(alias, entry):
    prefix, serial, predecessor, _, _, tasks, fixtures = entry
    name = paper_name(entry)
    base = STAGE / alias
    questions = base / '试题'
    answers = base / '标准答案'
    fixture_lines = []
    for file, value in fixtures.items():
        text = value if isinstance(value, str) else json_text(value)
        put(questions / 'data' / file, text)
        put(answers / 'data' / file, text)
        task = tasks[int(file[1:3]) - 1]
        fixture_lines.append(f'| [{file}](data/{file}) | {file[:3]} | {task.variation} |')

    given = '\n'.join(f'| [{q}](作答/{q}.py) | {task.title} | 3 | {sum(points)} | {minute} 分钟 |'
                      for q, task, points, minute in zip(qnames(prefix), tasks, POINTS, MINUTES))
    intro = f'''# {name}｜代码填空

**6 道独立实操题 · 18 空 · 100 分 · 建议 60 分钟**

沿用{predecessor}的短卷格式。每题 3 空。把编号占位符整段替换成代码，用 `BaiQing3.10AI` 运行当前脚本。各题可按任意顺序完成，输出位于 `作答/outputs/`。等效且满足题意的写法同样计分。

- 原始数据路径为 `D:/Code/HuaWeiBei/dataset/student-mat.csv`，脚本只读使用。输入中的模拟核验样例由本卷提供。
- 第 6 题在 CPU 上离线调用本机 `D:/Code/HuaWeiBei/model/qwen2-0_5b-instruct-q4_k_m.gguf`。模型措辞可能变化，按本题的结构和产物验收。其余题可先独立运行。
- 前两题沿用公布样题相关口径。后续机器学习与离线调用题依据赛项规程能力范围编制，特征、切分、参数、阈值和格式按本卷约定。表中时长和分值用于模拟练习。
- 学业预警中 `G3` 小于 10 为高风险正类。建模题使用脚本给定的原表特征或相应的衍生特征，可以直接读原表，不需要前题的清洗产物。概率比较使用原始精度。

| 题号 | 任务 | 空位 | 分值 | 建议用时 |
| --- | --- | ---: | ---: | ---: |
{given}
| 合计 | | 18 | 100 | 60 分钟 |
'''
    sections = [intro]
    for q, task, points in zip(qnames(prefix), tasks, POINTS):
        blank = fmt(task.code)
        assert len(task.holes) == 3, q
        for i, code in enumerate(codes(q), 1):
            marker = f'@{i}@'
            assert blank.count(marker) == 1, (q, marker)
            blank = blank.replace(marker, code)
        assert '@@' not in blank and TOKEN.findall(blank) == codes(q), q
        ast.parse(blank, filename=f'{q}.py')
        put(questions / '作答' / f'{q}.py', f'# {q} {task.title}\n' + blank)
        rows = '\n'.join(f'| `{mark}` | {hole[0]} | {point} |' for mark, hole, point in zip(codes(q), task.holes, points))
        sections.append(f'''## {q} {task.title}（{sum(points)} 分）

**输入**为{task.source}。

{task.prompt}

| 空位 | 要补的内容 | 分值 |
| --- | --- | ---: |
{rows}

**验收产物**为{task.outputs}
''')
    cases = '\n'.join(fixture_lines)
    mapping = '\n'.join(f'| {q} | {module} |' for q, module in zip(qnames(prefix), MODULES))
    sections.append(f'''## 模拟核验样例

| 文件 | 题号 | 验收场景 |
| --- | --- | --- |
{cases}

## 出题依据

| 题号 | 对应范围 |
| --- | --- |
{mapping}

- 《公布样题1&2.pdf》，第 1–4 页，原件在 `D:/桌面/公布样题1&2.pdf`。
- 《赛项规程》，第三节「竞赛内容」，原件在 `D:/桌面/华为杯比赛/赛项规程.pdf`。
- `student-mat.csv` 与 Qwen2 GGUF 来自已准备的本机练习资源。随卷小表与画像为自制模拟核验数据。
''')
    put(questions / f'{name}.md', '\n'.join(sections))


def solve(source, q, task):
    assert TOKEN.findall(source) == codes(q), q
    for code, (_, value) in zip(codes(q), task.holes):
        assert source.count(code) == 1, code
        source = source.replace(code, value)
    assert not TOKEN.search(source), q
    ast.parse(source, filename=q)
    return source


def execute(item):
    q, script = item
    run = subprocess.run([str(PY), '-E', '-B', '-X', 'utf8', str(script)], cwd=script.parent,
                         env=ENV, capture_output=True, text=True, encoding='utf-8', timeout=150)
    if run.returncode or not run.stdout.strip():
        raise RuntimeError(f'{q} exit={run.returncode}\n{run.stdout}\n{run.stderr}')
    print(q, 'exit=0', flush=True)
    return q, {'stdout': run.stdout.rstrip(), 'stderr': run.stderr.rstrip()}


def run_tasks(items):
    assert len(items) == 36
    shuffled = sorted(items, key=lambda item: (int(item[0][1:]) not in (6, 4), -int(item[0][1:]), item[0]))
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(execute, shuffled))


def prepare_runs():
    scripts = []
    for alias, entry in PAPERS.items():
        write_student(alias, entry)
        base = STAGE / alias
        for file in (base / '试题/data').iterdir():
            target = BASE / 'run/data' / file.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
        for q, task in zip(qnames(entry[0]), entry[-2]):
            path = f'{q}.py'
            reference = solve(get(base / '试题/作答' / path), q, task)
            put(base / '标准答案/参考实现' / path, reference)
            run_file = BASE / 'run' / q / path
            put(run_file, reference)
            scripts.append((q, run_file))
    return scripts


def document_answers(alias, entry, results):
    _, _, predecessor, _, _, tasks, _ = entry
    base = STAGE / alias
    answers = base / '标准答案'
    evidence = answers / '实跑证据'
    focus = {'J': ((3,), (2, 3), (2, 3), (3,), (2, 3), (2, 3)),
             'S': ((2, 3), (1, 2, 3), (1,), (1, 3), (1, 3), (1, 2)),
             'Q': ((3,), (1, 3), (1, 3), (2, 3), (2, 3), (1, 3)),
             'R': ((3,), (2, 3), (1, 2), (1, 2, 3), (3,), (2, 3)),
             'V': ((1, 2, 3), (3,), (2, 3), (1, 3), (1, 3), (2,)),
             'W': ((2, 3), (2, 3), (1, 2), (1, 2, 3), (1, 3), (1, 2, 3))}[entry[0]]
    sections = [f'''# {paper_name(entry)}｜标准答案

参考答案按每空给分。符合题意、能运行并通过相同验收的等效写法同样计分。`BaiQing3.10AI` 实跑采用随卷脚本、原始 CSV 和本机 GGUF。实际模型回复和回退状态见证据文件，措辞随运行条件而变化。

## 相对对照卷的变化

对照依据为{predecessor}及前几卷考点。同一类题的考查判断见下表。

| 题号 | 本卷新增或改变的判断 | 落到空位 |
| --- | --- | --- |
''' + '\n'.join(f'| {q} | {t.variation} | {", ".join(f"`{codes(q)[i - 1]}`" for i in targets)} |'
                for q, t, targets in zip(qnames(entry[0]), tasks, focus))]
    log = [f'{paper_name(entry)} | 解释器 {PY}', '逐空还原后每题单独运行。以下为首次运行的实际输出。']
    for q, task, points in zip(qnames(entry[0]), tasks, POINTS):
        result = results[q]
        logged = result['stdout']
        log.append(f'\n[{q}] exit=0\n{logged}')
        if result['stderr']:
            log.append(f'[{q} stderr]\n{result["stderr"]}')
        rows = '\n'.join(f'| `{code}` | `{hole[1].replace("|", "&#124;")}` | {hole[0]} | {point} |'
                         for code, hole, point in zip(codes(q), task.holes, points))
        sections.append(f'''## {q} {task.title}（{sum(points)} 分）

| 空位 | 参考写法 | 给分点 | 分值 |
| --- | --- | --- | ---: |
{rows}

[完整脚本](参考实现/{q}.py)

```text
{logged}
```
''')
        source = BASE / 'run' / q / 'outputs'
        for artifact in sorted(source.iterdir()) if source.exists() else []:
            if artifact.suffix == '.joblib':
                continue
            evidence.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(artifact, evidence / artifact.name)
    sections.append('完整终端记录和输出样例见 [实跑证据](实跑证据/运行记录.txt)。')
    put(evidence / '运行记录.txt', '\n'.join(log))
    put(answers / f'{paper_name(entry)}_标准答案.md', '\n\n'.join(sections))


def verify_packs(results):
    reruns = []
    for alias, entry in PAPERS.items():
        base = STAGE / alias
        document_answers(alias, entry, results)
        name = paper_name(entry)
        pair = [('试题', f'{name}_试题.zip'), ('标准答案', f'{name}_标准答案.zip')]
        archive_base = BASE / 'unpacked' / alias
        for branch, filename in pair:
            pack(base / branch, base / filename)
            target = archive_base / branch
            with ZipFile(base / filename) as archive:
                if branch == '试题':
                    assert {Path(member).parts[0] for member in archive.namelist()} == {f'{name}.md', '作答', 'data'}
                    assert not any(word in name for name in archive.namelist() for word in ('参考实现', '标准答案', '实跑证据', 'outputs'))
                archive.extractall(target)
        for file in (archive_base / '试题/data').iterdir():
            assert file.read_bytes() == (archive_base / '标准答案/data' / file.name).read_bytes(), file
        for q, task in zip(qnames(entry[0]), entry[-2]):
            scaffold = archive_base / '试题/作答' / f'{q}.py'
            reference = archive_base / '标准答案/参考实现' / f'{q}.py'
            regenerated = solve(get(scaffold), q, task)
            assert regenerated.encode('utf-8') == reference.read_bytes(), q
            put(scaffold, regenerated)
            reruns.append((q, scaffold))
    return run_tasks(reruns)


def entry_links():
    rows = []
    for alias, entry in PAPERS.items():
        name = paper_name(entry)
        title = {'试题ez': 'ez', '试题new': 'new（02）'}.get(alias, entry[1])
        rows.append(f'| {title} | {entry[3]} | {entry[4]} | [题面]({alias}/试题/{name}.md) · [试题包]({alias}/{name}_试题.zip) | [标准答案包]({alias}/{name}_标准答案.zip) |')
    summary = '\n'.join(rows)
    return f'''# 华为杯全流程代码填空｜ez、02–06

六套短卷，每套 6 道独立实操、18 空、100 分，建议 60 分钟。每卷设 2 道数据处理题、3 道机器学习题和 1 道本地 Qwen2 题。解压试题包后用 `BaiQing3.10AI` 运行 `作答/` 的脚本。`new` 对应原来的 02。

| 卷 | 机器学习侧重 | Qwen2 侧重 | 考生文件 | 对答案用 |
| --- | --- | --- | --- | --- |
{summary}

旧卷和原作答继续放在原来的目录。全流程版训练和离线推理复用 `D:/Code/HuaWeiBei` 下的原始 CSV 与 GGUF。数据题遵循公布样题的相关规则，建模和本地推理题根据赛项规程编写。
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('draft', 'run', 'zip', 'publish'))
    args = parser.parse_args()
    if args.phase == 'draft':
        from verify_exam import check_layout
        prepare_runs()
        check_layout()
        return
    if args.phase == 'run':
        from verify_exam import check_layout, check_results
        before = hashlib.sha256(RAW.read_bytes()).hexdigest()
        scripts = prepare_runs()
        check_layout()
        logs = run_tasks(scripts)
        put(BASE / 'first_run.json', json_text(logs))
        check_results()
        assert hashlib.sha256(RAW.read_bytes()).hexdigest() == before
        return
    if args.phase == 'zip':
        from verify_exam import check_results
        before = hashlib.sha256(RAW.read_bytes()).hexdigest()
        logs = json.loads(get(BASE / 'first_run.json'))
        check_results()
        reruns = verify_packs(logs)
        check_results(repacked=True)
        assert hashlib.sha256(RAW.read_bytes()).hexdigest() == before
        put(STAGE / 'README.md', entry_links())
        put(BASE / 'zip_run.json', json_text(reruns))
        for branch, filename in [('试题', '华为杯全流程简版_六套试题.zip'), ('标准答案', '华为杯全流程简版_六套标准答案.zip')]:
            with ZipFile(STAGE / filename, 'w', ZIP_DEFLATED) as aggregate:
                for alias, entry in PAPERS.items():
                    folder = STAGE / alias / branch
                    for item in sorted(folder.rglob('*')):
                        if item.is_file():
                            aggregate.write(item, f'{alias}/{item.relative_to(folder).as_posix()}')
            with ZipFile(STAGE / filename) as archive:
                assert archive.testzip() is None and len(set(archive.namelist())) == len(archive.namelist())
                assert len({member.split('/')[0] for member in archive.namelist()}) == 6
                assert all((STAGE / member.split('/')[0] / branch / member.split('/', 1)[1]).read_bytes() == archive.read(member) for member in archive.namelist())
        put(BASE / 'ship_manifest.json', json_text({p.relative_to(STAGE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(STAGE.rglob('*')) if p.is_file()}))
        return
    manifest = json.loads(get(BASE / 'ship_manifest.json'))
    destinations = [REPO / '比赛/华为杯/卷子/全流程填空', PRACTICE / '全流程填空']
    for dest in destinations:
        for key, checksum in manifest.items():
            src = STAGE / key
            dst = dest / key
            assert hashlib.sha256(src.read_bytes()).hexdigest() == checksum
            if dst.exists():
                assert hashlib.sha256(dst.read_bytes()).hexdigest() == checksum, f'发布目标已有改动：{dst}'
    for dest in destinations:
        for key, checksum in manifest.items():
            src = STAGE / key
            dst = dest / key
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copyfile(src, dst)
            assert hashlib.sha256(dst.read_bytes()).hexdigest() == checksum
        assert len(list(dest.glob('*/试题/作答/*.py'))) == 36
        assert len(list(dest.glob('*/*.zip'))) == 12
        print('发布并核验', dest)


if __name__ == '__main__':
    main()
