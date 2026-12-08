"""第 34–35 题。报告数字由实际工作产物读取，交接只记录事实。"""
import os
from datetime import datetime

import pandas as pd

from common import DATA, HERE, exam, file_names, load_json, save_json, save_text, work


def collect_evidence():
    cleaning = load_json(work('01_data_prepare', 'prep_clean_report.json'))
    class_log = pd.read_csv(work('03_dl', 'class_log.csv'))
    best = class_log.loc[class_log['val_acc'].idxmax()]
    replay = load_json(work('04_app', 'replay_summary.json'))
    raw_rows = cleaning['raw_rows']
    removed = cleaning['removed_duplicates']
    evidence = {
        'cleaning': {'before': raw_rows, 'after': raw_rows - removed, 'removed_duplicates': removed,
                     'out_of_range': cleaning['out_of_range'], 'missing_after': cleaning['missing_after']},
        'classification': {'best_epoch': int(best['epoch']), 'val_acc': float(best['val_acc'])},
        'replay_counts': replay,
        'sources': ['01_data_prepare/prep_clean_report.json', '03_dl/class_log.csv', '04_app/replay_summary.json'],
    }
    save_json(work('05_report', 'report_evidence.json'), evidence)
    return evidence


def write_report(evidence):
    # 数据准备和基本模型的结论直接取自实际产物。
    prep = '01_data_prepare'
    ml = '02_ml'
    dl = '03_dl'
    app = '04_app'
    cleaning = evidence['cleaning']
    qc = load_json(work(prep, 'qc_summary.json'))
    metrics = pd.read_csv(work(ml, 'regression_metrics.csv'))
    reg = metrics.loc[metrics['rmse'].idxmin()]
    groups = pd.read_csv(work(ml, 'cluster_profiles.csv'))
    cluster_scores = pd.read_csv(work(ml, 'cluster_scores.csv')).set_index('k')
    k = len(groups)
    silhouette = cluster_scores.loc[k, 'silhouette']
    best = evidence['classification']
    classes = pd.read_csv(work(dl, 'class_predictions.csv'))
    class_accuracy = (classes['actual'] == classes['predicted']).mean()
    detections = load_json(work(dl, 'det_predictions.json'))
    nonempty = sum(bool(row['detections']) for row in detections)
    boxes = sum(len(row['detections']) for row in detections)
    replay = evidence['replay_counts']
    logs = load_json(work(app, 'run_log.json'))
    live = pd.read_csv(work(app, 'live_records.csv'))
    live_summary = live['decision'].value_counts().to_dict()
    # 为边界行为找一条输入记录，并定位到该条对应的输出。
    source = load_json(logs['replay']['input'])
    result = pd.read_csv(work(app, 'replay_records.csv'), dtype={'id': str})
    boundary = next((row for row in source if type(row['confidence']) is str), None)
    if boundary is None:
        observation = '本轮回放没有文本置信度。可在回放副本中加入这种输入，再核对 `replay_records.csv`。'
    else:
        decision = result.loc[result['id'] == boundary['id'], 'decision'].iloc[0]
        observation = (f'回放记录 `{boundary["id"]}` 的置信度是文本 `"{boundary["confidence"]}"`，'
                       f'输出为 `{decision}`，证据见 `04_app/replay_records.csv`。')
    mode = logs['replay']['scheme']
    # 每个结论同时写出它的证据文件，路径相对 work。
    lines = [f'# {DATA["theme"]} · 技术报告', '', '## 方案与数据流', '',
             f'回放采用方案 {mode}，图片采用方案 {logs["live"]["scheme"]}。CSV 经清洗或脱敏后进入统计。'
             '回归数据先划分再预处理，批次标准化后分组。分类和检测分别训练并回读最佳权重。'
             '回放 JSON 与单图分类结果分别进入同一分流规则。', '', '## 数据准备', '',
             f'原始 {cleaning["before"]} 行，删重 {cleaning["removed_duplicates"]} 行，清洗后 {cleaning["after"]} 行。'
             f'超界统计 {cleaning["out_of_range"]}。清洗后缺失统计 {cleaning["missing_after"]}。'
             '证据见 `01_data_prepare/prep_clean_report.json`。',
             f'质检 {qc["images"]} 张，框数按类 {qc["boxes_by_class"]}，空标签 {len(qc["empty_images"])} 份。'
             '证据见 `01_data_prepare/qc_labels/` 和 `qc_summary.json`。', '', '## 基础算法', '',
             f'按测试 RMSE 选 `{reg.model}`，MAE 为 {reg.mae:.4f}、RMSE 为 {reg.rmse:.4f}、R² 为 {reg.r2:.4f}。'
             '证据见 `02_ml/regression_metrics.csv`。',
             f'选 K={k}，该 K 的轮廓系数为 {silhouette:.6f}。另结合曲线的平方和降幅，'
             '查看 `02_ml/cluster_scores.csv`、`cluster_plot.png`、`cluster_profiles.csv` 与 `analysis.md`。',
             '', '## 深度学习测试', '',
             f'分类最佳第 {best["best_epoch"]} 轮，验证准确率 {best["val_acc"]:.4f}。'
             f'独立测试集 {len(classes)} 张，准确率 {class_accuracy:.4f}。'
             '证据见 `03_dl/class_log.csv`、`class_predictions.csv`、`class_report.csv` 与 `class_confusion.csv`。',
             f'检测测试集 {len(detections)} 张，{nonempty} 张有检出，共 {boxes} 框，'
             f'{len(detections) - nonempty} 张保留空记录。测试集只提供图片。'
             '证据见 `03_dl/det_predictions.json` 和 `det_rendered/`。', '', '## 回放与图片识别', '',
             f'回放 {logs["replay"]["count"]} 条，决策频数 {replay}。图片识别 {len(live)} 张，决策频数 {live_summary}。'
             '证据见 `04_app/replay_summary.json`、`live_records.csv` 与 `run_log.json`。',
             '', '## 边界样本与改进', '',
             observation +
             '可在生产方接入 JSON 类型检查，提前提示置信度字段格式。回归测试重放这条记录和相同值的数值版本，'
             '分别确认格式问题能被定位、合法数值按规则进入决策。']
    save_text(work('05_report', 'technical_report.md'), '\n'.join(lines) + '\n')


def q34():
    evidence = collect_evidence()
    write_report(evidence)


REQUIRED = {
    '01_data_prepare': ['env.txt', 'data_checks.json', DATA['clean'], 'prep_clean_report.json',
                        'contacts_masked.csv', 'privacy_check.csv', 'augment/rotate', 'augment/flip',
                        'augment/resize', 'augment/crop', 'qc_labels'],
    '02_ml': ['regression_metrics.csv', 'regression_predictions.csv', 'cluster_scores.csv', 'cluster_plot.png',
              'cluster_members.csv', 'cluster_profiles.csv', 'analysis.md'],
    '03_dl': ['class_best.pth', 'class_log.csv', 'class_predictions.csv', 'class_report.csv', 'class_confusion.csv',
              'det.yaml', 'det_best.pt', 'det_log.csv', 'det_predictions.json', 'det_rendered'],
    '04_app': ['run.md', 'replay_records.csv', 'replay_summary.json', 'live_records.csv', 'run_log.json'],
    '05_report': ['report_evidence.json', 'technical_report.md'],
    '06_team': ['team_log.md'],
}


def ensure_team_log():
    # 初次运行创建单机自检记录。重跑时保留后来由成员填写的记录。
    team_path = work('06_team', 'team_log.md')
    if not os.path.isfile(team_path):
        now = datetime.now().astimezone().isoformat(timespec='seconds')
        save_text(team_path, f'''# 交接与提交记录

本次参考运行由单机执行，负责生成并核对答案产物。自检时间 `{now}`。实际文件检查见 `delivery_check.json`。

正式组队时填成员、分工及实际交付。原题要求至少两次实际交接，当前等待组队活动。

| 文件名 | 交付人 | 接收人 | 实际交付时间 |
|---|---|---|---|
| | | | |
| | | | |

按教师通知停止操作并交卷。\n''')


def q35():
    ensure_team_log()
    # 对目录另外检查图像或标签的完整数量，空标签也计为文件。
    sizes = {}
    diffs = {}
    expected = [('01_data_prepare', 'augment/rotate', '.png', DATA['aug']),
                ('01_data_prepare', 'augment/flip', '.png', DATA['aug']),
                ('01_data_prepare', 'augment/resize', '.png', DATA['aug']),
                ('01_data_prepare', 'augment/crop', '.png', DATA['aug']),
                ('01_data_prepare', 'qc_labels', '.txt', DATA['qc']),
                ('03_dl', 'det_rendered', '.png', len(file_names(exam('vision', 'detection', 'images', 'test'), '.png')))]
    for stage, name, suffix, count in expected:
        path = work(stage, name)
        actual = len(file_names(path, suffix)) if os.path.isdir(path) else 0
        sizes[f'{stage}/{name}'] = actual
        if actual != count:
            diffs[f'{stage}/{name}'] = {'actual': actual, 'expected': count}
    missing = []
    for stage, names in REQUIRED.items():
        for name in names:
            if not os.path.exists(work(stage, name)):
                missing.append(f'{stage}/{name}')
    scripts = ['kit.py', 'common.py', 'run.py', 'prepare.py', 'algorithms.py', 'classification.py',
               'detection.py', 'app.py', 'delivery.py']
    missing_scripts = []
    for name in scripts:
        if not os.path.isfile(os.path.join(HERE, name)):
            missing_scripts.append(name)
    save_json(work('06_team', 'delivery_check.json'), {
        'missing_outputs': missing, 'missing_scripts': missing_scripts, 'directory_counts': sizes,
        'count_differences': diffs, 'handoff': '由团队填入实际交接记录',
    })
    print('缺少成果数', len(missing), '缺少源文件数', len(missing_scripts), '数量不符的目录数', len(diffs))
