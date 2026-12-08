"""第 30–33 题。本地分流工具，在终端可分别运行 replay 与 live。"""
import argparse
import csv
import os
from collections import Counter
from datetime import datetime

from common import DATA, SET_NAME, SUB, exam, load_json, save_json, save_text, work

STAGE = '04_app'
MODES = ('A', 'B')


def decide(status, confidence, mode):
    if mode not in MODES:
        raise ValueError('方案只支持 A 或 B。')
    if status not in (DATA['low'], DATA['a'], DATA['b']):
        return 'invalid'
    # bool 在 Python 里是 int 的子类，必须先排除。
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return 'invalid'
    # 直接比较区间也会拒绝无穷大和 NaN。
    if not 0 <= confidence <= 1:
        return 'invalid'
    if confidence < 0.8:
        return 'manual'
    if status == DATA['low']:
        return 'release'
    if mode == 'A' and status == DATA['a']:
        return DATA['a_action']
    if mode == 'B' and status == DATA['b']:
        return DATA['b_action']
    return DATA['other']


def q30():
    tests = [
        ('A', 'unknown', 0.10, 'invalid'), ('A', DATA['b'], '0.95', 'invalid'),
        ('A', DATA['low'], True, 'invalid'), ('A', DATA['a'], None, 'invalid'),
        ('A', DATA['b'], -0.01, 'invalid'), ('B', DATA['a'], 1.01, 'invalid'),
        ('B', DATA['low'], 0, 'manual'), ('B', DATA['low'], 0.79, 'manual'),
        ('A', DATA['a'], 0.8, DATA['a_action']), ('A', DATA['b'], 0.8, DATA['other']),
        ('B', DATA['b'], 0.8, DATA['b_action']), ('B', DATA['a'], 0.8, DATA['other']),
        ('A', DATA['low'], 1, 'release'), ('B', DATA['low'], 1, 'release'),
    ]
    evidence = []
    for scheme, status, confidence, expected in tests:
        actual = decide(status, confidence, scheme)
        if actual != expected:
            raise AssertionError((scheme, status, confidence, actual, expected))
        evidence.append({'scheme': scheme, 'status': status, 'confidence': confidence, 'decision': actual})
    save_json(work(STAGE, 'decision_checks.json'), evidence)
    print('分流用例通过数', len(evidence))


def write_csv(path, fields, rows):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_replay(input_path, scheme):
    events = load_json(input_path)
    if not isinstance(events, list):
        raise ValueError('回放 JSON 的最外层应为记录列表。')
    rows = []
    totals = Counter()
    for event in events:
        status = event['status']
        confidence = event['confidence']
        decision = decide(status, confidence, scheme)
        rows.append({'id': event['id'], 'status': status, 'confidence': confidence, 'decision': decision})
        totals[decision] += 1
    fields = ['id', 'status', 'confidence', 'decision']
    write_csv(work(STAGE, 'replay_records.csv'), fields, rows)
    save_json(work(STAGE, 'replay_summary.json'), dict(totals))
    return len(rows)


def q31():
    original = exam('replay', 'events.json')
    alternate = os.path.join(SUB, DATA['replay_alt'])
    alt_count = run_replay(alternate, 'A')
    main_count = run_replay(original, 'A')
    save_json(work(STAGE, 'replay_input_checks.json'), {'main_count': main_count, 'extra_count': alt_count})
    print('回放记录数，主输入', main_count, '更换输入', alt_count)


def default_images():
    from common import file_names
    paths = []
    for name in (DATA['low'], DATA['a'], DATA['b']):
        folder = exam('vision', 'classification', 'test', name)
        first = file_names(folder, '.png')[0]
        paths.append(os.path.join(folder, first))
    return paths


def run_live(paths, weight_path, scheme):
    import torch
    from PIL import Image
    from classification import predict_images, reload_classifier

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, names, transform = reload_classifier(weight_path, device)
    rows = []
    for path in paths:
        with Image.open(path) as raw:
            tensor = transform(raw.convert('RGB')).unsqueeze(0)
        confidences, indices = predict_images(model, tensor.to(device))
        confidence = confidences[0]
        status = names[indices[0]]
        rows.append({'image': os.path.abspath(path), 'status': status, 'confidence': confidence,
                     'decision': decide(status, confidence, scheme)})
    write_csv(work(STAGE, 'live_records.csv'), ['image', 'status', 'confidence', 'decision'], rows)
    return len(rows)


def q32():
    count = run_live(default_images(), work('03_dl', 'class_best.pth'), 'A')
    print('图片分流处理数', count)


def update_log(mode, scheme, count, input_path=None, weights=None):
    path = work(STAGE, 'run_log.json')
    log = load_json(path) if os.path.isfile(path) else {}
    entry = {'scheme': scheme, 'count': count, 'time': datetime.now().astimezone().isoformat(timespec='seconds')}
    if input_path is not None:
        entry['input'] = os.path.abspath(input_path)
    if weights is not None:
        entry['weights'] = os.path.abspath(weights)
    log[mode] = entry
    save_json(path, log)


def make_parser():
    parser = argparse.ArgumentParser(description=DATA['theme'])
    modes = parser.add_subparsers(dest='mode', required=True)
    replay = modes.add_parser('replay', help='回放 JSON')
    replay.add_argument('--scheme', default='A', choices=MODES)
    replay.add_argument('--input', default=exam('replay', 'events.json'))
    live = modes.add_parser('live', help='识别本地图像')
    live.add_argument('--scheme', default='A', choices=MODES)
    live.add_argument('--weights', default=work('03_dl', 'class_best.pth'))
    live.add_argument('--images', nargs='+', help='可给多张图片；省略时从测试集每类选择一张')
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    if args.mode == 'replay':
        count = run_replay(args.input, args.scheme)
        update_log('replay', args.scheme, count, input_path=args.input)
    else:
        paths = args.images if args.images else default_images()
        count = run_live(paths, args.weights, args.scheme)
        update_log('live', args.scheme, count, weights=args.weights)
    print(args.mode, '方案', args.scheme, '处理数', count)


def q33():
    main(['replay', '--scheme', 'A'])
    main(['live', '--scheme', 'A'])
    text = f'''# {DATA['theme']} · 启动方式

在 `{SET_NAME}-Ans` 目录，用 `BaiQing3.10AI` 环境执行。先完成第 23 题得到最佳分类权重。

- 回放默认文件，用 `python app.py replay --scheme A`。
- 换文件，用 `python app.py replay --scheme B --input "替换为JSON路径"`。
- 从测试集选图，用 `python app.py live --scheme A`。
- 指定文件，用 `python app.py live --scheme B --weights "权重路径" --images "图1路径" "图2路径" "图3路径"`。

实际输出在 `work/04_app/`。`run_log.json` 按模式分别保留最近一次运行信息。
'''
    save_text(work(STAGE, 'run.md'), text)


if __name__ == '__main__':
    main()
