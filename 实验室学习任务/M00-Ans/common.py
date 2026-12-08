"""答案共用的路径和 UTF-8 JSON 读写。每套配置在 kit.py。"""
import json
import os

from kit import DATA, SET_NAME

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.normpath(os.path.join(HERE, '..', SET_NAME + '-Sub'))
EXAM = os.path.normpath(os.path.join(SUB, DATA['exam']))
WORK = os.path.abspath(os.getenv('M_SUB_WORK') or os.path.join(HERE, 'work'))


def work(stage, *parts):
    folder = os.path.join(WORK, stage)
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, *parts)


def exam(*parts):
    return os.path.join(EXAM, *parts)


def file_names(directory, suffix):
    names = []
    for name in sorted(os.listdir(directory)):
        if name.lower().endswith(suffix) and os.path.isfile(os.path.join(directory, name)):
            names.append(name)
    return names


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save_json(path, value):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def save_text(path, text):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)


def local_weight(name):
    custom = os.getenv('M_SUB_WEIGHTS')
    candidates = [exam('weights'), os.path.join(SUB, 'weights')]
    if custom:
        candidates.insert(0, custom)
    for folder in candidates:
        path = os.path.abspath(os.path.join(folder, name))
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f'请在本套 weights 或 M_SUB_WEIGHTS 放入可信本地文件 {name}')
