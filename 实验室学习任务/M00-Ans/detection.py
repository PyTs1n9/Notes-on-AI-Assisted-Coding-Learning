"""第 26–29 题。原始标签只读，框架的缓存落在临时数据副本。"""
import math
import os
import shutil
import tempfile
from collections import Counter

import yaml
from PIL import Image

from common import DATA, exam, file_names, load_json, local_weight, save_json, work

STAGE = '03_dl'


def check_box(line):
    parts = line.split()
    if len(parts) != 5:
        return None, '字段数应为 5'
    if parts[0] not in ('0', '1'):
        return None, '类号必须为 0 或 1'
    try:
        x, y, width, height = map(float, parts[1:])
    except ValueError:
        return None, '坐标无法转换为数值'
    values = (x, y, width, height)
    if not all(map(math.isfinite, values)):
        return None, '坐标必须为有限数'
    if min(width, height) <= 0:
        return None, '宽高必须为正'
    tolerance = 0.000002
    if min(x - width / 2, y - height / 2) < -tolerance:
        return None, '外框左侧或上侧越界'
    if max(x + width / 2, y + height / 2) > 1 + tolerance:
        return None, '外框右侧或下侧越界'
    return int(parts[0]), None


def q26():
    pair = load_json(work('01_data_prepare', 'data_checks.json'))
    checked = 0
    empty = 0
    counts = Counter({0: 0, 1: 0})
    issues = []
    for split in ('train', 'val'):
        for stem in pair[split]['missing_labels']:
            issues.append({'file': f'labels/{split}/{stem}.txt', 'line': None, 'error': '缺标签'})
        for stem in pair[split]['orphan_labels']:
            issues.append({'file': f'labels/{split}/{stem}.txt', 'line': None, 'error': '无匹配图像'})
        label_dir = exam('vision', 'detection', 'labels', split)
        for name in file_names(label_dir, '.txt'):
            checked += 1
            with open(os.path.join(label_dir, name), encoding='utf-8') as f:
                rows = f.read().splitlines()
            if not rows or not any(map(str.strip, rows)):
                empty += 1
                continue
            for i, line in enumerate(rows, 1):
                if not line.strip():
                    continue
                class_id, error = check_box(line)
                if error:
                    issues.append({'file': f'labels/{split}/{name}', 'line': i, 'error': error})
                else:
                    counts[class_id] += 1
    report = {'checked_files': checked, 'empty_labels': empty, 'boxes_by_class': dict(counts), 'issues': issues}
    save_json(work(STAGE, 'det_label_check.json'), report)


def q27():
    report = load_json(work(STAGE, 'det_label_check.json'))
    if report['issues']:
        raise ValueError('检测数据核查发现错误，详情见 det_label_check.json。')
    config = {'path': os.path.abspath(exam('vision', 'detection')), 'train': 'images/train',
              'val': 'images/val', 'test': 'images/test', 'names': {0: DATA['a'], 1: DATA['b']}}
    path = work(STAGE, 'det.yaml')
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    with open(path, encoding='utf-8') as f:
        saved = yaml.safe_load(f)
    for split in ('train', 'val', 'test'):
        images = os.path.join(saved['path'], saved[split])
        if not os.path.isdir(images):
            raise FileNotFoundError(images)


def yolo_library():
    config_home = work(STAGE, 'ultralytics_config')
    os.makedirs(config_home, exist_ok=True)
    os.environ.setdefault('YOLO_CONFIG_DIR', config_home)
    os.environ.setdefault('YOLO_OFFLINE', 'true')
    os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
    from ultralytics import YOLO
    from ultralytics.utils import USER_CONFIG_DIR

    # 数据校验需要这个字体。用系统或已安装的字体准备本地缓存。
    font = USER_CONFIG_DIR / 'Arial.ttf'
    if not font.exists():
        windows = os.getenv('WINDIR', r'C:\Windows')
        source = os.path.join(windows, 'Fonts', 'arial.ttf')
        if not os.path.isfile(source):
            from matplotlib import font_manager
            source = font_manager.findfont('DejaVu Sans')
        shutil.copy2(source, font)
    return YOLO


def q28():
    import torch
    yolo = yolo_library()
    initial_weights = local_weight('yolov8n.pt')
    with open(work(STAGE, 'det.yaml'), encoding='utf-8') as f:
        config = yaml.safe_load(f)
    device = 0 if torch.cuda.is_available() else 'cpu'
    epochs = int(os.getenv('M_SUB_DET_EPOCHS', '12'))
    if epochs < 1:
        raise ValueError('检测轮数必须大于 0。')
    # 提取临时副本给 Ultralytics 写 .cache，正式 det.yaml 仍指向原始材料。
    with tempfile.TemporaryDirectory(prefix='det_train_', dir=work(STAGE)) as scratch:
        data_dir = os.path.join(scratch, 'dataset')
        shutil.copytree(config['path'], data_dir)
        config['path'] = data_dir
        yaml_path = os.path.join(scratch, 'det_train.yaml')
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.safe_dump(config, f, allow_unicode=True)
        model = yolo(initial_weights)
        model.train(data=yaml_path, epochs=epochs, imgsz=128, batch=8, device=device,
                    workers=0, seed=42, amp=False, plots=False, project=scratch, name='run',
                    close_mosaic=0, mosaic=0.0, cache=False)
        run_dir = model.trainer.save_dir
        shutil.copy2(os.path.join(run_dir, 'results.csv'), work(STAGE, 'det_log.csv'))
        shutil.copy2(model.trainer.best, work(STAGE, 'det_best.pt'))
    save_json(work(STAGE, 'det_train_info.json'), {'initial_weights': initial_weights,
              'epochs_requested': epochs, 'device': str(device), 'imgsz': 128})


def q29():
    yolo = yolo_library()
    model = yolo(work(STAGE, 'det_best.pt'))
    source = exam('vision', 'detection', 'images', 'test')
    output = work(STAGE, 'det_rendered')
    os.makedirs(output, exist_ok=True)
    rows = []
    for name in file_names(source, '.png'):
        path = os.path.join(source, name)
        with Image.open(path) as f:
            image = f.convert('RGB')
        results = model.predict(source=image, conf=0.25, imgsz=128, verbose=False)
        result = results[0]
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                detections.append({'class_id': class_id, 'class_name': result.names[class_id],
                                   'confidence': float(box.conf.item()), 'xyxy': box.xyxy[0].tolist()})
        rows.append({'image': name, 'detections': detections})
        rendered = result.plot(pil=True)
        rendered.save(os.path.join(output, name))
    save_json(work(STAGE, 'det_predictions.json'), rows)
