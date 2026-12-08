"""第 01–10 题。输入始终来自题包，结果写入答案工作目录。"""
import hashlib
import os
import platform
import sys
from collections import Counter

import pandas as pd
from PIL import Image, ImageDraw

from common import DATA, exam, file_names, load_json, save_json, save_text, work

STAGE = '01_data_prepare'


def q01():
    import torch
    import torchvision
    lines = [
        f'Python: {platform.python_version()}',
        f'解释器: {sys.executable}',
        f'PyTorch: {torch.__version__}',
        f'torchvision: {torchvision.__version__}',
        f'CUDA 可用: {torch.cuda.is_available()}',
    ]
    text = '\n'.join(lines) + '\n'
    save_text(work(STAGE, 'env.txt'), text)
    print(text, end='')


def q02():
    report = {}
    for split in ('train', 'val'):
        image_dir = exam('vision', 'detection', 'images', split)
        label_dir = exam('vision', 'detection', 'labels', split)
        image_names = file_names(image_dir, '.png')
        label_names = file_names(label_dir, '.txt')
        images = set()
        labels = set()
        for name in image_names:
            images.add(os.path.splitext(name)[0])
        for name in label_names:
            labels.add(os.path.splitext(name)[0])
        report[split] = {
            'image_count': len(image_names),
            'label_count': len(label_names),
            'missing_labels': sorted(images - labels),
            'orphan_labels': sorted(labels - images),
        }
    save_json(work(STAGE, 'data_checks.json'), report)


def q03():
    source = pd.read_csv(exam('tables', DATA['raw']))
    clean = source.drop_duplicates().copy()
    bounds = {DATA['x1']: (DATA['lower'], DATA['upper']), 'temp_c': (DATA['t_low'], DATA['t_high'])}
    out_of_range = {}
    out_of_range_values = {}
    for column, limits in bounds.items():
        low, high = limits
        invalid = (clean[column] < low) | (clean[column] > high)
        out_of_range[column] = int(invalid.sum())
        details = clean.loc[invalid, [DATA['rowid'], column]]
        out_of_range_values[column] = details.to_dict(orient='records')
        clean.loc[invalid, column] = float('nan')
    missing = {}
    for column in clean.columns:
        missing[column] = int(clean[column].isna().sum())
    clean.to_csv(work(STAGE, DATA['clean']), index=False)
    save_json(work(STAGE, 'prep_clean_report.json'), {
        'raw_rows': len(source), 'removed_duplicates': len(source) - len(clean),
        'out_of_range': out_of_range, 'out_of_range_values': out_of_range_values,
        'missing_after': missing,
    })


def q04():
    table = pd.read_csv(exam('tables', DATA['contacts']), dtype={'phone': str, 'operator_code': str})
    masked_phones = []
    hashed_codes = []
    for number in table['phone']:
        stars = '*' * max(0, len(number) - 4)
        masked_phones.append(stars + number[-4:])
    for operator in table['operator_code']:
        digest = hashlib.sha256(operator.encode('utf-8')).hexdigest()
        hashed_codes.append(digest)
    table['phone'] = masked_phones
    table['operator_code'] = hashed_codes
    table.to_csv(work(STAGE, 'contacts_masked.csv'), index=False)


def zone_totals(table, suffix):
    groups = table.groupby('zone')
    size = groups.size()
    units = groups[DATA['quantity']].sum()
    totals = pd.DataFrame({f'rows_{suffix}': size, f'units_{suffix}': units})
    return totals.reset_index()


def q05():
    before = pd.read_csv(exam('tables', DATA['contacts']), dtype={'phone': str})
    after = pd.read_csv(work(STAGE, 'contacts_masked.csv'), dtype={'phone': str})
    before_totals = zone_totals(before, 'before')
    after_totals = zone_totals(after, 'after')
    table = before_totals.merge(after_totals, on='zone', how='outer', validate='one_to_one')
    columns = ['zone', 'rows_before', 'rows_after', 'units_before', 'units_after']
    table.to_csv(work(STAGE, 'privacy_check.csv'), columns=columns, index=False)


def aug_dir(kind):
    folder = work(STAGE, 'augment', kind)
    os.makedirs(folder, exist_ok=True)
    return folder


def q06():
    source = exam('vision', 'augment')
    rotate_dir = aug_dir('rotate')
    flip_dir = aug_dir('flip')
    for name in file_names(source, '.png'):
        with Image.open(os.path.join(source, name)) as raw:
            rotated = raw.rotate(15, resample=Image.Resampling.BILINEAR, expand=False)
            flipped = raw.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            rotated.save(os.path.join(rotate_dir, name))
            flipped.save(os.path.join(flip_dir, name))


def q07():
    source = exam('vision', 'augment')
    resize_dir = aug_dir('resize')
    crop_dir = aug_dir('crop')
    size = 96
    for name in file_names(source, '.png'):
        with Image.open(os.path.join(source, name)) as raw:
            resized = raw.resize((size, size), Image.Resampling.BILINEAR)
            left = (raw.width - size) // 2
            top = (raw.height - size) // 2
            crop = raw.crop((left, top, left + size, top + size))
            resized.save(os.path.join(resize_dir, name))
            crop.save(os.path.join(crop_dir, name))


def to_pixels(normalized, width, height):
    cx, cy, w, h = normalized
    left = (cx - w / 2) * width
    top = (cy - h / 2) * height
    right = (cx + w / 2) * width
    bottom = (cy + h / 2) * height
    return [left, top, right, bottom]


def to_yolo(corners, width, height):
    left, top, right, bottom = corners
    return [(left + right) / (2 * width), (top + bottom) / (2 * height),
            (right - left) / width, (bottom - top) / height]


def read_label_file(path):
    with open(path, encoding='utf-8') as f:
        return [line.split() for line in f if line.strip()]


def q08():
    labels = exam('vision', 'detection', 'labels', 'train')
    for name in file_names(labels, '.txt'):
        rows = read_label_file(os.path.join(labels, name))
        if not rows:
            continue
        image_name = os.path.splitext(name)[0] + '.png'
        with Image.open(exam('vision', 'detection', 'images', 'train', image_name)) as image:
            class_id = int(rows[0][0])
            label = [float(item) for item in rows[0][1:]]
            pixels = to_pixels(label, image.width, image.height)
            normalized = to_yolo(pixels, image.width, image.height)
        save_json(work(STAGE, 'box_demo.json'), {
            'image': image_name, 'class_id': class_id, 'label': label,
            'pixel_xyxy': pixels, 'roundtrip': normalized,
        })
        return
    raise ValueError('训练标签中找不到非空的一行。')


def q09():
    image_dir = exam('vision', 'qc', 'images')
    output = work(STAGE, 'qc_overlay')
    os.makedirs(output, exist_ok=True)
    for name in file_names(image_dir, '.png'):
        stem = os.path.splitext(name)[0]
        rows = read_label_file(exam('vision', 'qc', 'labels', stem + '.txt'))
        with Image.open(os.path.join(image_dir, name)) as image:
            result = image.convert('RGB')
            draw = ImageDraw.Draw(result)
            for row in rows:
                values = [float(item) for item in row[1:]]
                left, top, right, bottom = to_pixels(values, result.width, result.height)
                draw.rectangle((left, top, right, bottom), outline='red', width=2)
                draw.text((left, max(0, top - 12)), row[0], fill='white', stroke_width=1, stroke_fill='black')
            result.save(os.path.join(output, name))


def q10():
    from common import HERE
    review_path = work(STAGE, 'qc_review_boxes.csv')
    if not os.path.isfile(review_path):
        # 这份表是随答案提供的人工复核输入，学生练习时自己逐图填写。
        pd.read_csv(os.path.join(HERE, '材料', 'qc_review_boxes.csv')).to_csv(review_path, index=False)
    rows = pd.read_csv(review_path, dtype={'stem': str})
    output = work(STAGE, 'qc_labels')
    os.makedirs(output, exist_ok=True)
    image_dir = exam('vision', 'qc', 'images')
    images = file_names(image_dir, '.png')
    stems = {os.path.splitext(name)[0] for name in images}
    if set(rows['stem']) != stems:
        raise ValueError('复核表中必须有且仅有实际质检图的主名。')
    empty_images = []
    counts = Counter({0: 0, 1: 0})
    fields = ['class_id', 'x0', 'y0', 'x1', 'y1']
    for name in images:
        stem = os.path.splitext(name)[0]
        entry = rows.loc[rows['stem'] == stem, fields]
        lines = []
        with Image.open(os.path.join(image_dir, name)) as image:
            for class_id, x0, y0, x1, y1 in entry.itertuples(index=False, name=None):
                if pd.isna(class_id) and pd.isna([x0, y0, x1, y1]).all() and len(entry) == 1:
                    continue
                if class_id not in (0, 1) or not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                    raise ValueError(f'复核表里的框不合法：{stem}')
                center = to_yolo((x0, y0, x1, y1), image.width, image.height)
                values = ' '.join(f'{v:.6f}' for v in center)
                lines.append(f'{int(class_id)} {values}\n')
                counts[int(class_id)] += 1
        if not lines:
            empty_images.append(stem)
        save_text(os.path.join(output, stem + '.txt'), ''.join(lines))
    save_json(work(STAGE, 'qc_summary.json'), {
        'images': len(images), 'boxes_by_class': dict(counts), 'empty_images': empty_images,
    })
