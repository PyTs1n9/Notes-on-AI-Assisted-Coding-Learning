# 分别检查检测训练集、验证集的图像与标签是否配对，记录文件数量。
import json
from pathlib import Path

base = Path(__file__).resolve().parent
input_path = base.parent.parent / 'exam' / 'vision' / 'detection'
output_path = base / 'data_checks.json'
result = {}

for split in ("train", 'val'):
	imgs = []
	labels = []

	images_dir = input_path / 'images'
	labels_dir = input_path / 'labels'

	for i in (images_dir / split).iterdir():
		if i.is_file() and i.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
			imgs.append(i.stem)

	for i in (labels_dir / split).glob("*.txt"):
		if i.is_file():
			labels.append(i.stem)

	result[split] = {
		"图片数量": len(imgs),
		"标签数量": len(labels),
		"缺标签": sorted(set(imgs) - set(labels)),
		"缺图片": sorted(set(labels) - set(imgs))
	}

text = json.dumps(result, ensure_ascii=False, indent=2)
output_path.write_text(text, encoding='utf-8')
