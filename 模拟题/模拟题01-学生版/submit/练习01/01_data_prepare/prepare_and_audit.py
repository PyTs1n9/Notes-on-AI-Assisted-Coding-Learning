from pathlib import Path
import pandas as pd

base = Path(__file__).resolve().parent
parent_base = base.parents[2] / '练习资源' / '目标检测数据'
result = {}

for split in ("train", 'val'):
	imgs = []
	labels = []

	images_dir = parent_base / 'images'
	labels_dir = parent_base / 'labels'

	for i in (images_dir / split).iterdir():
		if i.is_file() and i.suffix.lower() in ['.jpg']:
			imgs.append(i.stem)

	for i in (labels_dir / split).glob("*.txt"):
		if i.is_file():
			labels.append(i.stem)

	result[split] = {
		"缺标签": sorted(set(imgs) - set(labels)),
		"缺图片": sorted(set(labels) - set(imgs))
	}

df = pd.DataFrame(result).T
df.to_csv("label_audit.csv", encoding='utf-8')
