import json
import os

base = os.path.dirname(os.path.abspath(__file__))
parent_base = os.path.dirname(os.path.dirname(base))
detection_path = os.path.join(parent_base, 'exam', 'vision', 'detection')
output_path = os.path.join(base, 'data_checks.json')
report = {}


def file_names(dir, suffix):
	names = []
	for name in sorted(os.listdir(dir)):
		if name.lower().endswith(suffix) and os.path.isfile(os.path.join(dir, name)):
			names.append(name)
	return names


for split in ('train', 'val'):
	image_dir = os.path.join(detection_path, 'images', split)
	label_dir = os.path.join(detection_path, 'labels', split)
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
		'orphan_labels': sorted(labels - images)
	}

with open(output_path, 'w', encoding='utf-8') as f:
	json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
	f.write('\n')
