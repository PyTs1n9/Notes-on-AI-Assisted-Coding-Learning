import cv2
import numpy as np
from time import perf_counter
from torchvision.transforms import functional as T
from PIL import Image
from pathlib import Path

base = Path(__file__).resolve().parent
parent_base = base.parents[1]
input_dir = parent_base / '03_dl' / 'coco128' / 'images' / 'train2017'
output_augmented = base / 'augmented'
output_opencv = output_augmented / 'opencv'
output_torchvision = output_augmented / 'torchvision'
output_opencv.mkdir(parents=True, exist_ok=True)
output_torchvision.mkdir(parents=True, exist_ok=True)

# 按文件名排序前5张
files = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == '.jpg'][:5]

cv_start = perf_counter()

for path in files:
	image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
	h, w = image.shape[:2]
	matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1)

	results = {
		'rotate': cv2.warpAffine(image, matrix, (w, h)),
		'resize': cv2.resize(image, (round(w * 1.2), round(h * 1.2))),
		'flip': cv2.flip(image, 1),
		'center_crop': image[round(h * 0.1):round(h * 0.9), round(w * 0.1):round(w * 0.9)],
		'brightness': cv2.convertScaleAbs(image, alpha=1.2, beta=0)
	}

	for op, result in results.items():
		output = output_opencv / f'{path.stem}_{op}{path.suffix}'
		ok, encode = cv2.imencode(path.suffix, result)
		encode.tofile(output)
cv_end = perf_counter()
cv_time = cv_end - cv_start
print(f'opencv run {cv_time}')

torchvision_start = perf_counter()
for path in files:
	image = Image.open(path).convert("RGB")
	w, h = image.size

	results = {
		'rotate': T.rotate(image, 30),
		'resize': T.resize(image, (round(h * 1.2), round(w * 1.2))),
		'flip': T.hflip(image),
		'center_crop': T.center_crop(image, (round(h * 0.9), round(w * 0.9))),
		'brightness': T.adjust_brightness(image, 1.2)
	}

	for op, result in results.items():
		output = output_torchvision / f'{path.stem}_{op}{path.suffix}'
		result.save(output)

torchvision_end = perf_counter()
torchvision_time = torchvision_end - torchvision_start
print(f'opencv run {torchvision_time}')
