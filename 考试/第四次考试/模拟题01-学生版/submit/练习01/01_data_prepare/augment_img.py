from pathlib import Path
import cv2
import numpy as np
from torchvision.transforms import functional as T
from PIL import Image
from time import perf_counter

base = Path(__file__).resolve().parent
parent_base = base.parents[2]
input_path = parent_base / '练习资源' / '图像增强样本'
output_opencv_path = base / 'augmented' / 'opencv'
output_torchvision_path = base / 'augmented' / 'torchvision'
output_opencv_path.mkdir(parents=True, exist_ok=True)
output_torchvision_path.mkdir(parents=True, exist_ok=True)

# 按文件名排序获取前5张图片路径列表
files = [p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() == ".jpg"][:5]

# OpenCV 实现旋转、缩放、水平翻转、中心裁切、对比度调整 + 记录操作和实际运行时间
cv_start = perf_counter()

for p in files:
	image = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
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
		output = output_opencv_path / f'{p.stem}_{op}{p.suffix}'
		ok, encode = cv2.imencode(p.suffix, result)
		if ok:
			encode.tofile(output)

cv_end = perf_counter()
run_time = cv_end - cv_start
print(f'OpenCV运行时间为：{round(run_time, 4)}')

# torchvision 实现旋转、缩放、水平翻转、中心裁切、对比度调整 + 记录操作和实际运行时间
start = perf_counter()

for p in files:
	image = Image.open(p).convert("RGB")
	w, h = image.size

	results = {
		'rotate': T.rotate(image, 30),
		'resize': T.resize(image, (round(h * 1.2), round(w * 1.2))),
		'flip': T.hflip(image),
		'center_crop': T.center_crop(image, (round(h * 0.8), round(w * 0.8))),
		'brightness': T.adjust_brightness(image, 1.2)
	}

	for op, result in results.items():
		output = output_torchvision_path / f'{p.stem}_{op}{p.suffix}'
		result.save(output)

end = perf_counter()
run_time = end - start
print(f'torchvision运行时间为：{round(run_time, 4)}')
