from pathlib import Path
from time import perf_counter
import cv2
from torchvision.transforms import functional as T
import numpy as np
from PIL import Image

base = Path(__file__).resolve().parent
parent_base = base.parents[2] / '练习资源' / '图像增强样本'

files = sorted(p for p in parent_base.iterdir() if p.is_file())[:5]

out = base / 'augmented' / 'opencv'
out.mkdir(parents=True, exist_ok=True)
start = perf_counter()

for path in files:
	image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
	h, w = image.shape[:2]
	matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1)
	results = {
		"rotate": cv2.warpAffine(image, matrix, (w, h)),
		"resize": cv2.resize(image, (round(w * 1.2), round(h * 1.2))),
		"flip": cv2.flip(image, 1),
		"center_crop": image[round(h * 0.1):round(h * 0.9), round(w * 0.1):round(w * 0.9)],
		"brightness": cv2.convertScaleAbs(image, alpha=1.2, beta=0),
	}

	for op, result in results.items():
		output = out / f"{path.stem}_{op}{path.suffix}"
		ok, encode = cv2.imencode(path.suffix, result)
		if not ok:
			raise RuntimeError(f"无法输出{output}")
		encode.tofile(output)

end = perf_counter() - start
print(f"open_cv的时间为{end:.4f}秒")

out = base / 'augmented' / 'torchvision'
out.mkdir(parents=True, exist_ok=True)
start = perf_counter()

for path in files:
	image = Image.open(path).convert("RGB")
	w, h = image.size
	results = {
		"rotate": T.rotate(image, 30),
		"resize": T.resize(image, (round(h * 1.2), round(w * 1.2))),
		"flip": T.hflip(image),
		"center_crop": T.center_crop(image, (round(h * 0.8), round(w * 0.8))),
		"brightness": T.adjust_brightness(image, brightness_factor=1.2),
	}

	for op, result in results.items():
		output = out / f"{path.stem}_{op}{path.suffix}"
		result.save(output)

end = perf_counter() - start
print(f"torchvision的时间为{end:.4f}秒")
