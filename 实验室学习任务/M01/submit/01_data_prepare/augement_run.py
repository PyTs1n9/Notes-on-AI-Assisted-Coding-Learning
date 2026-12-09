# 对 augment/ 中的每张原图
# 分别做 +15° 旋转、水平翻转、缩放至 96×96 像素、居中裁切至 96×96 像素。
# 旋转图和翻转图保持原尺寸，四类结果分目录保存。

from pathlib import Path
from PIL import Image
from torchvision.transforms import v2

base = Path(__file__).resolve().parent
input_path = base.parent.parent / 'exam' / 'vision' / 'augment'
for name in ('rotate', 'flip', 'resize', 'crop'):
	(input_path / name).mkdir(exist_ok=True)

for f in sorted(input_path.iterdir()):
	if f.suffix.lower() not in {'.jpg', '.png', '.jpeg', '.bmp', '.webp'} or not f.is_file():
		continue
	img = Image.open(f).convert("RGB")

	out = v2.functional.rotate(img, 15, expand=False, fill=0)
	out.save(input_path / 'rotate' / f.name)

	out = v2.functional.hflip(img)
	out.save(input_path / 'flip' / f.name)

	out = v2.functional.resize(img, (96, 96), interpolation=v2.InterpolationMode.BICUBIC)
	out.save(input_path / 'resize' / f.name)

	t = v2.functional.resize(img, 96, interpolation=v2.InterpolationMode.BICUBIC)
	out = v2.functional.center_crop(t, [96, 96])
	out.save(input_path / 'crop' / f.name)
