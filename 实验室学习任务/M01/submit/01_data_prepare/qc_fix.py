# qc_fix.py —— 放在 qc/ 目录内运行: python qc_fix.py
# 按颜色分割重生成 YOLO 标签: 0=剩菜(橙) 1=餐具(蓝)；无目标图写空标签文件
import numpy as np
from pathlib import Path
from PIL import Image

for img_path in sorted(Path("../../exam/vision/qc/images").iterdir()):
    if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        continue
    a = np.asarray(Image.open(img_path).convert("RGB")).astype(int)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    H, W = R.shape
    masks = {
        0: (R > 150) & (G > 60) & (G < 200) & (B < 120) & (R - B > 80),  # leftover 剩菜(橙)
        1: (B > 120) & (B - R > 40) & (B - G > 20),                       # utensil 餐具(蓝)
    }
    lines = []
    for cls, m in masks.items():
        ys, xs = np.where(m)
        if len(xs) == 0:
            continue
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        lines.append(f"{cls} {(x0+x1+1)/2/W:.6f} {(y0+y1+1)/2/H:.6f} "
                     f"{(x1-x0+1)/W:.6f} {(y1-y0+1)/H:.6f}")
    out = Path("../../exam/vision/qc/labels") / (img_path.stem + ".txt")
    out.write_text(("\n".join(lines) + "\n") if lines else "")  # 无目标 -> 空文件
    print(out.name, "boxes:", len(lines))
