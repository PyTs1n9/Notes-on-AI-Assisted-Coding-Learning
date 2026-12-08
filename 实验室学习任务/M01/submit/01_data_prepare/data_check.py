from pathlib import Path
import json

output_dir = Path(__file__).resolve().parent
root = output_dir.parent.parent / "exam" / "vision" / "detection"

result = {}

for split in ["train", "val"]:
    imgs = []
    labels = []

    for p in (root / "images" / split).iterdir():
        if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
            imgs.append(p.stem)

    for p in (root / "labels" / split).glob("*.txt"):
        if p.is_file():
            labels.append(p.stem)

    result[split] = {
        "图片数量": len(imgs),
        "标签数量": len(labels),
        "缺标签": sorted(set(imgs) - set(labels)),
        "缺图片": sorted(set(labels) - set(imgs))
    }

text = json.dumps(result, ensure_ascii=False, indent=2)
print(text)
(output_dir / "data_checks.json").write_text(text, encoding="utf-8")