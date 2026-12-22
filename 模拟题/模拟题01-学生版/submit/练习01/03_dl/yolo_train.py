import os
from pathlib import Path
from shutil import copy2

import pandas as pd
import torch
import yaml
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"

from ultralytics import YOLO

output_dir = Path(__file__).resolve().parent
root = output_dir.parents[2]
resources = root / "练习资源"
dataset_dir = resources / "目标检测数据"
test_dir = resources / "测试图片"
weight_path = resources / "预训练权重" / "yolov8n.pt"

data_yaml = output_dir.parent / "01_data_prepare" / "data.yaml"
best_path = output_dir / "best_yolo.pt"
prediction_dir = output_dir / "test_predictions"

# 1. 检查本地数据和权重，更新任务一的数据配置。
for folder in (dataset_dir / "images/train", dataset_dir / "images/val", test_dir):
    if not folder.is_dir():
        raise FileNotFoundError(folder)

if not weight_path.is_file():
    raise FileNotFoundError(weight_path)

source_yaml = data_yaml if data_yaml.is_file() else dataset_dir / "data.yaml"
config = yaml.safe_load(source_yaml.read_text(encoding="utf-8-sig"))
config["path"] = dataset_dir.as_posix()
config["train"] = "images/train"
config["val"] = "images/val"
config.pop("download", None)

data_yaml.parent.mkdir(parents=True, exist_ok=True)
data_yaml.write_text(
    yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
    encoding="utf-8",
)

# 2. 加载本地权重，训练 5 轮。
device = 0 if torch.cuda.is_available() else "cpu"
model = YOLO(str(weight_path))

metrics = model.train(
    data=str(data_yaml),
    epochs=5,
    imgsz=640,
    batch=16,
    device=device,
    workers=0,
    amp=False,
    project=str(output_dir),
    name="yolo_training",
)

# 3. 保存最佳权重和最终验证指标。每轮日志由 YOLO 写入 results.csv。
copy2(model.trainer.best, best_path)
pd.DataFrame([metrics.results_dict]).to_csv(
    output_dir / "yolo_val_metrics.csv", index=False, encoding="utf-8-sig"
)

# 4. 用最佳权重推理，保存标注图和每个检测框的置信度。
prediction_dir.mkdir(parents=True, exist_ok=True)
best_model = YOLO(str(best_path))
rows = []

results = best_model.predict(
    source=str(test_dir),
    imgsz=640,
    conf=0.25,
    device=device,
    stream=True,
    verbose=False,
)

for result in results:
    image_name = Path(result.path).name
    result.save(filename=str(prediction_dir / image_name))

    for class_id, confidence in zip(result.boxes.cls, result.boxes.conf):
        class_id = int(class_id)
        rows.append((image_name, class_id, result.names[class_id], float(confidence)))

pd.DataFrame(
    rows, columns=["image", "class_id", "class_name", "confidence"]
).to_csv(output_dir / "yolo_confidence.csv", index=False, encoding="utf-8-sig")

print(f"训练日志：{model.trainer.save_dir / 'results.csv'}")
print(f"输出目录：{output_dir}")