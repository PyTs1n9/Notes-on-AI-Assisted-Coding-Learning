import argparse
import statistics
from pathlib import Path

import pandas as pd
from ultralytics import YOLO


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    parser = argparse.ArgumentParser(
        description="Run batch object detection and write a per-image summary."
    )
    parser.add_argument("--weights", required=True, help="Path to a YOLO weights file")
    parser.add_argument("--source", required=True, help="Folder containing input images")
    parser.add_argument("--output", required=True, help="Folder for annotated images and CSV")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = parser.parse_args()

    weights = Path(args.weights).resolve()
    source = Path(args.source).resolve()
    output = Path(args.output).resolve()

    if not weights.is_file():
        raise FileNotFoundError("Weights file does not exist: {}".format(weights))
    if not source.is_dir():
        raise NotADirectoryError("Image folder does not exist: {}".format(source))
    if not 0.0 <= args.conf <= 1.0:
        raise ValueError("--conf must be between 0 and 1")

    image_paths = sorted(
        path for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise ValueError("No supported images were found in: {}".format(source))

    output.mkdir(parents=True, exist_ok=True)
    annotated_dir = output / "annotated"

    model = YOLO(str(weights))
    results = model.predict(
        source=str(source),
        conf=args.conf,
        save=True,
        project=str(output),
        name="annotated",
        exist_ok=True,
        verbose=False,
    )
    if len(results) != len(image_paths):
        raise RuntimeError(
            "Expected {} predictions, received {}".format(
                len(image_paths), len(results)
            )
        )

    rows = []
    all_confidences = []
    for result in results:
        confidences = []
        if result.boxes is not None and len(result.boxes) > 0:
            confidences = result.boxes.conf.detach().cpu().tolist()
            all_confidences.extend(confidences)

        rows.append(
            {
                "image_name": Path(result.path).name,
                "detection_count": len(confidences),
                "max_confidence": max(confidences) if confidences else "",
                "mean_confidence": (
                    sum(confidences) / len(confidences) if confidences else ""
                ),
                "annotated_image": str(annotated_dir / Path(result.path).name),
            }
        )

    saved_images = [
        path for path in annotated_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]
    if len(saved_images) != len(image_paths):
        raise RuntimeError(
            "Expected {} annotated images, found {}".format(
                len(image_paths), len(saved_images)
            )
        )

    summary = pd.DataFrame(rows)
    summary_path = output / "inspection_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    images_with_detections = int((summary["detection_count"] > 0).sum())
    report_lines = [
        "Confidence threshold: {:.2f}".format(args.conf),
        "Images processed: {}".format(len(summary)),
        "Images with detections: {}".format(images_with_detections),
        "Images without detections: {}".format(len(summary) - images_with_detections),
        "Total detections: {}".format(len(all_confidences)),
        "Mean detection confidence: {}".format(
            "{:.4f}".format(statistics.mean(all_confidences))
            if all_confidences else "N/A"
        ),
    ]
    report_path = output / "inspection_report.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\n".join(report_lines))
    print("Summary CSV: {}".format(summary_path))
    print("Report: {}".format(report_path))
    print("Annotated images: {}".format(annotated_dir))


if __name__ == "__main__":
    main()
