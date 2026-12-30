"""Run from Project/ with detectors/.venv/bin/python -m detectors.benchmark."""
import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from .dataset import BDD100KDataset, BDD_TO_COCO
from .models import CenterNet, MobileNetV2, RetinaNet, TinyYOLO

# Learned parameter counts from the four local inference exports.
MODELS = [
    (MobileNetV2, 6_047_647, "SSD MobileNetV2", "RGB uint8, resize to 300×300"),
    (TinyYOLO, 8_852_366, "Tiny YOLOv3", "416×416 letterbox, RGB float32 / 255, CHW"),
    (RetinaNet, 32_840_570, "RetinaNet50", "RGB uint8, internal resize to 640×640"),
    (CenterNet, 27_326_214, "CenterNet", "RGB uint8, preserve aspect ratio and pad to 512×512"),
]


def iou(a, b):
    x, y, right, bottom = a
    u, v, end, base = b
    intersection = max(0, min(right, end) - max(x, u)) * max(0, min(bottom, base) - max(y, v))
    union = (right - x) * (bottom - y) + (end - u) * (base - v) - intersection
    return intersection / union if union > 0 else 0


def record_predictions(predictions, labels, totals, ranked):
    remaining = defaultdict(list)
    for label in labels:
        category = BDD_TO_COCO.get(label["label"])
        if category is not None:
            remaining[category].append(label["xyxy"])
            totals[category] += 1

    for row in sorted(predictions, key=lambda item: -item.score):
        if row.category_id not in BDD_TO_COCO.values():
            continue
        boxes = remaining[row.category_id]
        overlaps = [iou(row.xyxy, box) for box in boxes]
        best = max(overlaps, default=0)
        matched = best >= 0.5
        if matched:
            boxes.pop(overlaps.index(best))
        ranked[row.category_id].append((row.score, matched))


def mean_ap(totals, ranked):
    aps = []
    for category, count in totals.items():
        ordered = sorted(ranked[category], key=lambda entry: -entry[0])
        true_positives = np.cumsum([matched for _, matched in ordered])
        recall = true_positives / count
        precision = true_positives / np.arange(1, len(ordered) + 1)
        aps.append(np.mean([precision[recall >= r].max(initial=0)
                            for r in np.linspace(0, 1, 101)]))
    return f"{100 * np.mean(aps):.2f}%" if aps else "N/A"


def main():
    parser = argparse.ArgumentParser(description="Benchmark four detectors on the same BDD100K images.")
    parser.add_argument("--images", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "4")
    ds = BDD100KDataset()
    if not 1 <= args.images <= len(ds):
        parser.error(f"--images must be between 1 and {len(ds)}")
    indices = random.Random(args.seed).sample(range(len(ds)), args.images)
    path = Path(__file__).with_name("benchmark.md")
    table = ["| Model | Learned parameters | Mean latency (ms/image) | mAP@0.50 | Preprocessing |",
             "|---|---:|---:|---:|---|"]
    for cls, parameters, name, preprocessing in MODELS:
        print(f"{name}: loading and warming up...", flush=True)
        model = cls()
        model.predict(ds[indices[0]][0], threshold=0)
        elapsed = 0
        totals, ranked = Counter(), defaultdict(list)
        for number, index in enumerate(indices, start=1):
            image, labels = ds[index]
            start = perf_counter()
            predictions = model.predict(image, threshold=0)
            elapsed += perf_counter() - start
            record_predictions(predictions, labels, totals, ranked)
            print(f"{name}: {number}/{args.images}", flush=True)
        table.append(f"| {name} | {parameters:,} | {1000 * elapsed / args.images:.1f} | "
                     f"{mean_ap(totals, ranked)} | {preprocessing} |")
        notes = [
            f"BDD100K validation: {len(ds):,} front-facing road photographs (RGB JPEG, 1280×720).",
            f"Benchmark: {args.images} images, seed {args.seed}, batch size 1. "
            "Latency includes preprocessing, inference and output parsing after one warm-up. "
            "Image decoding and model loading are excluded.",
            r"$\mathrm{mAP@0.50}=\frac{1}{C}\sum_{c=1}^{C}\mathrm{AP}_c$. "
            f"C = {len(totals)} shared classes with ground truth in the sample. "
            "A true positive matches one unused same-class box at IoU ≥ 0.50. "
            "AP averages interpolated precision over 101 recall levels, using the detections "
            "returned by each export in descending confidence order.",
        ]
        path.write_text("\n".join(table) + "\n\n" + "\n\n".join(notes) + "\n", encoding="utf-8")
        print(f"Saved {name} to {path}", flush=True)
        del model


if __name__ == "__main__":
    main()
