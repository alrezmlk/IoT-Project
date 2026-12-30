"""Run every installed project detector on the same three BDD100K images."""
from math import isfinite

from .dataset import BDD100KDataset
from .models import COCO_IDS, CenterNet, MobileNetV2, RetinaNet, TinyYOLO


def main():
    dataset = BDD100KDataset()
    indices = [0, len(dataset) // 2, len(dataset) - 1]
    for cls in (MobileNetV2, TinyYOLO, RetinaNet, CenterNet):
        model = cls()
        for index in indices:
            image, labels = dataset[index]
            w, h = image.size
            rows = model.predict(image, threshold=0.5)
            for row in rows:
                x1, y1, x2, y2 = row.xyxy
                assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
                assert isfinite(row.score) and 0.5 <= row.score <= 1
                assert row.category_id in COCO_IDS
            print(cls.__name__, dataset.images[index].name,
                  f"{len(rows)} predictions, {len(labels)} annotations", flush=True)


if __name__ == "__main__":
    main()
