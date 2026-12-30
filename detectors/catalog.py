"""Index JPEGs and offline ground truth without decoding images or running models."""
from dataclasses import replace
from pathlib import Path
import os
import random
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq

from .dataset import BDD100KDataset, BDD_TO_COCO

DATA = Path(__file__).parent / "data"


def build_catalog(root=DATA):
    root = Path(root)
    dataset = BDD100KDataset(root)
    rows = []
    for path in dataset.images:
        boxes = [dict(label=b["label"], category_id=BDD_TO_COCO.get(b["label"]), xyxy=b["xyxy"])
                 for b in dataset.labels[path.name]]
        rows.append(dict(image_id=path.stem, path=path.relative_to(root).as_posix(),
                         input_bytes=path.stat().st_size, ground_truth=boxes))
    target = root / "images.parquet"
    with NamedTemporaryFile(dir=root, suffix=".parquet", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        pq.write_table(pa.Table.from_pylist(rows), temp)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def attach_images(tasks, seed, root=DATA):
    catalog = Path(root) / "images.parquet"
    if not catalog.exists():
        build_catalog(root)
    # Ground truth is for offline evaluation only.
    rows = pq.read_table(catalog, columns=["image_id", "input_bytes"]).to_pylist()
    sizes = {r["image_id"]: r["input_bytes"] for r in rows}
    result = []
    for task in tasks:
        image_id = task.image_id
        if image_id is None:
            image_id = random.Random(f"{seed}:image:{task.task_id}").choice(rows)["image_id"]
        result.append(replace(task, image_id=image_id, input_bytes=sizes[image_id]))
    return result
