"""Still-image readers for BDD100K validation CSV and D²-City XML."""
import csv
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image


def parse_box(element, label):
    xyxy = tuple(float(element.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr"))
    return {"label": label, "xyxy": xyxy}


class D2CityDataset:
    """Index one annotation XML and read individual image files on demand."""
    def __init__(self, annotations, images):
        xml = Path(annotations)
        self.root = Path(images)
        root = ET.parse(xml).getroot()
        self.frames = []
        for image in root.findall("image"):
            objects = [parse_box(box, box.attrib["label"]) for box in image.findall("box")]
            self.frames.append((image.attrib["name"], objects))
        if self.frames:
            return
        # Fully annotated tracking clips: DiDi meta dimensions or standard CVAT metadata.
        count = next((root.findtext(p) for p in ("meta/frame_num", "meta/frame_count", "meta/task/size")
                      if root.findtext(p) is not None), None)
        tracks = root.findall("track")
        if count is None and tracks:
            meta = root.find("meta")
            if meta is not None and len(meta) and (meta[0].text or "").strip().isdigit():
                count = meta[0].text
        if count is None:
            raise ValueError("Expected image entries or a fully annotated track XML with a frame count")
        labels = defaultdict(list)
        for track in tracks:
            for box in track.findall("box"):
                if box.get("outside", "0") != "1":
                    frame = int(box.attrib["frame"])
                    if not 0 <= frame < int(count):
                        raise ValueError(f"Frame {frame} outside clip of {count} frames")
                    labels[frame].append(parse_box(box, track.attrib["label"]))
        self.frames = [(f"{xml.stem}_{i}.jpg", labels[i]) for i in range(int(count))]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        name, labels = self.frames[index]
        with Image.open(self.root / name) as image:
            return image.convert("RGB"), labels


class BDD100KDataset:
    """Read the Hirundo validation ZIP after extraction; keep original BDD labels."""
    def __init__(self, root=Path(__file__).parent / "data"):
        root = Path(root)
        folder = root / "bdd100k/images/100k/val"
        self.images = sorted(folder.glob("*.jpg"))
        if not self.images:
            raise FileNotFoundError(f"No validation images in {folder}")
        self.labels = {path.name: [] for path in self.images}
        with (root / "bdd100k.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                name = Path(row["image_path"]).name
                coords = tuple(float(row[key]) for key in ("xmin", "ymin", "xmax", "ymax"))
                self.labels[name].append({"label": row["label"], "xyxy": coords})

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        with Image.open(path) as image:
            return image.convert("RGB"), self.labels[path.name]


# Only direct class matches. For example, BDD's generic traffic sign is broader
# than COCO's stop sign. Keep all original labels available to callers.
BDD_TO_COCO = {
    "pedestrian": 1, "bicycle": 2, "car": 3, "motorcycle": 4,
    "bus": 6, "train": 7, "truck": 8, "traffic light": 10,
}
