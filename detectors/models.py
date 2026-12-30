"""Still-image detectors. predict(PIL.Image) returns COCO IDs and pixel xyxy boxes."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

WEIGHTS = Path(__file__).parent / "weights"
# YOLO uses contiguous indices; TF detection exports use original COCO category IDs.
COCO_IDS = [i for i in range(1, 91) if i not in {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}]


@dataclass(frozen=True)
class Detection:
    category_id: int
    score: float
    xyxy: tuple[float, float, float, float]


def parse_boxes(boxes, classes, scores, size, threshold, *, normalized):
    """Convert model yxyx to clipped xyxy in the source image."""
    w, h = size
    result = []
    for box, category, score in zip(boxes, classes, scores, strict=True):
        if not np.isfinite(score) or score < threshold or not np.isfinite(box).all():
            continue
        y1, x1, y2, x2 = box
        coords = np.array([x1, y1, x2, y2], dtype=float)
        if normalized:
            coords *= [w, h, w, h]
        a, b, c, d = np.clip(coords, 0, [w, h, w, h]).tolist()
        if c > a and d > b:
            result.append(Detection(int(category), float(score), (a, b, c, d)))
    return result


class MobileNetV2:
    """Quantized SSD MobileNetV2 COCO, CPU TFLite export."""
    def __init__(self, path=WEIGHTS / "mobilenetv2.tflite"):
        from ai_edge_litert.interpreter import Interpreter
        self.model = Interpreter(model_path=str(path), num_threads=1)
        self.model.allocate_tensors()

    def predict(self, image, threshold=0.5):
        inp = self.model.get_input_details()[0]
        _, h, w, _ = inp["shape"]
        rgb = image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        self.model.set_tensor(inp["index"], np.asarray(rgb, dtype=np.uint8)[None])
        self.model.invoke()
        boxes, ids, scores, count = [self.model.get_tensor(o["index"])[0] for o in self.model.get_output_details()]
        n = int(count)
        return parse_boxes(boxes[:n], ids[:n] + 1, scores[:n], image.size, threshold, normalized=True)


class TinyYOLO:
    """ONNX Model Zoo Tiny YOLOv3, including the export's built-in NMS."""
    def __init__(self, path=WEIGHTS / "tiny-yolov3-11.onnx"):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.model = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def predict(self, image, threshold=0.5):
        w, h = image.size
        scale = min(416 / w, 416 / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        canvas = Image.new("RGB", (416, 416), (128, 128, 128))
        canvas.paste(image.convert("RGB").resize((nw, nh), Image.Resampling.BICUBIC),
                     ((416 - nw) // 2, (416 - nh) // 2))
        tensor = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255
        boxes, scores, indices = self.model.run(None, {"input_1": tensor,
                                                       "image_shape": np.array([[h, w]], dtype=np.float32)})
        batch, classes, index = indices.reshape(-1, 3).T
        return parse_boxes(boxes[batch, index], np.asarray(COCO_IDS)[classes],
                           scores[batch, classes, index], image.size, threshold, normalized=False)


class _SavedDetector:
    def __init__(self, path=None):
        import tensorflow as tf
        self.tf = tf
        folder = Path(path) if path else WEIGHTS / self.archive_name / "saved_model"
        if not (folder / "saved_model.pb").is_file():
            raise FileNotFoundError(f"Extract the official model archive: missing {folder}/saved_model.pb")
        self.model = tf.saved_model.load(str(folder)).signatures["serving_default"]

    def predict(self, image, threshold=0.5):
        tensor = self.tf.convert_to_tensor(np.asarray(image.convert("RGB"))[None], dtype=self.tf.uint8)
        out = self.model(tensor)
        n = int(out["num_detections"].numpy().ravel()[0])
        return parse_boxes(out["detection_boxes"].numpy()[0, :n], out["detection_classes"].numpy()[0, :n],
                           out["detection_scores"].numpy()[0, :n], image.size, threshold, normalized=True)


class RetinaNet(_SavedDetector):
    archive_name = "ssd_resnet50_v1_fpn_640x640_coco17_tpu-8"


class CenterNet(_SavedDetector):
    archive_name = "centernet_resnet50_v1_fpn_512x512_coco17_tpu-8"
