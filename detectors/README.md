# Still-image detectors

Run commands from `Project/`. The detector classes take a Pillow image and return a list of `Detection(category_id, score, xyxy)`. Predictions use original COCO category IDs and pixel coordinates in the original image. Each dataset reader preserves the original annotation labels.

## Run on BDD100K validation

From `Project/`, run `detectors/.venv/bin/python -m detectors.check` to exercise all four CPU models on the same three images. Run `detectors/.venv/bin/python -m unittest -v detectors.test_detectors` for the parser and model tests.

To recreate the detector environment with Python 3.12, run `python3.12 -m venv detectors/.venv` and then `detectors/.venv/bin/python -m pip install -r detectors/requirements.txt`.

Extract the [Hirundo validation ZIP](https://huggingface.co/datasets/hirundo-io/bdd100k-val/resolve/main/bdd100k_val_hirundo.zip?download=true) under `detectors/data/`. The reader expects `bdd100k.csv` and `bdd100k/images/100k/val/*.jpg` there. Input images are loaded on demand. Ground truth uses native BDD class names and pixel XYXY boxes. For comparisons, `BDD_TO_COCO` in `dataset.py` lists the eight directly shared classes. The remaining BDD labels are preserved.

```python
from detectors.dataset import BDD100KDataset
from detectors.models import RetinaNet

dataset = BDD100KDataset()
image, labels = dataset[0]
model = RetinaNet()
predictions = model.predict(image)
```

## Local weights

The weights have been placed in `detectors/weights/`. To restore them in a fresh checkout:

```bash
mkdir -p detectors/weights
curl -fL --max-filesize 100000000 https://raw.githubusercontent.com/google-coral/test_data/master/ssd_mobilenet_v2_coco_quant_postprocess.tflite -o detectors/weights/mobilenetv2.tflite
curl -fL --max-filesize 100000000 https://media.githubusercontent.com/media/onnx/models/main/validated/vision/object_detection_segmentation/tiny-yolov3/model/tiny-yolov3-11.onnx -o detectors/weights/tiny-yolov3-11.onnx
```

| Class | Export | SHA-256 |
|---|---|---|
| MobileNetV2 | Google Coral SSD MobileNetV2, 300×300 quantized, CPU | 42fb3d70ffb7bb37dd518f730f7be784b831c2078f30c497d0019cc2e987fa26 |
| TinyYOLO | ONNX Model Zoo Tiny YOLOv3, 416×416 letterbox, built-in NMS | f715cc2d99740d22d312777e20d9de2b2ecdc250155be8fd3752ce7e8b823521 |

## Cloud weights (manual)

Both use the TensorFlow Object Detection API's COCO 2017 SavedModel signature. The wrappers import their runtimes on demand.

Download whichever archive you want to run and extract it into `detectors/weights/`, preserving the top-level directory. Each wrapper expects `detectors/weights/<archive name without .tar.gz>/saved_model/saved_model.pb` and the corresponding variables. A custom SavedModel folder can also be passed to the constructor.

| Class | Official model archive | Download size |
|---|---|---:|
| RetinaNet | [ResNet50 V1 FPN 640×640 (RetinaNet50)](https://storage.googleapis.com/download.tensorflow.org/models/object_detection/tf2/20200711/ssd_resnet50_v1_fpn_640x640_coco17_tpu-8.tar.gz) | 244,817,203 bytes |
| CenterNet | [ResNet50 V1 FPN 512×512](https://storage.googleapis.com/download.tensorflow.org/models/object_detection/tf2/20200711/centernet_resnet50_v1_fpn_512x512_coco17_tpu-8.tar.gz) | 204,067,969 bytes |

## D²-City still images (manual)

Get a matching video and tracking annotation split from the [DiDi AI Labs dataset on Science Data Bank](https://www.scidb.cn/en/detail?dataSetId=804399692560465920). Put the extracted assets under `detectors/data/d2city/`. One fully annotated clip is sufficient for a first check. The reader handles one annotation XML per instance and loads one image at a time.

For example, place a matching pair in that folder as `clip.mp4` and `clip.xml`. Extract the frames once (FFmpeg, zero-based numbering):

```bash
mkdir -p detectors/data/d2city/frames
ffmpeg -i detectors/data/d2city/clip.mp4 -map 0:v:0 -fps_mode passthrough -start_number 0 detectors/data/d2city/frames/clip_%d.jpg
```

For track XML the image filenames must be `<XML stem>_<frame number>.jpg`. Use fully frame-annotated tracking clips here; sparse keyframe tracks require different handling. For CVAT image XML, use the filenames in each image element directly. Boxes marked outside a track are skipped.

```python
from detectors.dataset import D2CityDataset
from detectors.models import MobileNetV2, TinyYOLO, RetinaNet, CenterNet

dataset = D2CityDataset("detectors/data/d2city/clip.xml", "detectors/data/d2city/frames")
image, labels = dataset[0]
predictions = MobileNetV2().predict(image, threshold=0.5)
```
