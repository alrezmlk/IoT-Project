| Model | Learned parameters | Mean latency (ms/image) | mAP@0.50 | Preprocessing |
|---|---:|---:|---:|---|
| SSD MobileNetV2 | 6,047,647 | 26.2 | 9.96% | RGB uint8, resize to 300×300 |
| Tiny YOLOv3 | 8,852,366 | 57.7 | 3.92% | 416×416 letterbox, RGB float32 / 255, CHW |
| RetinaNet50 | 32,840,570 | 6369.7 | 30.59% | RGB uint8, internal resize to 640×640 |
| CenterNet | 27,326,214 | 470.7 | 29.96% | RGB uint8, preserve aspect ratio and pad to 512×512 |

BDD100K validation: 10,000 front-facing road photographs (RGB JPEG, 1280×720).

Benchmark: 200 images, seed 42, batch size 1. Latency includes preprocessing, inference and output parsing after one warm-up. Image decoding and model loading are excluded.

$\mathrm{mAP@0.50}=\frac{1}{C}\sum_{c=1}^{C}\mathrm{AP}_c$. C = 7 shared classes with ground truth in the sample. A true positive matches one unused same-class box at IoU ≥ 0.50. AP averages interpolated precision over 101 recall levels, using the detections returned by each export in descending confidence order.
