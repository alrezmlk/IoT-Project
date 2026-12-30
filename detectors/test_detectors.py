import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset import BDD100KDataset, D2CityDataset
from .models import CenterNet, MobileNetV2, RetinaNet, TinyYOLO, WEIGHTS, parse_boxes


class ParserTests(unittest.TestCase):
    def test_bdd_csv_and_unlabelled_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "bdd100k/images/100k/val"
            folder.mkdir(parents=True)
            for name in ["a.jpg", "b.jpg"]:
                Image.new("RGB", (12, 8)).save(folder / name)
            (root / "bdd100k.csv").write_text(
                "image_path,bbox_id,label,xmin,ymin,xmax,ymax\n"
                "/bdd100k/images/100k/val/a.jpg,0,traffic light,1,2,8,7\n")
            dataset = BDD100KDataset(root)
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset[0][1], [{"label": "traffic light", "xyxy": (1, 2, 8, 7)}])
            self.assertEqual(dataset[1][1], [])

    def test_track_frames_and_outside(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xml = root / "clip.xml"
            xml.write_text('<annotations><meta><frame_num>2</frame_num></meta><track label="van">'
                           '<box frame="0" xtl="1" ytl="2" xbr="8" ybr="7"/>'
                           '<box frame="1" outside="1"/></track></annotations>')
            for i in range(2):
                Image.new("RGB", (12, 8)).save(root / f"clip_{i}.jpg")
            dataset = D2CityDataset(xml, root)
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset[0][1], [{"label":"van", "xyxy":(1, 2, 8, 7)}])
            self.assertEqual(dataset[1][0].size, (12, 8))
            self.assertEqual(dataset[1][1], [])

    def test_image_xml(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xml = root / "keyframes.xml"
            xml.write_text('<annotations><image name="road.jpg"><box label="car" xtl="0" '
                           'ytl="1" xbr="5" ybr="6"/></image></annotations>')
            Image.new("L", (10, 10)).save(root / "road.jpg")
            image, labels = D2CityDataset(xml, root)[0]
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(labels[0]["label"], "car")

    def test_clip_scale_and_threshold(self):
        det = parse_boxes([[-.1,.25,.5,1.1],[0,0,1,1]], [3,8], [.8,.1],
                          (200,100), .5, normalized=True)
        self.assertEqual(len(det),1)
        self.assertEqual(det[0].xyxy,(50,0,200,50))

    @unittest.skipUnless(importlib.util.find_spec("tensorflow"), "optional cloud runtime")
    def test_cloud_savedmodel_contract(self):
        import tensorflow as tf

        class Fixture(tf.Module):
            @tf.function(input_signature=[tf.TensorSpec([1,None,None,3], tf.uint8)])
            def detect(self, image):
                return {"num_detections":tf.constant([1.]), "detection_boxes":tf.constant([[[0.,.25,.5,1.]]]),
                        "detection_scores":tf.constant([[.9]]), "detection_classes":tf.constant([[3.]])}

        with tempfile.TemporaryDirectory() as tmp:
            fixture = Fixture()
            tf.saved_model.save(fixture, tmp, signatures={"serving_default":fixture.detect})
            for cls in (RetinaNet, CenterNet):
                row, = cls(tmp).predict(Image.new("RGB",(200,100)))
                self.assertEqual((row.category_id,row.xyxy),(3,(50,0,200,50)))


class InstalledWeightsTests(unittest.TestCase):
    def test_available_weights(self):
        image = Image.new("RGB", (256, 192))
        tested = 0
        for cls, runtime, file in ((MobileNetV2, "ai_edge_litert", WEIGHTS/"mobilenetv2.tflite"),
                          (TinyYOLO, "onnxruntime", WEIGHTS/"tiny-yolov3-11.onnx"),
                          (RetinaNet, "tensorflow", WEIGHTS/RetinaNet.archive_name/"saved_model/saved_model.pb"),
                          (CenterNet, "tensorflow", WEIGHTS/CenterNet.archive_name/"saved_model/saved_model.pb")):
            if file.exists() and importlib.util.find_spec(runtime):
                rows = cls().predict(image)
                self.assertIsInstance(rows, list)
                for r in rows:
                    self.assertTrue(np.isfinite(r.xyxy).all())
                tested += 1
        if not tested:
            self.skipTest("No matching pretrained weights and runtime installed")


if __name__ == "__main__":
    unittest.main()
