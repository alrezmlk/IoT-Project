from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow.parquet as pq
from PIL import Image

from simulator.config import load_config
from simulator.engine import Simulator
from simulator.models import Task, TaskCopy, TaskRecord
from simulator.output import result_rows
from simulator.greedy import choose


class VisionTests(unittest.TestCase):
    def test_profiles_images_and_transfers(self):
        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/vision.json")
        cfg["environment"]["network"].update(loss_probability=0, rtt_ms=0, uplink_mbps=8)
        jobs = [Task("a", 0, "hard", 0, 2000, 1, 1)]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "bdd100k/images/100k/val"
            folder.mkdir(parents=True)
            image = folder / "road.jpg"
            Image.new("RGB", (30, 20)).save(image)
            (root / "bdd100k.csv").write_text(
                "image_path,label,xmin,ymin,xmax,ymax\nroad.jpg,car,1,2,20,15\n"
                "road.jpg,traffic sign,3,4,9,10\n")
            cfg["image_data_dir"] = directory
            cfg["soft_policy"] = "greedy"
            sim = Simulator(cfg, jobs)
            task = sim.input_tasks[0]
            self.assertEqual((task.image_id, task.input_bytes), ("road", image.stat().st_size))
            metadata, = pq.read_table(root / "images.parquet").to_pylist()
            self.assertEqual(metadata["ground_truth"][0]["category_id"], 3)
            self.assertIsNone(metadata["ground_truth"][1]["category_id"])
            self.assertEqual(sim.processors["vehicle_0"].profile["parameters_millions"], 6.047647)
            self.assertEqual({sim.processors[k].profile["model"] for k in sim.servers}, {"CenterNet", "RetinaNet50"})
            server = choose(sim, task)
            self.assertEqual(sim.processors[server].profile["model"], "CenterNet")
            sim.run()
            local, edge = sim.records["a"].copies
            self.assertEqual(local.duration_ms, 25.2)
            self.assertEqual(edge.duration_ms, 449)
            self.assertAlmostEqual(edge.queued_ms, image.stat().st_size / 1000)
            tasks, copies = result_rows(sim)
            self.assertEqual((tasks[0]["image_id"], tasks[0]["timely_quality"]), ("road", .3883))
            self.assertEqual([c["model"] for c in copies], ["SSD MobileNetV2", "CenterNet"])
            self.assertEqual(Simulator(cfg, [task]).input_tasks, [task])

    def test_synthetic_prefers_timely_edge_even_if_sample_is_lower(self):
        task = Task("h", 0, "hard", 0, 10, 1, 1)
        loc = TaskCopy(task, "local", "vehicle_0", 1, quality=.9, result_ms=3)
        edge = TaskCopy(task, "edge", "edge_0", 1, quality=.2, result_ms=10)
        record = TaskRecord(task, [loc, edge])
        self.assertIs(record.selected_result(), edge)
        self.assertIs(record.selected_result(benchmark=True), loc)
        edge.result_ms = 11
        self.assertIs(record.selected_result(), loc)
