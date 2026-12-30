import tempfile
import unittest
from pathlib import Path

import pandas as pd

from inference import infer, paired_gain
from simulator.config import load_config
from simulator.models import Task
from simulator.workload import load_tasks


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.cfg = load_config(Path(__file__).resolve().parents[1]/"configs/workload.json")
        self.cfg["duration_ms"] = 20
        env = self.cfg["environment"]
        env["network"].update(rtt_ms=0, hard_input_bytes=0, output_bytes=0, loss_probability=0)
        for profile in [env["local"], *env["servers"]]:
            profile.update(hard_mean_ms=4, soft_mean_ms=3, variance_ms2=0, accuracy_variance=0)
        env["servers"][0]["hard_mean_ms"] = 8

    def run_jobs(self, jobs, policy="random_offload"):
        return infer(self.cfg, jobs, policy, self.path, "check")

    def test_roundtrip_preempt_cancel_and_metrics(self):
        jobs = [Task("h",0,"hard",0,10,1,1), Task("s",0,"soft",5,1,1,1,"local")]
        m = self.run_jobs(jobs)
        tasks = pd.read_parquet(self.path/"tasks.parquet")
        copies = pd.read_parquet(self.path/"copies.parquet")
        intervals = pd.read_parquet(self.path/"intervals.parquet")
        self.assertEqual(list(tasks.task_id), ["h","s"])
        self.assertEqual(len(copies), 3)
        self.assertTrue(pd.isna(copies[copies.status=="canceled"].iloc[0].result_ms))
        s = intervals[intervals.task_id=="s"]
        self.assertEqual(list(zip(s.start_ms,s.end_ms)), [(5,6),(8.5,10.5)])
        self.assertEqual(s.vehicle_id.tolist(), [0,0])
        self.assertEqual((m["soft_p95_ms"],m["soft_median_ms"],m["soft_mean_ms"]), (5.5,5.5,5.5))
        self.assertEqual((m["wasted_ms"],m["saved_ms"],m["overhead_ms"]), (2,2,.5))
        self.assertAlmostEqual(m["util_pct_vehicle_0"],27.5)
        replay = self.run_jobs(load_tasks(self.path/"workload.json"))
        self.assertEqual(replay, m)
        baseline = self.run_jobs(jobs,"local_only")
        self.assertAlmostEqual(paired_gain(m,baseline), .2)

    def test_late_and_empty(self):
        m = self.run_jobs([Task("h",0,"hard",0,1,1,1)])
        self.assertEqual(m["useful_quality"],0)
        self.assertIsNone(m["timely_quality"])
        row = pd.read_parquet(self.path/"tasks.parquet").iloc[0]
        self.assertTrue(pd.isna(row.completion_ms))
        self.assertFalse(pd.isna(row.first_result_ms))
        m = self.run_jobs([])
        self.assertIsNone(m["soft_mean_ms"])
        self.assertIsNone(m["hard_success_pct"])
        self.assertEqual(m["max_queue"],0)
        self.assertTrue(pd.read_parquet(self.path/"intervals.parquet").empty)
