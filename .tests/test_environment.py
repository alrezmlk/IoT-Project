import unittest
from pathlib import Path
from unittest.mock import Mock

from simulator.config import load_config
from simulator.engine import Simulator
from simulator.models import Task
from simulator.output import result_rows


def job(name, kind="hard", at=0, deadline=10, route=None, vehicle=0):
    return Task(name, vehicle, kind, at, deadline, 1, 1, route)


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(Path(__file__).resolve().parents[1] / "configs/workload.json")
        self.env = self.cfg["environment"]
        self.net = self.env["network"]
        self.net.update(loss_probability=0, hard_input_bytes=0, soft_input_bytes=0,
                        output_bytes=0, rtt_ms=0)
        for profile in [self.env["local"], *self.env["servers"]]:
            profile.update(hard_mean_ms=4, soft_mean_ms=12, variance_ms2=0, accuracy_variance=0)

    def simulate(self, *tasks):
        return Simulator(self.cfg, tasks).run()

    def test_parallel_servers_and_vehicle_cpus(self):
        tasks = [job(str(i), "soft", vehicle=i, route="local") for i in range(3)]
        tasks += [job(server, "soft", route=server) for server in ("edge_0", "edge_1")]
        rows, copies = result_rows(self.simulate(*tasks))
        self.assertEqual(len(rows), 5)
        self.assertEqual(len({c["processor"] for c in copies}), 5)
        self.assertTrue(all(c["started_ms"] == 0 for c in copies))

    def test_backward_reservations_and_soft_resume(self):
        self.env["local_only"] = True
        sim = self.simulate(job("s", "soft", route="edge"), job("a"), job("b", deadline=12))
        self.assertEqual([(e["time_ms"], e["event"], e["task_id"]) for e in sim.events
                          if e["event"] in ("start", "preempt", "resume")],
                         [(0, "start", "s"), (4, "preempt", "s"), (4, "start", "a"),
                          (8, "start", "b"), (12, "resume", "s")])
        self.assertFalse(any("upload" in e["event"] for e in sim.events))
        self.assertEqual(sim.records["s"].copies[0].result_ms, 20)

    def test_running_cancel_consumes_cpu_and_stale_finish_is_ignored(self):
        self.env["servers"][0]["hard_mean_ms"] = 8
        sim = self.simulate(job("h"), job("s", "soft", at=7, route="local"))
        backup = sim.records["h"].copies[0]
        self.assertEqual((backup.spent_ms, backup.canceled_ms, backup.overhead_ms), (2, 8, .5))
        self.assertIsNone(backup.result_ms)
        self.assertEqual(sim.records["s"].copies[0].started_ms, 8.5)

    def test_exact_deadline_selects_better_quality_and_late_edge_is_excluded(self):
        for duration, expected in [(2,.85), (10,.85), (11,.65)]:
            self.env["servers"][0]["hard_mean_ms"] = duration
            sim = self.simulate(job("h"))
            self.assertAlmostEqual(result_rows(sim)[0][0]["timely_quality"], expected)
            backup = sim.records["h"].copies[0]
            self.assertEqual(backup.status, "canceled" if duration == 2 else "completed")

    def test_retry_both_directions_without_repeating_compute(self):
        self.net.update(soft_input_bytes=1000, output_bytes=500, uplink_mbps=8,
                        downlink_mbps=4, rtt_ms=4, retry_timeout_ms=5, loss_probability=.5)
        sim = Simulator(self.cfg, [job("s", "soft", route="edge_1")])
        sim.network_rng.random = Mock(side_effect=[0,1,0,1])
        sim.run()
        copy = sim.records["s"].copies[0]
        self.assertEqual((copy.upload_attempts, copy.download_attempts), (2,2))
        self.assertEqual(copy.result_ms, 4*3 + 2*5 + 12)
        self.assertEqual(copy.spent_ms, 12)

    def test_exhaustion_in_both_directions_recovers_single_soft_copy(self):
        self.net["loss_probability"] = .5
        for draws, wasted in [([0]*4, 0), ([1]+[0]*4, 12)]:
            sim = Simulator(self.cfg, [job("s", "soft", route="edge")])
            sim.network_rng.random = Mock(side_effect=draws)
            sim.run()
            record = sim.records["s"]
            self.assertEqual(len(record.copies), 1)
            copy = record.copies[0]
            self.assertEqual((copy.destination, copy.edge_spent_ms, copy.spent_ms), ("local", wasted, 12))
            self.assertEqual(max(copy.upload_attempts, copy.download_attempts), 4)

    def test_aging_beats_new_hard_and_infeasible_work_is_logged(self):
        self.env["aging_per_ms"] = .1
        # A pinned soft job occupies server 0 for 12 ms. The first auto-routed
        # hard also chooses server 0 and competes with the waiting soft.
        sim = self.simulate(job("block","soft",route="edge_0"), job("old","soft",route="edge_0"),
                            job("urgent",at=11,deadline=1))
        self.assertEqual(sim.records["old"].copies[0].started_ms, 12)
        self.assertEqual(sim.records["urgent"].copies[1].started_ms, 24)
        self.assertFalse(sim.records["urgent"].deadline_met)
        self.assertTrue(any(e["event"] == "infeasible" for e in sim.events))
