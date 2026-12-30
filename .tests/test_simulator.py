"""Behavior checks with hand-computed answers; no third-party test framework."""

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from simulator.config import load_config, validate_config
from simulator.engine import Simulator
from simulator.models import Task
from simulator.output import result_rows, write_results
from simulator.workload import generate_tasks, load_tasks


ROOT = Path(__file__).resolve().parents[1]


def task(task_id="T", kind="soft", arrival=0, deadline=20, local=4, edge=2,
         vehicle=0, destination=None):
    return Task(task_id, vehicle, kind, arrival, deadline, local, edge, destination)


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / "configs/manual.json")

    def run_tasks(self, tasks):
        return Simulator(self.config, tasks).run()

    def test_manual_example_matches_hand_calculation(self):
        simulation = self.run_tasks(load_tasks(ROOT / "examples/manual_tasks.json"))
        rows, copies = result_rows(simulation)
        intervals = {
            row["copy_id"]: (row["started_ms"], row["compute_finished_ms"])
            for row in copies
        }
        self.assertEqual(intervals, {
            "S1:local": (0, 4), "H1:local": (4, 7), "H1:edge": (1, 3),
            "S2:edge": (3, 6), "S3:local": (7, 9),
        })
        self.assertEqual([row["response_ms"] for row in rows], [4, 2, 4, 6])
        self.assertEqual([row["deadline_met"] for row in rows], [False, True, True, True])
        self.assertEqual(simulation.now, 13)

    def test_hard_copies_link_to_one_parent_and_are_created_together(self):
        simulation = self.run_tasks([task(kind="hard", arrival=7)])
        record = simulation.records["T"]
        self.assertEqual(len(simulation.records), 1)
        self.assertEqual({c.destination for c in record.copies}, {"local", "edge"})
        self.assertTrue(all(c.task is record.task for c in record.copies))
        creation = [e["time_ms"] for e in simulation.events if e["event"] == "create_copy"]
        self.assertEqual(creation, [7, 7])
        # Cancellation is intentionally not part of this milestone.
        self.assertTrue(all(c.status == "completed" for c in record.copies))

    def test_each_vehicle_has_one_shared_cpu_and_edge_is_shared(self):
        self.config["vehicles"] = 2
        simulation = self.run_tasks([
            task("S0", vehicle=0, local=5),
            task("S1", vehicle=1, local=7),
            task("H0", kind="hard", vehicle=0, arrival=1),
            task("H1", kind="hard", vehicle=1, arrival=1),
        ])
        _, copies = result_rows(simulation)
        by_id = {row["copy_id"]: row for row in copies}
        self.assertEqual(by_id["S0:local"]["started_ms"], 0)
        self.assertEqual(by_id["S1:local"]["started_ms"], 0)
        self.assertEqual(by_id["H0:local"]["started_ms"], 5)
        self.assertEqual(by_id["H1:local"]["started_ms"], 7)
        self.assertEqual(by_id["H0:edge"]["started_ms"], 1)
        self.assertEqual(by_id["H1:edge"]["started_ms"], 3)
        for name in simulation.processors:
            intervals = sorted(
                (row["started_ms"], row["compute_finished_ms"])
                for row in copies if row["processor"] == name
            )
            for previous, following in zip(intervals, intervals[1:]):
                self.assertLessEqual(previous[1], following[0])

    def test_network_result_arrival_is_distinct_from_edge_finish(self):
        self.config.update(upload_ms=2, download_ms=4)
        simulation = self.run_tasks([task(kind="hard", deadline=6, local=20, edge=3)])
        rows, copies = result_rows(simulation)
        edge = next(row for row in copies if row["destination"] == "edge")
        self.assertEqual(edge["started_ms"], 2)
        self.assertEqual(edge["compute_finished_ms"], 5)
        self.assertEqual(edge["result_ms"], 9)
        self.assertEqual(rows[0]["response_ms"], 9)
        self.assertFalse(rows[0]["edge_on_time"])
        self.assertFalse(rows[0]["deadline_met"])

    def test_soft_tasks_survive_deadline_and_drain_after_arrivals_stop(self):
        self.config["duration_ms"] = 1
        simulation = self.run_tasks([
            task("S1", local=10, deadline=1),
            task("S2", local=10, deadline=2),
        ])
        rows, copies = result_rows(simulation)
        self.assertEqual([row["first_result_ms"] for row in rows], [10, 20])
        self.assertTrue(all(not row["deadline_met"] for row in rows))
        self.assertTrue(all(row["status"] == "completed" for row in copies))
        self.assertEqual(simulation.now, 20)

    def test_result_at_exact_deadline_is_on_time_for_both_paths(self):
        for destination in ("local", "edge"):
            with self.subTest(destination=destination):
                simulation = self.run_tasks([
                    task(deadline=4, local=4, edge=4, destination=destination),
                ])
                self.assertTrue(simulation.records["T"].deadline_met)
                events = [event["event"] for event in simulation.events if event["time_ms"] == 4]
                self.assertLess(events.index("result"), events.index("deadline"))

    def test_fractional_deadline_uses_same_clock_precision(self):
        simulation = self.run_tasks([task(arrival=0.1, deadline=0.2, local=0.2)])
        self.assertEqual(simulation.records["T"].copies[0].result_ms, 0.3)
        self.assertTrue(simulation.records["T"].deadline_met)

    def test_fifo_keeps_waiting_task_ahead_of_simultaneous_new_arrival(self):
        simulation = self.run_tasks([
            task("A", arrival=0, local=4),
            task("B", arrival=1, local=3),
            task("C", arrival=4, local=2),
        ])
        starts = [(event["task_id"], event["time_ms"])
                  for event in simulation.events if event["event"] == "start"]
        self.assertEqual(starts, [("A", 0), ("B", 4), ("C", 7)])

    def test_processor_speed_scales_execution_time(self):
        self.config.update(local_speed=2, edge_speed=4)
        simulation = self.run_tasks([task(kind="hard", local=8, edge=12)])
        results = {c.destination: c.result_ms for c in simulation.records["T"].copies}
        self.assertEqual(results, {"local": 4, "edge": 3})

    def test_overload_reports_hard_miss_without_claiming_a_guarantee(self):
        self.config.update(upload_ms=20)
        simulation = self.run_tasks([
            task("soft_blocker", local=10),
            task("hard", kind="hard", arrival=1, deadline=3, local=2),
        ])
        record = simulation.records["hard"]
        self.assertFalse(record.deadline_met)
        self.assertEqual(record.copies[0].started_ms, 10)

    def test_soft_routing_selects_exactly_one_path(self):
        for policy, probability, expected in (
            ("local", 0.5, "local"), ("edge", 0.5, "edge"),
            ("random", 0, "local"), ("random", 1, "edge"),
        ):
            with self.subTest(policy=policy, probability=probability):
                self.config.update(soft_policy=policy, soft_edge_probability=probability)
                simulation = self.run_tasks([task()])
                copies = simulation.records["T"].copies
                self.assertEqual(len(copies), 1)
                self.assertEqual(copies[0].destination, expected)

    def test_manual_soft_destination_overrides_routing_policy(self):
        self.config["soft_policy"] = "edge"
        simulation = self.run_tasks([task(destination="local")])
        self.assertEqual(simulation.records["T"].copies[0].destination, "local")

    def test_seed_reproduces_workload_routes_and_all_events(self):
        config = load_config(ROOT / "configs/workload.json")
        first = generate_tasks(config)
        second = generate_tasks(config)
        self.assertEqual(first, second)
        self.assertTrue(all(0 <= t.arrival_ms < config["duration_ms"] for t in first))
        self.assertEqual({t.vehicle_id for t in first}, {0, 1, 2})
        self.assertEqual({t.kind for t in first}, {"hard", "soft"})
        self.assertEqual(Simulator(config, first).run().events,
                         Simulator(config, second).run().events)
        config["soft_policy"] = "local"
        self.assertEqual(first, generate_tasks(config))
        config["seed"] += 1
        self.assertNotEqual(first, generate_tasks(config))

    def test_zero_rates_and_zero_generation_duration_produce_no_tasks(self):
        for settings in (
            {"hard_rate_per_second": 0, "soft_rate_per_second": 0},
            {"duration_ms": 0},
        ):
            with self.subTest(settings=settings):
                config = {**self.config, **settings}
                self.assertEqual(generate_tasks(config), [])

    def test_invalid_config_values_fail_clearly(self):
        for key, value in (
            ("vehicles", 0), ("vehicles", True), ("seed", 1.5),
            ("local_speed", 0), ("edge_speed", -1), ("upload_ms", -1),
            ("duration_ms", float("inf")), ("hard_rate_per_second", -1),
            ("soft_edge_probability", 2), ("soft_policy", "unknown"),
            ("download_ms", float("nan")),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_config({**self.config, key: value})
        config = copy.deepcopy(self.config)
        config["hard_task"]["local_time_ms"] = 0
        with self.assertRaises(ValueError):
            validate_config(config)
        with self.assertRaises(ValueError):
            validate_config({**self.config, "unused_setting": 10})

    def test_invalid_tasks_fail_before_simulation(self):
        for tasks in ([task(), task()], [task(vehicle=1)]):
            with self.assertRaises(ValueError):
                Simulator(self.config, tasks)
        for kwargs in ({"kind": "unknown"}, {"local": 0}, {"arrival": -1},
                       {"kind": "hard", "destination": "edge"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                task(**kwargs)

    def test_export_preserves_parent_counts_and_can_replay(self):
        simulation = self.run_tasks(load_tasks(ROOT / "examples/manual_tasks.json"))
        with tempfile.TemporaryDirectory() as directory:
            summary = write_results(simulation, directory)
            self.assertEqual(summary["tasks_total"], 4)
            self.assertEqual(summary["copies_total"], 5)
            self.assertAlmostEqual(summary["mean_soft_response_ms"], 14 / 3)
            path = Path(directory)
            with (path / "tasks.csv").open(newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)
            self.assertEqual(json.loads((path / "summary.json").read_text()), summary)
            replay = Simulator(load_config(path / "config.json"),
                               load_tasks(path / "workload.json")).run()
            self.assertEqual(simulation.events, replay.events)

    def test_empty_run_writes_headers_and_no_fake_delay(self):
        simulation = self.run_tasks([])
        with tempfile.TemporaryDirectory() as directory:
            summary = write_results(simulation, directory)
            self.assertEqual(summary["tasks_total"], 0)
            self.assertIsNone(summary["mean_soft_response_ms"])
            self.assertEqual(summary["simulation_end_ms"], 0)
            with (Path(directory) / "events.csv").open(newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertIn("time_ms", reader.fieldnames)
                self.assertEqual(list(reader), [])


if __name__ == "__main__":
    unittest.main()
