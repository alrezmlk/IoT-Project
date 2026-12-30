from pathlib import Path
import unittest

from simulator.config import load_config
from simulator.engine import Simulator
from simulator.greedy import choose, edge_wait, local_latency, transfer_time
from simulator.models import Task, TaskCopy


class GreedyTests(unittest.TestCase):
    def setUp(self):
        cfg = load_config(Path(__file__).resolve().parents[1]/"configs/workload.json")
        cfg["soft_policy"] = "greedy"
        self.env = cfg["environment"]
        self.net = self.env["network"]
        self.net.update(soft_input_bytes=0, output_bytes=0, rtt_ms=0, loss_probability=0)
        self.sim = Simulator(cfg, [])
        self.task = Task("incoming", 0, "soft", 0, 20, 1, 1)

    def copy(self, name, kind, duration, deadline=30):
        task = Task(name, 0, kind, 0, deadline, 1, 1)
        return TaskCopy(task, "local", "vehicle_0", duration, queued_ms=0)

    def test_local_slack_and_remaining_work(self):
        cpu = self.sim.processors["vehicle_0"]
        cpu.running = self.copy("running","soft",8)
        self.sim.now = 5
        cpu.queue.extend([self.copy("hard1","hard",3,14), self.copy("hard2","hard",3,16)])
        # Three remaining soft ms plus six new ms cross both reservations [10,16].
        self.assertEqual(local_latency(self.sim,self.task),15)
        self.env["local"]["soft_mean_ms"] = 2
        self.assertEqual(local_latency(self.sim,self.task),5)

    def test_server_queue_and_work_during_upload(self):
        cpu = self.sim.processors["edge_0"]
        cpu.running = self.copy("running","soft",7)
        self.sim.now = 2
        cpu.queue.append(self.copy("waiting","soft",8))
        self.assertEqual(edge_wait(self.sim,cpu,"soft",3),10)
        self.assertEqual(edge_wait(self.sim,cpu,"hard",3),2)
        self.assertEqual(choose(self.sim,self.task),"edge_1")
        self.assertEqual(len(cpu.queue),1)

    def test_large_queue_matches_chronological_aging(self):
        from simulator.policies import edge_priority

        cpu = self.sim.processors["edge_0"]
        jobs = []
        self.sim.now = 50
        for i in range(48):
            c = self.copy(str(i), "hard" if i % 3 else "soft", (i % 5) + 1)
            c.queued_ms = i // 2
            cpu.queue.append(c)
            jobs.append(c)
        for kind in ("hard", "soft"):
            for upload in (0, 13, 43, 200):
                ready = self.sim.now + upload
                clock = self.sim.now
                waiting = jobs.copy()
                while waiting:
                    head = max(waiting, key=lambda c: edge_priority(c, clock, self.env))
                    score = (self.env["hard_priority"] if kind == "hard" else
                             self.env["soft_priority"] + self.env["aging_per_ms"] * (clock - ready))
                    if clock >= ready and score > edge_priority(head, clock, self.env):
                        break
                    clock += head.duration_ms
                    waiting.remove(head)
                self.assertAlmostEqual(edge_wait(self.sim, cpu, kind, upload), max(0, clock - ready))

    def test_ties_and_retries(self):
        self.net.update(loss_probability=.5,max_retries=2,retry_timeout_ms=5)
        self.assertEqual(transfer_time(self.net,1000,8),5.5)
        self.net["loss_probability"] = 0
        for profile in [self.env["local"], *self.env["servers"]]:
            profile["soft_mean_ms"] = 3
        self.assertEqual(choose(self.sim,self.task),"local")
        self.env["local"]["soft_mean_ms"] = 10
        self.assertEqual(choose(self.sim,self.task),"edge_0")

    def test_hard_uses_fast_edge_and_retains_backup(self):
        self.env["servers"][0]["hard_mean_ms"] = 50
        hard = Task("h",0,"hard",0,30,1,1)
        sim = Simulator(self.sim.config,[hard]).run()
        self.assertEqual([c.processor for c in sim.records["h"].copies],["vehicle_0","edge_1"])
