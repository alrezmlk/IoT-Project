"""Vehicle and edge discrete-event simulation. No real-time sleeping or ML."""

import heapq
import itertools
import random

from .profiles import benchmark_environment
from .greedy import choose as greedy_destination
from .policies import edge_head, reservation, sample_profile
from .config import check_number, validate_config
from .models import EdgeQueue, Processor, TaskCopy, TaskRecord, milliseconds


# At equal times, results are handled before deadline checks. CPU dispatch happens
# after ALL events at that time, so existing queued work keeps its FIFO position.
EVENT_ORDER = {
    "finish": 0,
    "result": 1,
    "transfer_end": 1,
    "retry": 2,
    "wake": 3,
    "upload_finished": 2,
    "arrival": 3,
    "deadline": 4,
}


class Simulator:
    def __init__(self, config, tasks, route_soft=None):
        self.route_soft = route_soft
        self.config = validate_config(config)
        self.input_tasks = list(tasks)
        self.now = 0.0
        self.events = []
        self.records = {}
        self.processors = {
            f"vehicle_{i}": Processor(f"vehicle_{i}")
            for i in range(config["vehicles"])
        }
        self.env = config.get("environment")
        if config.get("profile_mode") == "benchmark":
            from detectors.catalog import attach_images, DATA
            self.env = benchmark_environment(self.env, config["seed"])
            self.input_tasks = attach_images(self.input_tasks, config["seed"], config.get("image_data_dir", DATA))
        self.servers = [f"edge_{i}" for i in range(len(self.env["servers"]))] if self.env else ["edge"]
        self.server_cycle = itertools.cycle(self.servers)
        self.processors.update({name: Processor(name) for name in self.servers})
        if self.env:
            for cpu in self.processors.values():
                cpu.profile = self.env["local"]
            for name, profile in zip(self.servers, self.env["servers"]):
                self.processors[name].profile = profile
                self.processors[name].queue = EdgeQueue()
        self.dispatch_order = {name: i for i, name in enumerate(self.processors)}
        self.changed = set()
        self.network_rng = random.Random(f'{config["seed"]}:network')
        self.pending = []
        self.sequence = itertools.count()
        # A distinct seed avoids reusing the arrival generator's random sequence.
        self.routing_rng = random.Random(f'{config["seed"]}:routing')
        self.has_run = False

        seen = set()
        for task in self.input_tasks:
            if task.task_id in seen:
                raise ValueError(f"Duplicate task_id: {task.task_id}")
            if task.vehicle_id >= config["vehicles"]:
                raise ValueError(f"Unknown vehicle_id: {task.vehicle_id}")
            if task.soft_destination and task.soft_destination.startswith("edge_") and task.soft_destination not in self.servers:
                raise ValueError(f"Unknown edge server: {task.soft_destination}")
            seen.add(task.task_id)
            for destination in ("local", "edge"):
                duration = getattr(task, f"{destination}_time_ms") / config[f"{destination}_speed"]
                check_number("scaled execution time", duration, strictly_positive=True)
                if milliseconds(duration) == 0:
                    raise ValueError("Execution time is below the clock resolution (1e-9 ms)")
            check_number("absolute deadline", task.deadline_ms)
            self._schedule(task.arrival_ms, "arrival", task)

    def _schedule(self, time, event, payload):
        check_number("event time", time)
        heapq.heappush(self.pending, (
            milliseconds(time), EVENT_ORDER[event], next(self.sequence), event, payload,
        ))

    def _log(self, event, task, copy=None, detail=""):
        self.events.append({
            "time_ms": self.now,
            "event": event,
            "task_id": task.task_id,
            "vehicle_id": task.vehicle_id,
            "kind": task.kind,
            "copy_id": copy.copy_id if copy else "",
            "processor": copy.processor if copy else "",
            "detail": detail,
        })

    def run(self):
        if self.has_run:
            raise ValueError("Create a new Simulator for each run")
        self.has_run = True
        handlers = {
            "arrival": self._arrive,
            "transfer_end": self._transfer_end,
            "retry": lambda payload: self._transfer(*payload),
            "wake": self.changed.add,
            "upload_finished": self._upload_finished,
            "finish": self._finish,
            "result": self._result,
            "deadline": self._deadline,
        }
        while self.pending:
            self.now = self.pending[0][0]
            while self.pending and self.pending[0][0] == self.now:
                _, _, _, event, payload = heapq.heappop(self.pending)
                handlers[event](payload)
            self._dispatch()
        return self

    def _arrive(self, task):
        record = TaskRecord(task)
        self.records[task.task_id] = record
        self._log("arrival", task, detail=f"deadline_ms={task.deadline_ms}")
        self._schedule(task.deadline_ms, "deadline", record)

        if self.env and self.env["local_only"]:
            destinations = ("local",)
        elif task.kind == "hard":
            server = greedy_destination(self, task) if self.config["soft_policy"] == "greedy" else "edge"
            destinations = ("local", server)
        else:
            destination = task.soft_destination
            if destination is None:
                destination = self.route_soft(self, task) if self.route_soft else self.config["soft_policy"]
            if destination == "greedy":
                destination = greedy_destination(self, task)
            if destination not in ("random", "local", "edge", *self.servers):
                raise ValueError(f"Invalid soft routing decision: {destination}")
            if destination == "random":
                destination = ("edge" if self.routing_rng.random() <
                               self.config["soft_edge_probability"] else "local")
            destinations = (destination,)
            self._log("route", task, detail=destination)

        for destination in destinations:
            if destination == "local":
                processor = f"vehicle_{task.vehicle_id}"
            else:
                processor = next(self.server_cycle) if destination == "edge" else destination
                destination = "edge"
            duration, quality = self._sample(task, processor, destination)
            copy = TaskCopy(task, destination, processor, duration, quality=quality)
            if destination == "edge":
                copy.original_server = processor
            record.copies.append(copy)
            self._log("create_copy", task, copy)
            if destination == "local":
                self._enqueue(copy)
            elif self.env:
                self._transfer(copy, "upload")
            else:
                copy.status = "uploading"
                self._log("upload_start", task, copy)
                self._schedule(self.now + self.config["upload_ms"], "upload_finished", copy)

    def _sample(self, task, processor, destination):
        speed = self.config[f"{destination}_speed"]
        if not self.env:
            return milliseconds(getattr(task, f"{destination}_time_ms") / speed), None
        profile = self.env["local"] if destination == "local" else self.env["servers"][self.servers.index(processor)]
        if "model" in profile:
            scale = self.env["density"] if task.kind == "hard" else 1
            return milliseconds(profile["mean_latency_ms"] * scale / speed), profile["map50"]
        # The same task on the same processor draws the same sample across experiments.
        rng = random.Random(f'{self.config["seed"]}:{task.task_id}:{processor}')
        return sample_profile(profile, task.kind, speed, self.env["density"], rng)

    def input_size(self, task):
        if self.config.get("profile_mode") == "benchmark":
            return task.input_bytes
        return self.env["network"][f"{task.kind}_input_bytes"]

    def _transfer(self, copy, direction):
        net = self.env["network"]
        if direction == "upload":
            copy.upload_attempts += 1
            size, rate = self.input_size(copy.task), net["uplink_mbps"]
        else:
            copy.download_attempts += 1
            size, rate = net["output_bytes"], net["downlink_mbps"]
        copy.status = direction + "ing"
        delay = 8 * size / (1000 * rate) + net["rtt_ms"] / 2
        self._log(direction + "_start", copy.task, copy)
        self._schedule(self.now + delay, "transfer_end", (copy, direction))

    def _transfer_end(self, payload):
        copy, direction = payload
        net = self.env["network"]
        if self.network_rng.random() >= net["loss_probability"]:
            if direction == "upload":
                self._upload_finished(copy)
            else:
                self._result(copy)
            return
        attempts = getattr(copy, direction + "_attempts")
        self._log(direction + "_loss", copy.task, copy, f"attempt={attempts}")
        if attempts <= net["max_retries"]:
            self._schedule(self.now + net["retry_timeout_ms"], "retry", payload)
            return
        copy.status = "transfer_failed"
        self._log("retry_exhausted", copy.task, copy, direction)
        if copy.task.kind == "soft":
            # Reuse this copy. Preserve wasted edge service if the result was lost.
            copy.edge_spent_ms = copy.spent_ms
            copy.spent_ms = 0
            copy.started_ms = copy.compute_finished_ms = None
            copy.destination = "local"
            copy.processor = f"vehicle_{copy.task.vehicle_id}"
            copy.duration_ms, copy.quality = self._sample(copy.task, copy.processor, "local")
            self._log("local_recovery", copy.task, copy)
            self._enqueue(copy)

    def _upload_finished(self, copy):
        self._log("upload_end", copy.task, copy)
        self._enqueue(copy)

    def _enqueue(self, copy):
        processor = self.processors[copy.processor]
        copy.status = "queued"
        copy.ready_ms = copy.queued_ms = self.now
        self.changed.add(processor.name)
        processor.queue.append(copy)
        self._log("enqueue", copy.task, copy, f"queue_length={len(processor.queue)}")

    def _dispatch(self):
        for name in sorted(self.changed, key=self.dispatch_order.__getitem__):
            cpu = self.processors[name]
            chosen = None
            if self.env and cpu.name.startswith("vehicle_"):
                start, hard = reservation(cpu, self.now)
                available = max(self.now, cpu.blocked_until)
                if start < available and not cpu.infeasible:
                    self._log("infeasible", hard.task, hard, f"required_start={start}")
                cpu.infeasible = start < available
                if self.now < cpu.blocked_until:
                    continue
                if hard and start <= self.now:
                    chosen = hard
                elif hard and cpu.wake_ms != start:
                    self._schedule(start, "wake", name)
                    cpu.wake_ms = start
                if not chosen:
                    chosen = next((c for c in cpu.queue if c.task.kind == "soft"), None)
                switch_hard_slot = cpu.running and (cpu.running.task.kind == "hard" or (chosen and chosen.task.kind == "hard"))
                if switch_hard_slot and cpu.running is not chosen:
                    paused = cpu.running
                    self._stop(cpu)
                    paused.status = "queued"
                    paused.ready_ms = self.now
                    cpu.queue.appendleft(paused)
                    self._log("preempt", paused.task, paused)
            elif cpu.queue and not cpu.running:
                if self.env:
                    hard, soft = cpu.queue.jobs["hard"], cpu.queue.jobs["soft"]
                    chosen = edge_head(hard[0] if hard else None, soft[0] if soft else None, self.now, self.env)[1]
                else:
                    chosen = cpu.queue[0]
            if cpu.running or chosen is None:
                continue
            cpu.queue.remove(chosen)
            cpu.running = chosen
            chosen.status = "running"
            event = "resume" if chosen.started_ms is not None else "start"
            if event == "start":
                chosen.started_ms = self.now
            chosen.segment_ms = self.now
            chosen.wait_ms += self.now - chosen.ready_ms
            remaining = milliseconds(chosen.duration_ms - chosen.spent_ms)
            self._log(event, chosen.task, chosen, f"remaining_ms={remaining}")
            self._schedule(self.now + remaining, "finish", (chosen, self.now))

        self.changed.clear()

    def _stop(self, cpu):
        copy = cpu.running
        copy.spent_ms = milliseconds(copy.spent_ms + self.now - copy.segment_ms)
        cpu.running = None

    def _finish(self, payload):
        copy, segment = payload
        cpu = self.processors[copy.processor]
        if cpu.running is not copy or copy.segment_ms != segment:
            return
        self.changed.add(cpu.name)
        self._stop(cpu)
        copy.compute_finished_ms = self.now
        self._log("finish", copy.task, copy)
        if copy.destination == "local":
            self._result(copy)
        elif self.env:
            self._transfer(copy, "download")
        else:
            copy.status = "downloading"
            self._log("download_start", copy.task, copy)
            self._schedule(self.now + self.config["download_ms"], "result", copy)

    def _result(self, copy):
        copy.status = "completed"
        copy.result_ms = self.now
        on_time = self.now <= copy.task.deadline_ms
        self._log("result", copy.task, copy, f"on_time={on_time}")

        if self.env and on_time and copy.task.kind == "hard" and copy.destination == "edge":
            backup = self.records[copy.task.task_id].copies[0]
            if backup.status in ("queued", "running"):
                self._cancel(backup)

    def _cancel(self, copy):
        cpu = self.processors[copy.processor]
        self.changed.add(cpu.name)
        if cpu.running is copy:
            self._stop(cpu)
            copy.overhead_ms = self.env["cancellation_cost_ms"]
            cpu.blocked_until = milliseconds(self.now + copy.overhead_ms)
            self._schedule(cpu.blocked_until, "wake", cpu.name)
        else:
            cpu.queue.remove(copy)
            copy.wait_ms += self.now - copy.ready_ms
        copy.status = "canceled"
        copy.canceled_ms = self.now
        self._log("cancel", copy.task, copy, f"overhead_ms={copy.overhead_ms}")

    def _deadline(self, record):
        record.deadline_met = any(
            copy.result_ms is not None and copy.result_ms <= record.task.deadline_ms
            for copy in record.copies
        )
        self._log("deadline", record.task, detail=f"met={record.deadline_met}")
        # A deadline is an observation; it never discards unfinished work.
