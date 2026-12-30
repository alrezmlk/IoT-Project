"""Manual tasks or independent Poisson arrivals per vehicle and task kind."""

import json
import random
from pathlib import Path

from .models import Task, milliseconds


def load_tasks(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("The tasks file must contain a JSON list")
    try:
        return [Task(**row) for row in rows]
    except TypeError as error:
        raise ValueError(f"Invalid task fields: {error}") from error


def generate_tasks(config):
    # This RNG is separate from routing: policy changes cannot change arrivals.
    rng = random.Random(config["seed"])
    tasks = []
    for vehicle_id in range(config["vehicles"]):
        for kind in ("hard", "soft"):
            rate = config[f"{kind}_rate_per_second"] * config.get("workload_multiplier", 1)
            if rate == 0:
                continue
            arrival = rng.expovariate(rate / 1000)
            sequence = 0
            while milliseconds(arrival) < config["duration_ms"]:
                tasks.append(Task(
                    task_id=f"V{vehicle_id}-{kind[0].upper()}{sequence:04d}",
                    vehicle_id=vehicle_id,
                    kind=kind,
                    arrival_ms=milliseconds(arrival),
                    **config[f"{kind}_task"],
                ))
                sequence += 1
                arrival += rng.expovariate(rate / 1000)
    return sorted(tasks, key=lambda task: task.arrival_ms)
