"""Plain CSV/JSON outputs, including the exact inputs needed for replay."""

import csv
import json
import platform
from dataclasses import asdict
from pathlib import Path


EVENT_FIELDS = ("time_ms", "event", "task_id", "vehicle_id", "kind", "copy_id", "processor", "detail")
TASK_FIELDS = (
    "task_id", "vehicle_id", "kind", "arrival_ms", "deadline_ms", "soft_destination",
    "first_result_ms", "response_ms", "deadline_met", "local_result_ms", "edge_result_ms",
    "edge_on_time", "timely_quality", "selected_server", "image_id", "input_bytes",
)
COPY_FIELDS = (
    "copy_id", "task_id", "vehicle_id", "kind", "destination", "processor", "status",
    "model", "created_ms", "queued_ms", "started_ms", "compute_finished_ms", "result_ms",
    "queue_wait_ms", "execution_ms", "sampled_ms", "quality", "upload_attempts",
    "download_attempts", "canceled_ms", "overhead_ms", "saved_ms", "recovery_edge_cpu_ms",
)


def result_rows(simulation):
    tasks, copies = [], []
    for record in simulation.records.values():
        task = record.task
        results = {copy.destination: copy.result_ms for copy in record.copies}
        first_result = min((value for value in results.values() if value is not None), default=None)
        edge_result = results.get("edge")
        selected = record.selected_result(simulation.config.get("profile_mode") == "benchmark")
        tasks.append({
            "task_id": task.task_id,
            "vehicle_id": task.vehicle_id,
            "kind": task.kind,
            "image_id": task.image_id,
            "input_bytes": task.input_bytes,
            "arrival_ms": task.arrival_ms,
            "deadline_ms": task.deadline_ms,
            "soft_destination": record.copies[0].destination if task.kind == "soft" else "",
            "first_result_ms": first_result,
            "response_ms": round(first_result - task.arrival_ms, 9) if first_result is not None else None,
            "deadline_met": record.deadline_met,
            "local_result_ms": results.get("local"),
            "edge_result_ms": edge_result,
            "selected_server": next((c.original_server for c in record.copies if c.original_server), None),
            "timely_quality": selected.quality if task.kind == "hard" and selected else None,
            "edge_on_time": edge_result is not None and edge_result <= task.deadline_ms,
        })
        for copy in record.copies:
            copies.append({
                "copy_id": copy.copy_id,
                "task_id": task.task_id,
                "vehicle_id": task.vehicle_id,
                "kind": task.kind,
                "destination": copy.destination,
                "model": simulation.processors[copy.processor].profile.get("model"),
                "processor": copy.processor,
                "status": copy.status,
                "created_ms": task.arrival_ms,
                "queued_ms": copy.queued_ms,
                "started_ms": copy.started_ms,
                "compute_finished_ms": copy.compute_finished_ms,
                "result_ms": copy.result_ms,
                "queue_wait_ms": round(copy.wait_ms, 9),
                "execution_ms": copy.spent_ms + copy.edge_spent_ms,
                "sampled_ms": copy.duration_ms,
                "quality": copy.quality,
                "upload_attempts": copy.upload_attempts,
                "download_attempts": copy.download_attempts,
                "recovery_edge_cpu_ms": copy.edge_spent_ms,
                "canceled_ms": copy.canceled_ms,
                "overhead_ms": copy.overhead_ms,
                "saved_ms": round(copy.duration_ms - copy.spent_ms, 9) if copy.status == "canceled" else 0,
            })
    return tasks, copies


def write_results(simulation, directory):
    if not simulation.has_run or simulation.pending:
        raise ValueError("Run the simulation to completion before exporting")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tasks, copies = result_rows(simulation)
    for filename, rows, fields in (
        ("events.csv", simulation.events, EVENT_FIELDS),
        ("tasks.csv", tasks, TASK_FIELDS),
        ("copies.csv", copies, COPY_FIELDS),
    ):
        with (directory / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    hard = [task for task in tasks if task["kind"] == "hard"]
    soft = [task for task in tasks if task["kind"] == "soft"]
    summary = {
        "tasks_total": len(tasks),
        "hard_tasks": len(hard),
        "soft_tasks": len(soft),
        "copies_total": len(copies),
        "hard_deadlines_met": sum(task["deadline_met"] for task in hard),
        "hard_deadlines_missed": sum(not task["deadline_met"] for task in hard),
        "hard_edge_on_time": sum(task["edge_on_time"] for task in hard),
        "soft_deadlines_missed": sum(not task["deadline_met"] for task in soft),
        "mean_soft_response_ms": sum(task["response_ms"] for task in soft) / len(soft) if soft and all(t["response_ms"] is not None for t in soft) else None,
        "last_result_ms": max((copy["result_ms"] for copy in copies if copy["result_ms"] is not None), default=0),
        "simulation_end_ms": simulation.now,
    }
    if simulation.env:
        qualities = [task["timely_quality"] for task in hard if task["timely_quality"] is not None]
        summary["mean_timely_hard_quality"] = sum(qualities) / len(qualities) if qualities else None
        summary["late_hard_edge_results"] = sum(task["edge_result_ms"] is not None and not task["edge_on_time"] for task in hard)
        summary["soft_local_recoveries"] = sum(task["selected_server"] is not None and task["soft_destination"] == "local" for task in soft)
    for filename, data in (
        ("summary.json", summary),
        ("config.json", simulation.config),
        ("workload.json", [asdict(task) for task in simulation.input_tasks]),
        ("runtime.json", {"python": platform.python_version(), "profiles": {name: cpu.profile for name, cpu in simulation.processors.items()}, "scheduler": "latest_start_and_aging" if simulation.env else "nonpreemptive_fifo"}),
    ):
        (directory / filename).write_text(
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return summary
