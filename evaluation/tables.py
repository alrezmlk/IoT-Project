"""Build the analysis tables from logical outcomes and the ordered event trace."""
import pandas as pd

from simulator.output import result_rows, TASK_FIELDS, COPY_FIELDS, EVENT_FIELDS

INTERVAL_FIELDS = ["task_id", "copy_id", "vehicle_id", "kind", "resource_id", "phase", "start_ms", "end_ms"]


def trace_intervals(events):
    opened = {}
    rows = []
    for e in events:
        name, copy, time = e["event"], e["copy_id"], e["time_ms"]
        phase = None
        if name in ("start", "resume", "finish", "preempt", "cancel"):
            phase = "execution"
        elif name.startswith("upload_"):
            phase = "upload"
        elif name.startswith("download_") or (name == "result" and (copy, "download") in opened):
            phase = "download"
        if not phase:
            continue
        key = copy, phase
        if name in ("start", "resume", "upload_start", "download_start"):
            opened[key] = time
            continue
        resource = e["processor"]
        ids = [e[k] for k in ("task_id", "copy_id", "vehicle_id", "kind")]
        if key in opened:
            rows.append(ids + [resource, phase, opened.pop(key), time])
        if name == "cancel":
            overhead = float(e["detail"].split("=")[1])
            if overhead:
                rows.append(ids + [resource, "cancellation", time, time + overhead])
    if opened:
        raise ValueError("Unclosed intervals in trace")
    return pd.DataFrame(rows, columns=INTERVAL_FIELDS)


def save_tables(sim, path, policy, run_id):
    tasks, copies = result_rows(sim)
    extra = ["routing_action", "selected_result_source", "completion_ms", "latency_ms",
             "local_quality", "edge_quality", "backup_cancelled", "status", "traffic_density"]
    for row in tasks:
        record = sim.records[row["task_id"]]
        hard = record.task.kind == "hard"
        delivered = [c for c in record.copies if c.result_ms is not None]
        timely = [c for c in delivered if c.result_ms <= record.task.deadline_ms]
        selected = record.selected_result(sim.config.get("profile_mode") == "benchmark")
        scores = {c.destination: c.quality for c in record.copies}
        server = row["selected_server"]
        row.update(routing_action=("local+" + server if hard and server else server or "local"),
                   selected_result_source=selected.processor if selected else None,
                   completion_ms=selected.result_ms if selected else None,
                   latency_ms=selected.result_ms - record.task.arrival_ms if selected else None,
                   local_quality=scores.get("local"), edge_quality=scores.get("edge"),
                   backup_cancelled=any(c.status == "canceled" for c in record.copies),
                   status="missing" if not delivered else "timely" if timely else "late",
                   traffic_density=sim.env["density"])
    intervals = trace_intervals(sim.events)
    transfers = intervals[intervals.phase.isin(["upload", "download"])]
    elapsed = {key: group.end_ms.max() - group.start_ms.min()
               for key, group in transfers.groupby(["copy_id", "phase"])}
    for c in copies:
        for phase in ("upload", "download"):
            c[phase + "_ms"] = elapsed.get((c["copy_id"], phase), 0)
            c[phase + "_retries"] = max(0, c[phase + "_attempts"] - 1)
    frames = dict(tasks=pd.DataFrame(tasks, columns=[*TASK_FIELDS, *extra]),
                  copies=pd.DataFrame(copies, columns=[*COPY_FIELDS, "upload_ms", "download_ms", "upload_retries", "download_retries"]),
                  events=pd.DataFrame(sim.events, columns=EVENT_FIELDS), intervals=intervals)
    for name, frame in frames.items():
        frame.assign(run_id=run_id, policy=policy, seed=sim.config["seed"]).to_parquet(path / f"{name}.parquet", index=False)
