"""Calculate run metrics using only persisted tables and the saved configuration."""
import json
import math

import pandas as pd


def metrics(path):
    def load(name):
        return pd.read_parquet(path / f"{name}.parquet")
    t, c, e, intervals = map(load, ["tasks", "copies", "events", "intervals"])
    cfg = json.loads((path / "config.json").read_text())
    window = cfg["duration_ms"]
    soft = t[t.kind == "soft"].response_ms.astype(float)
    hard = t[t.kind == "hard"]
    quality = hard.timely_quality.astype(float)
    canceled = c[c.status == "canceled"]
    completed = t.first_result_ms.notna()
    last = max([0, *intervals.end_ms, *t.first_result_ms.dropna()])
    horizon = max(window, last)
    m = dict(tasks=len(t), soft_tasks=len(soft), hard_tasks=len(hard),
             soft_mean_ms=soft.mean(), soft_median_ms=soft.median(), soft_p95_ms=soft.quantile(.95),
             useful_quality=quality.fillna(0).mean(), timely_quality=quality.mean(),
             timely_edge_pct=100 * hard.edge_on_time.astype(float).mean(),
             hard_success_pct=100 * hard.deadline_met.astype(float).mean(),
             completed_pct=100 * completed.mean(), completed_per_s=1000*completed.sum()/horizon if horizon else None,
             canceled=len(canceled), saved_ms=canceled.saved_ms.sum(), wasted_ms=canceled.execution_ms.sum(),
             overhead_ms=c.overhead_ms.sum(), drain_ms=max(0, last-window),
             mean_copy_wait_ms=c.queue_wait_ms.astype(float).mean())
    resources = [f"vehicle_{i}" for i in range(cfg["vehicles"])]
    resources += [f"edge_{i}" for i in range(len(cfg["environment"]["servers"]))]
    cpu = intervals[intervals.phase.isin(["execution", "cancellation"])]
    for name in resources:
        busy = cpu[cpu.resource_id == name]
        m["util_pct_" + name] = 100*(busy.end_ms - busy.start_ms).sum()/horizon if horizon else None
    waiting = set()
    peak = backlog = 0
    for event in e.itertuples():
        if event.event in ("enqueue", "preempt"):
            waiting.add(event.copy_id)
        elif event.event in ("start", "resume", "cancel"):
            waiting.discard(event.copy_id)
        peak = max(peak, len(waiting))
        if event.time_ms <= window:
            backlog = len(waiting)
    m.update(max_queue=peak, backlog_at_window=backlog)
    return {key: float(val) if val is not None and math.isfinite(val) else None for key, val in m.items()}
