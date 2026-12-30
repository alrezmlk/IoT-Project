"""Run with python -m experiments.server_capacity from Project."""
from experiments.common import evaluate, finish

VALUES = [1, 2, 4]


def configure(cfg, value):
    profile = cfg["environment"]["servers"][0]
    cfg["environment"]["servers"] = [profile.copy() for _ in range(value)]


if __name__ == "__main__":
    rows = []
    for value in VALUES:
        rows.extend(evaluate("server_capacity", "servers", value, configure))
    finish("server_capacity", "servers", rows, {
        "soft_mean_ms": "Mean soft latency (ms)",
        "timely_edge_pct": "Timely hard edge results (%)",
        "quality_gain": "Timely quality gain (0–1 scale)",
        "mean_copy_wait_ms": "Mean ready-queue wait per copy (ms)",
    })
