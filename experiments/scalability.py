"""Run with python -m experiments.scalability from Project."""
from experiments.common import evaluate, finish

VALUES = [10, 50, 200]


def configure(cfg, value):
    cfg["vehicles"] = value


if __name__ == "__main__":
    rows = []
    for value in VALUES:
        rows.extend(evaluate("scalability", "vehicles", value, configure))
    finish("scalability", "vehicles", rows, {'mean_copy_wait_ms': 'Mean ready-queue wait per copy (ms)', 'soft_mean_ms': 'Mean soft latency (ms)', 'hard_success_pct': 'Hard deadlines met (%)'})
