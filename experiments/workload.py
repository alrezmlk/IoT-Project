"""Run with python -m experiments.workload from Project."""
from experiments.common import evaluate, finish

VALUES = [0.5, 1, 2, 3, 4, 5]


def configure(cfg, value):
    cfg["workload_multiplier"] = value


if __name__ == "__main__":
    rows = []
    for value in VALUES:
        rows.extend(evaluate("workload", "workload_multiplier", value, configure))
    finish("workload", "workload_multiplier", rows, {'soft_mean_ms': 'Mean soft latency (ms)', 'quality_gain': 'Timely quality gain (0–1 scale)', 'timely_edge_pct': 'Timely hard edge results (%)', 'hard_success_pct': 'Hard deadlines met (%)'})
