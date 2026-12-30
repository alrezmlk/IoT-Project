"""Run with python -m experiments.network_reliability from Project."""
from experiments.common import evaluate, finish

VALUES = [0, 0.05, 0.15, 0.3]


def configure(cfg, value):
    cfg["environment"]["network"]["loss_probability"] = value


if __name__ == "__main__":
    rows = []
    for value in VALUES:
        rows.extend(evaluate("network_reliability", "loss_probability", value, configure))
    finish("network_reliability", "loss_probability", rows, {'soft_mean_ms': 'Mean soft latency (ms)', 'timely_edge_pct': 'Timely hard edge results (%)'})
