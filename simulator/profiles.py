"""Measured detector profiles. mAP is a dataset statistic on the 0–1 scale."""
import random

# Parameters in millions, mean CPU latency in milliseconds, mAP@0.50.
BENCHMARKS = {
    "Tiny YOLOv3": (8.852366, 57.6, 0.1551),
    "SSD MobileNetV2": (6.047647, 25.2, 0.2221),
    "CenterNet": (27.326214, 449.0, 0.3883),
    "RetinaNet50": (32.840570, 6175.6, 0.4054),
}


def detector_profile(name):
    params, latency, score = BENCHMARKS[name]
    return dict(model=name, parameters_millions=params, mean_latency_ms=latency,
                map50=score, hard_mean_ms=latency, soft_mean_ms=latency, accuracy_mean=score)


def benchmark_environment(env, seed):
    rng = random.Random(f"{seed}:models")
    servers = []
    # Random placement, with both detectors represented in each pair of servers.
    while len(servers) < len(env["servers"]):
        for name in rng.sample(["CenterNet", "RetinaNet50"], 2):
            servers.append(detector_profile(name))
    return dict(env, local=detector_profile("SSD MobileNetV2"), servers=servers[:len(env["servers"])])
