"""Read JSON settings and catch input mistakes before a run starts."""

import json
import math
from pathlib import Path


def check_keys(data, required, optional=()):
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    missing = set(required) - data.keys()
    extra = data.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"Missing fields: {sorted(missing)}; unknown fields: {sorted(extra)}")


def check_number(name, value, minimum=0, strictly_positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    if strictly_positive and value <= 0:
        raise ValueError(f"{name} must be > 0")


def validate_config(config):
    check_keys(config, (
        "seed", "vehicles", "local_speed", "edge_speed",
        "soft_policy", "soft_edge_probability", "duration_ms",
        "hard_rate_per_second", "soft_rate_per_second", "hard_task", "soft_task",
    ), ("upload_ms", "download_ms", "environment", "workload_multiplier", "profile_mode", "image_data_dir"))
    if config.get("profile_mode", "synthetic") not in ("benchmark", "synthetic"):
        raise ValueError("profile_mode must be benchmark or synthetic")
    if config.get("profile_mode") == "benchmark" and "environment" not in config:
        raise ValueError("benchmark mode requires an environment")
    if "environment" in config:
        validate_environment(config["environment"], config.get("profile_mode") == "benchmark")
    else:
        for key in ("upload_ms", "download_ms"):
            if key not in config:
                raise ValueError(f"Missing {key}")
    check_number("workload_multiplier", config.get("workload_multiplier", 1))
    if type(config["seed"]) is not int:
        raise ValueError("seed must be an integer")
    if type(config["vehicles"]) is not int or config["vehicles"] < 1:
        raise ValueError("vehicles must be a positive integer")
    for name in ("local_speed", "edge_speed"):
        check_number(name, config[name], strictly_positive=True)
    for name in ("upload_ms", "download_ms", "duration_ms",
                 "hard_rate_per_second", "soft_rate_per_second",
                 "soft_edge_probability"):
        check_number(name, config.get(name, 0))
    if config["soft_policy"] not in ("local", "edge", "random", "greedy"):
        raise ValueError("soft_policy must be local, edge, random, or greedy")
    if config["soft_policy"] == "greedy" and "environment" not in config:
        raise ValueError("greedy needs an environment with processor and network profiles")
    if config["soft_edge_probability"] > 1:
        raise ValueError("soft_edge_probability must be between 0 and 1")
    for kind in ("hard", "soft"):
        profile = config[f"{kind}_task"]
        check_keys(profile, ("relative_deadline_ms", "local_time_ms", "edge_time_ms"))
        for name, value in profile.items():
            check_number(f"{kind}_task.{name}", value, strictly_positive=True)
    return config


def load_config(path):
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8")))

def validate_environment(env, benchmark=False):
    check_keys(env, ("local", "servers", "network", "local_only", "density",
                     "cancellation_cost_ms", "hard_priority", "soft_priority", "aging_per_ms"))
    if type(env["local_only"]) is not bool:
        raise ValueError("local_only must be boolean")
    if not isinstance(env["servers"], list) or not env["servers"]:
        raise ValueError("Provide at least one server profile")
    for profile in [env["local"], *env["servers"]]:
        if benchmark:
            check_keys(profile, ())
            continue
        check_keys(profile, ("hard_mean_ms", "soft_mean_ms", "variance_ms2",
                             "accuracy_mean", "accuracy_variance"))
        for key, value in profile.items():
            check_number(key, value, strictly_positive=key.endswith("mean_ms") or key == "accuracy_mean")
        if profile["accuracy_mean"] > 1:
            raise ValueError("accuracy_mean must be at most 1")
    net = env["network"]
    check_keys(net, ("hard_input_bytes", "soft_input_bytes", "output_bytes", "uplink_mbps",
                     "downlink_mbps", "rtt_ms", "retry_timeout_ms", "loss_probability", "max_retries"))
    for key, value in net.items():
        check_number(key, value, strictly_positive=key.endswith("mbps"))
    if net["loss_probability"] > 1 or type(net["max_retries"]) is not int or net["max_retries"] > 3:
        raise ValueError("loss must be in [0,1] and max_retries an integer from 0 to 3")
    for key in ("density", "cancellation_cost_ms", "hard_priority", "soft_priority", "aging_per_ms"):
        check_number(key, env[key], strictly_positive=key in ("density", "aging_per_ms"))
    if env["hard_priority"] <= env["soft_priority"]:
        raise ValueError("hard_priority must exceed soft_priority")
