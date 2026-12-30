"""Run a routing policy and export its actual inference trace."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from evaluation.metrics import metrics
from evaluation.tables import save_tables
from simulator.config import load_config
from simulator.engine import Simulator
from simulator.output import write_results
from simulator.workload import generate_tasks, load_tasks


def local_only(config):
    config["environment"]["local_only"] = True


def random_offload(config):
    config["environment"]["local_only"] = False
    config["soft_policy"] = "random"


def greedy(config):
    config["environment"]["local_only"] = False
    config["soft_policy"] = "greedy"


POLICIES = {"greedy": greedy, "local_only": local_only, "random_offload": random_offload}


def infer(config, tasks, policy, path, run_id):
    cfg = deepcopy(config)
    if "environment" not in cfg:
        raise ValueError("Inference requires a processor/network environment, e.g. configs/vision.json")
    route_soft = POLICIES[policy](cfg)
    sim = Simulator(cfg, tasks, route_soft=route_soft).run()
    write_results(sim, path)
    save_tables(sim, path, policy, run_id)
    values = metrics(path)
    for i, profile in enumerate(sim.env["servers"]):
        values[f"intrinsic_quality_gain_edge_{i}"] = profile["accuracy_mean"] - sim.env["local"]["accuracy_mean"]
    return values


def save_metrics(path, values):
    (path / "metrics.json").write_text(json.dumps(values, indent=2, allow_nan=False)+"\n")


def paired_gain(values, baseline):
    score, ref = values["useful_quality"], baseline["useful_quality"]
    return None if score is None or ref is None else score-ref


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", choices=POLICIES, default="greedy")
    p.add_argument("--config", default="configs/vision.json")
    p.add_argument("--tasks", help="Manual or saved workload JSON")
    p.add_argument("--seed", type=int)
    p.add_argument("--output", type=Path, default=Path("results/inference"))
    p.add_argument("--vehicle", type=int)
    p.add_argument("--window", nargs=2, type=float, default=[0,200], metavar=("START","END"))
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    tasks = load_tasks(args.tasks) if args.tasks else generate_tasks(cfg)
    path = args.output
    values = infer(cfg, tasks, args.policy, path, path.name)
    baseline = values
    if args.policy != "local_only":
        baseline = infer(cfg, tasks, "local_only", path/"baseline", path.name+"/baseline")
        save_metrics(path/"baseline", dict(baseline, quality_gain=paired_gain(baseline, baseline)))
    values["quality_gain"] = paired_gain(values, baseline)
    save_metrics(path, values)
    from evaluation.plots import gantts
    gantts(path, *args.window, vehicle=args.vehicle)
    print(f"{len(tasks)} tasks, {args.policy}. Results: {path}")


if __name__ == "__main__":
    main()
