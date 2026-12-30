"""All policies see the same task list for each setting and seed."""
from pathlib import Path
import pandas as pd

from evaluation.plots import comparison
from inference import infer, paired_gain, save_metrics
from simulator.config import load_config
from simulator.workload import generate_tasks

ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "configs/vision.json"
SEEDS = [42, 43, 44]
POLICIES = ["local_only", "random_offload", "greedy"]  # Run the paired baseline first.


def evaluate(name, parameter, value, configure, seeds=SEEDS):
    rows = []
    for seed in seeds:
        cfg = load_config(BASE_CONFIG)
        configure(cfg, value)
        cfg["seed"] = seed
        tasks = generate_tasks(cfg)
        baseline = None
        for policy in POLICIES:
            run_id = f"{name}/{parameter}_{value}/seed_{seed}/{policy}"
            path = ROOT/"results"/"experiments"/run_id
            values = infer(cfg, tasks, policy, path, run_id)
            if policy == "local_only":
                baseline = values
            values["quality_gain"] = paired_gain(values, baseline)
            save_metrics(path, values)
            rows.append(dict(policy=policy, seed=seed, **{parameter:value}, **values))
    return rows


def finish(name, parameter, rows, plot_metrics):
    folder = ROOT/"results"/"experiments"/name
    frame = pd.DataFrame(rows)
    frame.to_parquet(folder/"metrics.parquet", index=False)
    frame.to_csv(folder/"metrics.csv", index=False)
    summary = frame.drop(columns="seed").groupby(["policy",parameter]).agg(["mean","std","count"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(folder/"summary.csv", index=False)
    comparison(summary, parameter, plot_metrics, folder)
    print(folder)
