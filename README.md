# IoT Lab Project 6

Run from the Project directory with Python 3.10 or newer. The simulator uses only the standard library.

```bash
python3 run.py --config configs/workload.json --output results/normal
python3 run.py --config configs/busy.json --output results/busy
python3 run.py --config configs/workload.json --tasks examples/manual_tasks.json --output results/manual-environment --show-events
python3 -m unittest discover -s .tests -v
```

Each of three cars has one local CPU and can reach either shared edge server. Edit the local profile or either entry in the servers list to change processing time and synthetic hard-task accuracy. Edit the network settings for link speeds and loss. The busy configuration changes only the workload multiplier.

Each run saves events.csv (chronological trace), tasks.csv (logical outcomes), copies.csv (CPU, transfers and cancellation accounting), summary.json, and the inputs for replay. To replay a generated workload, run:

```bash
python3 run.py --config results/normal/config.json --tasks results/normal/workload.json --output results/replay
```

For the original one-car FIFO exercise, use `--config configs/manual.json --tasks examples/manual_tasks.json`.

### Inference and the four evaluation experiments

From Project, install the evaluation dependencies once:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-evaluation.txt
```

Run a manual inference, then replay the saved inputs. Omit `--tasks` for generated arrivals. Select a chart window in milliseconds and optionally one vehicle. The default produces a chart for each vehicle plus an all-CPU chart.

```bash
python inference.py --tasks examples/manual_tasks.json --policy greedy --seed 42 --window 0 25 --output results/inference_manual
python inference.py --config results/inference_manual/config.json --tasks results/inference_manual/workload.json --policy greedy --window 0 25 --vehicle 0 --output results/replayed_manual
python -m experiments.workload
python -m experiments.network_reliability
python -m experiments.scalability
python -m experiments.server_capacity
```

Edit **VALUES** at the top of the corresponding experiment script. Edit **SEEDS** (initially 42, 43, 44) and **BASE_CONFIG** in experiments/common.py. Each script changes one parameter. Results go to results/experiments/EXPERIMENT, with a directory per value, seed and policy. The top-level metrics.csv and metrics.parquet contain individual runs. Summary.csv gives the mean, sample standard deviation and nonmissing count across seeds. PNG error bars show one sample standard deviation. Each point uses equal weight per seed.

Inference defaults to **greedy**. The four sweeps compare Greedy, random offloading and local-only on paired workloads. The original run.py uses the policy in the JSON configuration. Manual soft destinations override automatic routing in offloading mode.

To inspect every task and copy for one vehicle in an existing experiment, generate a paginated PDF from its three CSV files:

```bash
python plot_vehicle.py --experiment scalability --setup vehicles_10 --seed 42 --policy greedy --vehicle 0
```

The script writes to charts/ and accepts an optional time filter such as `--window 0 200` (milliseconds).

Every inference and sweep run saves the configuration, exact workload, seed and four Parquet tables alongside the original outputs. In tasks.parquet, response_ms measures time to the first result. For hard tasks, completion_ms and latency_ms refer to the highest-quality timely result, with the earliest receipt breaking ties. A deadline miss has no selected result. For soft tasks these fields include eventual completion even after a miss. Copy transfer times span the first through last attempt in each direction, including retry waits. The interval table contains individual transmission attempts and actual CPU segments, including segments before preemption and time spent canceling.

Metrics use all soft responses, including late ones. Useful quality averages across all generated hard tasks with zero for misses. Timely quality averages only over hard tasks with a timely result. Quality gain subtracts the matched local-only useful quality on the 0–1 synthetic scale. Edge and overall hard success percentages both use all generated hard tasks. Completion percentage counts tasks with any eventual result. The throughput and utilization denominator is the later of the arrival-window end and last actual work/result. CPU busy time includes cancellation overhead. Backlog counts ready copies across CPUs at the window boundary, excluding running work. Mean copy wait includes deliberately postponed backups. Drain time excludes future deadline checks after work has ended. Undefined means and percentages are empty in the tables.
