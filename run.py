"""Run a manual example or generate a workload from a JSON configuration."""

import argparse
import json

from simulator.config import load_config
from simulator.engine import Simulator
from simulator.output import write_results
from simulator.workload import generate_tasks, load_tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/vision.json", help="JSON settings file")
    parser.add_argument("--tasks", help="Manual/replayed tasks JSON; otherwise generate arrivals")
    parser.add_argument("--output", default="results/run", help="Output folder (files are overwritten)")
    parser.add_argument("--show-events", action="store_true", help="Also print the event trace")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        tasks = load_tasks(args.tasks) if args.tasks else generate_tasks(config)
        simulation = Simulator(config, tasks).run()
        summary = write_results(simulation, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.show_events:
        for row in simulation.events:
            label = row["copy_id"] or row["task_id"]
            print(f'{row["time_ms"]:10.3f} ms  {row["event"]:16} {label:22} '
                  f'{row["processor"]:12} {row["detail"]}')
    print(json.dumps(summary, indent=2))
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
