"""Draw a paginated vehicle timeline using only a saved experiment's CSV files."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
COLORS = {"queue": "#b7c0c8", "CPU": "#36769c", "upload": "#e29e34",
          "download": "#9273b1", "retry wait": "#dfc49f", "cancel cost": "#cf665e"}
MARKS = {"arrival": ("|", "black"), "deadline met": ("v", "#247348"),
         "deadline missed": ("v", "#bc3030"), "result": ("o", "#247348"),
         "late result": ("o", "#bc3030"), "accepted": ("*", "#153e24"),
         "loss": ("x", "#b44d13"), "retry exhausted": ("X", "#a62222"),
         "canceled": ("s", "#a53333"), "local recovery": ("D", "#284785"),
         "preempted": ("P", "#514381"), "resumed": (">", "#514381"),
         "infeasible": ("!", "#b32828")}


def vehicle_rows(run, name, vehicle):
    with (run / (name + ".csv")).open(newline="", encoding="utf-8") as stream:
        return [r for r in csv.DictReader(stream) if int(r["vehicle_id"]) == vehicle]


def timeline(events, copies):
    """Close phases on their logged transitions, including failed attempts."""
    bars, marks, active = defaultdict(list), defaultdict(list), {}
    for e in events:
        copy, event, t = e["copy_id"], e["event"], float(e["time_ms"])
        if not copy:
            continue
        def close():
            if copy in active:
                phase, start = active.pop(copy)
                bars[copy].append((phase, start, t))
        phase = {"enqueue":"queue", "preempt":"queue", "resume":"CPU", "start":"CPU",
                 "upload_start":"upload", "download_start":"download",
                 "upload_loss":"retry wait", "download_loss":"retry wait"}.get(event)
        if phase or event in ("finish", "cancel", "result", "upload_end", "retry_exhausted"):
            close()
        if phase:
            active[copy] = (phase, t)
        label = {"preempt":"preempted", "resume":"resumed", "cancel":"canceled",
                 "local_recovery":"local recovery", "retry_exhausted":"retry exhausted",
                 "upload_loss":"loss", "download_loss":"loss", "infeasible":"infeasible"}.get(event)
        if event == "result":
            label = "result" if e["detail"] == "on_time=True" else "late result"
        if label:
            marks[copy].append((label,t))
    for c in copies:
        if float(c["overhead_ms"]):
            start = float(c["canceled_ms"])
            bars[c["copy_id"]].append(("cancel cost", start, start + float(c["overhead_ms"])))
    return bars, marks


def draw(run, output, vehicle, window):
    tasks = vehicle_rows(run, "tasks", vehicle)
    copies = vehicle_rows(run, "copies", vehicle)
    bars, marks = timeline(vehicle_rows(run, "events", vehicle), copies)
    by_task = defaultdict(list)
    for c in copies:
        by_task[c["task_id"]].append(c)

    groups = []
    for task in tasks:
        arrival, deadline = float(task["arrival_ms"]), float(task["deadline_ms"])
        lanes = []
        task_copies = by_task[task["task_id"]]
        timely = [c for c in task_copies if c["result_ms"] and float(c["result_ms"]) <= deadline]
        if task["kind"] == "hard" and timely:
            winner = max(timely, key=lambda c: (float(c["quality"]), -float(c["result_ms"])))
            marks[winner["copy_id"]].append(("accepted",float(winner["result_ms"])))
        for c in task_copies:
            key = c["copy_id"]
            route = c["processor"]
            if key.endswith(":edge") and route.startswith("vehicle_"):
                route = task["selected_server"] + " → local recovery"
            outcome = "deadline met" if task["deadline_met"] == "True" else "deadline missed"
            points = marks[key].copy()
            if not lanes:
                points += [("arrival",arrival), (outcome,deadline)]
            label = f'{task["task_id"]}  {task["kind"]}  |  {route}  |  {c["status"]}'
            lanes.append((label, bars[key], points))
        last = max([deadline] + [end for _,segments,_ in lanes for _,_,end in segments]
                   + [t for _,_,points in lanes for _,t in points])
        if not window or (arrival <= window[1] and last >= window[0]):
            groups.append(lanes)
    if not groups:
        raise ValueError("No tasks for this vehicle and time selection.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output) as pdf:
        for start in range(0, len(groups), 12):
            lanes = [lane for group in groups[start:start+12] for lane in group]
            fig, ax = plt.subplots(figsize=(15, 4 + .33*len(lanes)))
            fig.subplots_adjust(left=.32, right=.98, bottom=.25)
            for y, (_,segments,points) in enumerate(lanes):
                for phase,left,right in segments:
                    ax.barh(y,right-left,left=left,height=.46,color=COLORS[phase])
                for label,t in points:
                    marker,color = MARKS[label]
                    ax.plot(t,y,marker=marker if marker != "!" else "$!$", color=color,
                            markersize=7 if label=="accepted" else 4, linestyle="none")
            ax.set(yticks=range(len(lanes)), yticklabels=[x[0] for x in lanes],
                   xlabel="Simulation time (ms)", title=f"{run.parents[2].name} / {run.parents[1].name} / {run.parent.name} / {run.name}  •  Vehicle {vehicle}")
            ax.tick_params(axis="y",labelsize=8)
            ax.invert_yaxis()
            if window:
                ax.set_xlim(*window)
            handles = [Patch(color=color,label=key) for key,color in COLORS.items()]
            handles += [Line2D([],[],linestyle="none",marker=m if m!="!" else "$!$",color=color,label=key)
                        for key,(m,color) in MARKS.items()]
            fig.legend(handles=handles,loc="lower center",ncol=7,fontsize=8)
            pdf.savefig(fig)
            plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("experiment","setup","policy"):
        p.add_argument("--"+arg,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--vehicle",type=int,required=True)
    p.add_argument("--window",type=float,nargs=2,metavar=("START","END"))
    p.add_argument("--output",type=Path,help="PDF filename")
    args = p.parse_args()
    if args.window and args.window[0] >= args.window[1]:
        p.error("Window end must exceed start.")
    run = ROOT/"results"/"experiments"/args.experiment/args.setup/f"seed_{args.seed}"/args.policy
    output = args.output or ROOT/"charts"/args.experiment/args.setup/f"seed_{args.seed}"/args.policy/f"vehicle_{args.vehicle}.pdf"
    if output.suffix.lower() != ".pdf":
        p.error("--output must end in .pdf")
    try:
        draw(run, output, args.vehicle, args.window)
    except (OSError, ValueError) as error:
        p.error(str(error))
    print(output)


if __name__ == "__main__":
    main()
