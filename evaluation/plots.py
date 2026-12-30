import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd
import json

COLORS = dict(hard="#37699b", soft="#44906a", upload="#ce8536", download="#805da3", cancellation="#cb5147")


def gantts(path, start=0, end=200, vehicle=None):
    cfg = json.loads((path / "config.json").read_text())
    if end <= start or vehicle is not None and not 0 <= vehicle < cfg["vehicles"]:
        raise ValueError("Invalid chart window or vehicle ID")
    segments = pd.read_parquet(path / "intervals.parquet")
    events = pd.read_parquet(path / "events.parquet")
    segments = segments[(segments.end_ms > start) & (segments.start_ms < end)]
    events = events[events.time_ms.between(start, end)]
    cpus = [f"vehicle_{i}" for i in range(cfg["vehicles"])]
    edges = [f"edge_{i}" for i in range(len(cfg["environment"]["servers"]))]
    vehicles = range(len(cpus)) if vehicle is None else [vehicle]
    for v in [*vehicles, None]:
        resource_view = v is None
        if resource_view:
            lanes = cpus + edges
            rows = segments[segments.phase.isin(["execution", "cancellation"])]
            title = "All CPU resources"
        else:
            rows = segments[segments.vehicle_id == v]
            lanes = [cpus[v], *edges, "upload", "download", "deadlines", "results"]
            title = f"Vehicle {v}"
        fig, ax = plt.subplots(figsize=(12, max(4, .48*len(lanes)+1.8)), layout="constrained")
        for r in rows.itertuples():
            lane = r.phase if r.phase in ("upload", "download") else r.resource_id
            left, right = max(start, r.start_ms), min(end, r.end_ms)
            color = COLORS[r.kind if r.phase == "execution" else r.phase]
            ax.barh(lanes.index(lane), right-left, left=left, height=.65, color=color, edgecolor="white", linewidth=.35)
            ax.text((left+right)/2, lanes.index(lane), r.task_id, fontsize=6, ha="center", va="center", rotation=30)
        if not resource_view:
            for r in events[events.vehicle_id == v].itertuples():
                if r.event == "result" or (r.event == "deadline" and r.kind == "hard"):
                    lane, marker = ("results", "o") if r.event == "result" else ("deadlines", "v")
                    ax.plot(r.time_ms, lanes.index(lane), marker, color=COLORS[r.kind], ms=4)
        ax.set(yticks=range(len(lanes)), yticklabels=lanes, xlim=(start,end), xlabel="Simulation time (ms)", title=title)
        ax.invert_yaxis()
        ax.legend(handles=[Patch(color=c, label=k) for k,c in COLORS.items()], ncol=5, loc="upper center", bbox_to_anchor=(.5,-.15))
        fig.savefig(path / ("gantt_resources.png" if resource_view else f"gantt_vehicle_{v}.png"), dpi=125)
        plt.close(fig)


def comparison(summary, parameter, metrics, folder):
    for metric, label in metrics.items():
        fig, ax = plt.subplots(layout="constrained")
        for policy, group in summary.groupby("policy"):
            ax.errorbar(group[parameter], group[metric+"_mean"], yerr=group[metric+"_std"].fillna(0),
                        marker="o", capsize=3, label=policy)
        ax.set(xlabel=parameter.replace("_"," "), ylabel=label)
        ax.legend()
        fig.savefig(folder / f"{metric}.png", dpi=125)
        plt.close(fig)
