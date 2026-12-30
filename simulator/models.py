"""One logical task, its execution copies, and one CPU per resource."""

from collections import deque
from dataclasses import dataclass, field

from .config import check_number


def milliseconds(value):
    # Normalize arithmetic so, for example, 0.1 + 0.2 and 0.3 share a timestamp.
    return round(value, 9)


@dataclass(frozen=True)
class Task:
    task_id: str
    vehicle_id: int
    kind: str
    arrival_ms: float
    relative_deadline_ms: float
    local_time_ms: float
    edge_time_ms: float
    soft_destination: str | None = None

    image_id: str | None = None
    input_bytes: int | None = None

    def __post_init__(self):
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a nonempty string")
        if type(self.vehicle_id) is not int or self.vehicle_id < 0:
            raise ValueError("vehicle_id must be a nonnegative integer")
        if self.kind not in ("hard", "soft"):
            raise ValueError("kind must be hard or soft")
        check_number("arrival_ms", self.arrival_ms)
        for name in ("relative_deadline_ms", "local_time_ms", "edge_time_ms"):
            check_number(name, getattr(self, name), strictly_positive=True)
        named_edge = (isinstance(self.soft_destination, str) and self.soft_destination.startswith("edge_")
                      and self.soft_destination[5:].isdigit())
        if self.soft_destination not in (None, "local", "edge") and not named_edge:
            raise ValueError("soft_destination must be local, edge, edge_N, or null")
        if self.kind == "hard" and self.soft_destination is not None:
            raise ValueError("Hard tasks always have both copies; omit soft_destination")

    @property
    def deadline_ms(self):
        return milliseconds(self.arrival_ms + self.relative_deadline_ms)


@dataclass
class TaskCopy:
    task: Task
    destination: str
    processor: str
    duration_ms: float
    status: str = "created"
    queued_ms: float | None = None
    started_ms: float | None = None
    compute_finished_ms: float | None = None
    result_ms: float | None = None

    quality: float | None = None
    spent_ms: float = 0
    segment_ms: float = 0
    wait_ms: float = 0
    ready_ms: float = 0
    canceled_ms: float | None = None
    overhead_ms: float = 0
    upload_attempts: int = 0
    download_attempts: int = 0
    edge_spent_ms: float = 0
    original_server: str | None = None

    @property
    def copy_id(self):
        return f"{self.task.task_id}:{'edge' if self.original_server else self.destination}"


@dataclass
class TaskRecord:
    task: Task
    copies: list[TaskCopy] = field(default_factory=list)
    deadline_met: bool | None = None


    # A timely edge result supersedes the local backup in both modes.
    def selected_result(self, benchmark=False):
        delivered = [c for c in self.copies if c.result_ms is not None]
        if self.task.kind == "soft":
            return next(iter(delivered), None)
        timely = [c for c in delivered if c.result_ms <= self.task.deadline_ms]
        if benchmark:
            return max(timely, key=lambda c: (c.quality, -c.result_ms), default=None)
        return max(timely, key=lambda c: (c.destination == "edge", -c.result_ms), default=None)


class EdgeQueue:
    """FIFO within each priority class; track waiting service in clock ticks."""
    def __init__(self):
        self.jobs = {"hard": deque(), "soft": deque()}
        self.ticks = {"hard": 0, "soft": 0}
        self.sequence = 0

    def __len__(self):
        return len(self.jobs["hard"]) + len(self.jobs["soft"])

    def append(self, copy):
        kind = copy.task.kind
        self.jobs[kind].append((self.sequence, copy))
        self.sequence += 1
        self.ticks[kind] += round(copy.duration_ms * 1e9)

    def remove(self, copy):
        kind = copy.task.kind
        _, head = self.jobs[kind].popleft()
        assert head is copy
        self.ticks[kind] -= round(copy.duration_ms * 1e9)


@dataclass
class Processor:
    name: str
    queue: deque | EdgeQueue = field(default_factory=deque)
    running: TaskCopy | None = None
    blocked_until: float = 0
    wake_ms: float | None = None
    infeasible: bool = False
    profile: dict = field(default_factory=dict)
