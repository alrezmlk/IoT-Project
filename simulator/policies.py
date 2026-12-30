"""Synthetic service profiles and the two CPU scheduling rules."""
import math

from .models import milliseconds


def sample_profile(profile, kind, speed, density, rng):
    mean = profile[f"{kind}_mean_ms"]
    duration = rng.gauss(mean, math.sqrt(profile["variance_ms2"]))
    while duration <= 0:
        duration = rng.gauss(mean, math.sqrt(profile["variance_ms2"]))
    scale = density if kind == "hard" else 1
    duration = max(1e-9, milliseconds(duration * scale / speed))
    if kind == "soft":
        return duration, None
    mean = profile["accuracy_mean"]
    log_var = math.log1p(profile["accuracy_variance"] / mean**2)
    quality = rng.lognormvariate(math.log(mean) - log_var / 2, math.sqrt(log_var))
    return duration, min(1, quality)


def reservation(cpu, now):
    """Return the earliest reserved start and the EDF job that needs that slot."""
    pending = list(cpu.queue)
    if cpu.running:
        pending.insert(0, cpu.running)
    hard = sorted((c for c in pending if c.task.kind == "hard"), key=lambda c: c.task.deadline_ms)
    start = math.inf
    for copy in reversed(hard):
        remaining = copy.duration_ms - copy.spent_ms
        if copy is cpu.running:
            remaining -= now - copy.segment_ms
        start = milliseconds(min(start, copy.task.deadline_ms) - remaining)
    return start, hard[0] if hard else None


def edge_priority(copy, now, env):
    if copy.task.kind == "hard":
        return env["hard_priority"]
    return env["soft_priority"] + env["aging_per_ms"] * (now - copy.queued_ms)


def edge_head(hard, soft, now, env):
    """Only the oldest soft and oldest hard can win linear Aging."""
    if not hard:
        return soft
    if not soft:
        return hard
    soft_score = edge_priority(soft[1], now, env)
    if soft_score > env["hard_priority"] or (soft_score == env["hard_priority"] and soft[0] < hard[0]):
        return soft
    return hard
