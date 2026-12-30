"""Estimate a new task's latency from the CPUs and queues visible at arrival."""
from .policies import edge_priority, edge_head


def remaining(copy, cpu, now):
    elapsed = now - copy.segment_ms if cpu.running is copy else 0
    return max(0, copy.duration_ms - copy.spent_ms - elapsed)


def local_latency(sim, task):
    cpu = sim.processors[f"vehicle_{task.vehicle_id}"]
    cursor = max(sim.now, cpu.blocked_until)
    soft_work = sim.env["local"]["soft_mean_ms"] / sim.config["local_speed"]
    hard = []
    pending = list(cpu.queue)
    if cpu.running:
        pending.append(cpu.running)
    for copy in pending:
        work = remaining(copy, cpu, sim.now)
        if copy.task.kind == "hard":
            hard.append((copy.task.deadline_ms, work))
        else:
            soft_work += work

    # Pack reservations backward. Soft work runs in the gaps before each slot.
    slots = []
    limit = float("inf")
    for deadline, work in sorted(hard, reverse=True):
        limit = min(limit, deadline) - work
        slots.append((limit, work))
    finish = cursor + soft_work
    for start, work in reversed(slots):
        if start >= finish:
            break
        finish += work
    return finish - sim.now


def transfer_time(net, size, rate):
    """Expected time spent until delivery or exhaustion (one initial attempt)."""
    attempt = 8 * size / (1000 * rate) + net["rtt_ms"] / 2
    retries = sum(net["loss_probability"]**k for k in range(1, net["max_retries"] + 1))
    return attempt + retries * (attempt + net["retry_timeout_ms"])


def edge_wait(sim, cpu, kind, upload):
    """Dispatch known queued work on a scratch list until the candidate starts."""
    ready = sim.now + upload
    clock = sim.now
    if cpu.running:
        clock += remaining(cpu.running, cpu, sim.now)
    queue = cpu.queue
    hard_iter, soft_iter = iter(queue.jobs["hard"]), iter(queue.jobs["soft"])
    hard, soft = next(hard_iter, None), next(soft_iter, None)
    left = {k: ticks / 1e9 for k, ticks in queue.ticks.items()}
    while hard or soft:
        if clock >= ready:
            candidate_soft = sim.env["soft_priority"] + sim.env["aging_per_ms"] * (clock - ready)
            if candidate_soft > sim.env["hard_priority"]:
                # All older soft jobs also outrank hard jobs at this point.
                clock += left["soft"]
                if kind == "hard":
                    clock += left["hard"]
                break
        head = edge_head(hard, soft, clock, sim.env)
        next_job = head[1]
        priority = sim.env["hard_priority"] if kind == "hard" else (
            sim.env["soft_priority"] + sim.env["aging_per_ms"] * (clock - ready))
        if clock >= ready and priority > edge_priority(next_job, clock, sim.env):
            break
        clock += next_job.duration_ms
        left[next_job.task.kind] -= next_job.duration_ms
        if head is hard:
            hard = next(hard_iter, None)
        else:
            soft = next(soft_iter, None)
    return max(0, clock - ready)


def choose(sim, task):
    net = sim.env["network"]
    upload = transfer_time(net, sim.input_size(task), net["uplink_mbps"])
    download = transfer_time(net, net["output_bytes"], net["downlink_mbps"])
    failure = net["loss_probability"] ** (1 + net["max_retries"])
    success = 1 - failure
    scores = {}
    if task.kind == "soft":
        scores["local"] = local_latency(sim, task)
    for server, profile in zip(sim.servers, sim.env["servers"]):
        wait = edge_wait(sim, sim.processors[server], task.kind, upload)
        compute = profile[f"{task.kind}_mean_ms"] / sim.config["edge_speed"]
        if task.kind == "hard":
            compute *= sim.env["density"]
        score = upload + success * (wait + compute + download)
        if task.kind == "soft":
            # Either exhausted leg triggers one local recovery. Estimate it from today's CPU state.
            score += (1 - success**2) * scores["local"]
        scores[server] = score
    # Dict order resolves equal estimates: local first, then ascending server ID.
    return min(scores, key=lambda name: round(scores[name], 9))
