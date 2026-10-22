"""Optional CPU-clock observation for one synchronous role per worker process.

This observer adds no CUDA synchronization and produces no simulator costs.
Hook records stay in memory until the role ends, including autograd threads.
"""
from collections import defaultdict
from functools import wraps
import threading
import time


ROLES = {"old_log_prob", "reference_log_prob", "actor_update"}
_active = None
_installed = False


def _union_ns(intervals):
    total, end = 0, -1
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


class RoleCollector:
    def __init__(self, phase, wall_start, cpu_start, thread_id):
        self.phase = phase
        self.wall_start, self.cpu_start, self.thread_id = wall_start, cpu_start, thread_id
        self.records = []

    def finish(self, wall_end, cpu_end):
        threads, groups = defaultdict(list), defaultdict(list)
        for record in self.records:
            kind, unit, method, thread_id, wall_a, wall_b, cpu_a, cpu_b = record
            threads[thread_id].append(record)
            groups[kind, unit, method].append(record)
        thread_rows = []
        for thread_id, records in sorted(threads.items()):
            sync = [r for r in records if r[0] == "tensor_sync"]
            thread_rows.append({
                "native_thread_id": thread_id,
                "calls": len(records),
                "observed_wall_union_ns": _union_ns((r[4], r[5]) for r in records),
                "observed_cpu_union_ns": _union_ns((r[6], r[7]) for r in records),
                "observed_cpu_envelope_ns": max(r[7] for r in records) - min(r[6] for r in records),
                "tensor_sync_wall_union_ns": _union_ns((r[4], r[5]) for r in sync),
                "tensor_sync_cpu_union_ns": _union_ns((r[6], r[7]) for r in sync),
            })
        group_rows = [{"kind": kind, "unit": unit, "method": method, "calls": len(records),
                       "wall_sum_ns": sum(r[5] - r[4] for r in records),
                       "thread_cpu_sum_ns": sum(r[7] - r[6] for r in records)}
                      for (kind, unit, method), records in sorted(groups.items())]
        return {
            "phase": self.phase, "role_wall_ns": wall_end - self.wall_start,
            "role_native_thread_id": self.thread_id, "role_thread_cpu_ns": cpu_end - self.cpu_start,
            "hook_cpu_union_ns": sum(r["observed_cpu_union_ns"] for r in thread_rows),
            "role_and_other_observed_thread_cpu_envelope_ns": cpu_end - self.cpu_start + sum(
                r["observed_cpu_envelope_ns"] for r in thread_rows if r["native_thread_id"] != self.thread_id),
            "threads": thread_rows, "groups": group_rows,
            "limits": [
                "Group sums include nested calls; only per-thread unions deduplicate them.",
                "Role-thread CPU already contains its hooks; do not add those hook costs again.",
                "Other-thread envelopes include unobserved work between hooks and omit threads without hooks.",
                "Wall minus thread CPU includes scheduling/GIL/waiting; CPU can include driver spin and probe overhead.",
                "Thread CPU totals are work, not a critical-path delay or a simulator cost table.",
            ],
        }


def begin_role(phase, wall_start, cpu_start):
    global _active
    if _active is not None:
        raise RuntimeError("Host observation requires one synchronous role per worker process")
    _active = RoleCollector(phase, wall_start, cpu_start, threading.get_native_id())
    return _active


def finish_role(collector, wall_end, cpu_end):
    global _active
    _active = None
    return collector.finish(wall_end, cpu_end)


def _wrap(method, kind, name):
    @wraps(method)
    def observed(instance, *args, **kwargs):
        collector = _active
        if collector is None:
            return method(instance, *args, **kwargs)
        thread_id = threading.get_native_id()
        unit = (getattr(instance, "_module_fqn", None) or "root") if kind == "fsdp" else instance.device.type
        wall_start, cpu_start = time.monotonic_ns(), time.thread_time_ns()
        try:
            return method(instance, *args, **kwargs)
        finally:
            cpu_end, wall_end = time.thread_time_ns(), time.monotonic_ns()
            # CPython list append keeps concurrent autograd-thread records intact.
            collector.records.append((kind, unit, name, thread_id, wall_start, wall_end, cpu_start, cpu_end))
    return observed


def install(torch):
    global _installed
    if _installed:
        return
    from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

    for name in ("pre_forward", "post_forward", "pre_backward", "post_backward", "finalize_backward"):
        setattr(FSDPParamGroup, name, _wrap(getattr(FSDPParamGroup, name), "fsdp", name))
    for name in ("item", "__bool__", "cpu"):
        setattr(torch.Tensor, name, _wrap(getattr(torch.Tensor, name), "tensor_sync", name))
    _installed = True
