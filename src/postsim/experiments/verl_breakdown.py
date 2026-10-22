"""Opt-in vLLM transition measurements, loaded by workers after GPU binding.

Only whole sleep/wake calls and their synchronous allocator subcalls are timed.
No extra GPU synchronization, tensor copies or allocation tracing is inserted.
"""
from contextvars import ContextVar
from functools import wraps
import gc
import time

import torch
from vllm.device_allocator import cumem
from vllm.v1.worker.gpu_worker import Worker
from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension

from .verl_probe import emit, wrap_method


_parts = ContextVar("postsim_transition_parts", default=None)


def _time_part(module, name):
    method = getattr(module, name)

    @wraps(method)
    def measured(*args, **kwargs):
        parts = _parts.get()
        if parts is None:
            return method(*args, **kwargs)
        start = time.perf_counter_ns()
        try:
            return method(*args, **kwargs)
        finally:
            value = parts.setdefault(name, {"calls": 0, "elapsed_ns": 0})
            value["calls"] += 1
            value["elapsed_ns"] += time.perf_counter_ns() - start
    setattr(module, name, measured)


def _allocator_call(name):
    method = getattr(cumem.CuMemAllocator, name)

    @wraps(method)
    def measured(self, *args, **kwargs):
        totals = {}
        for data in self.pointer_to_data.values():
            value = totals.setdefault(data.tag, {"allocations": 0, "bytes": 0})
            value["allocations"] += 1
            value["bytes"] += data.handle[1]
        parts = {}
        token = _parts.set(parts)
        start = time.perf_counter_ns()
        try:
            return method(self, *args, **kwargs)
        finally:
            elapsed = time.perf_counter_ns() - start
            _parts.reset(token)
            emit("allocator_transition", phase=name, elapsed_ns=elapsed, parts=parts,
                 allocations=totals, tags=kwargs.get("tags", args[0] if args else None),
                 rank=torch.distributed.get_rank())
    setattr(cumem.CuMemAllocator, name, measured)


for module, name in ((cumem, "unmap_and_release"), (cumem, "create_and_map"),
                     (gc, "collect"), (torch.cuda, "empty_cache")):
    _time_part(module, name)
for name in ("sleep", "wake_up"):
    _allocator_call(name)
    wrap_method(Worker, name, "worker_" + name)


class vLLMBreakdownExtension(vLLMColocateWorkerExtension):
    """Keep the upstream extension unchanged; module import installs measurements."""
