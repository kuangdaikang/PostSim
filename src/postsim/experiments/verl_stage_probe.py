"""Opt-in reference/optimizer boundary observations, without added synchronization.

CUDA events delimit stream envelopes, including submission gaps; these are not
isolated kernel costs. Results are read only after event.query() succeeds.
"""
from contextlib import contextmanager
from functools import wraps
import time

from .verl_probe import emit


_active = None
_pending = []


def install(module):
    import torch
    from torch.distributed.fsdp._fully_shard import _fsdp_collectives

    if getattr(module, "_postsim_stage_probe", False):
        return
    module._postsim_stage_probe = True
    counters = ("allocated_bytes.all.current", "reserved_bytes.all.current",
                "num_device_alloc", "num_device_free", "num_alloc_retries")

    def memory():
        stats = torch.cuda.memory_stats()
        return {key: stats.get(key, 0) for key in counters}

    def flush():
        for entry in list(_pending):
            if not all(row["_end"].query() for row in entry["parts"]):
                continue
            _pending.remove(entry)
            for row in entry["parts"]:
                row["stream_envelope_ns"] = round(row.pop("_start").elapsed_time(row.pop("_end")) * 1e6)
            emit("stage_detail", **entry)

    @contextmanager
    def part(name, **metadata):
        entry = _active
        row = {"name": name, "parent": entry["parent"], **metadata}
        index = len(entry["parts"])
        entry["parts"].append(row)
        entry["parent"] = index
        before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        before.record()
        wall, cpu = time.monotonic_ns(), time.thread_time_ns()
        try:
            yield
        finally:
            row.update(start_ns=wall, wall_ns=time.monotonic_ns() - wall,
                       thread_cpu_ns=time.thread_time_ns() - cpu, _start=before, _end=after)
            after.record()
            entry["parent"] = row["parent"]

    def measured(function, name):
        @wraps(function)
        def call(*args, **kwargs):
            if _active is None or _active["kind"] != "optimizer":
                return function(*args, **kwargs)
            if name in ("item", "__bool__") and args[0].device.type != "cuda":
                return function(*args, **kwargs)
            with part(name):
                return function(*args, **kwargs)
        return call

    def window(function, kind):
        @wraps(function)
        def call(engine, *args, **kwargs):
            global _active
            if kind == "reference" and not engine.engine_config.forward_only:
                return function(engine, *args, **kwargs)
            flush()
            assert _active is None
            entry = {"kind": kind, "rank": torch.distributed.get_rank(),
                     "parts": [], "parent": None, "memory_before": memory()}
            _active = entry
            try:
                with part(kind):
                    result = function(engine, *args, **kwargs)
            finally:
                _active = None
            entry["memory_after"] = memory()
            del entry["parent"]
            _pending.append(entry)
            flush()
            return result
        return call

    original_inputs = _fsdp_collectives._get_param_all_gather_inputs

    @wraps(original_inputs)
    def inputs(params):
        if _active is None or _active["kind"] != "reference":
            return original_inputs(params)
        with part("reference_inputs",
                  parameter_shapes=[list(p._sharded_local_tensor.shape) for p in params],
                  source_bytes=sum(p._sharded_local_tensor.numel() * p._sharded_local_tensor.element_size()
                                   for p in params)):
            return original_inputs(params)

    _fsdp_collectives._get_param_all_gather_inputs = inputs
    module.fsdp2_clip_grad_norm_ = measured(module.fsdp2_clip_grad_norm_, "clip_grad_norm")
    torch.optim.AdamW.step = measured(torch.optim.AdamW.step, "adamw")
    torch._foreach_sqrt = measured(torch._foreach_sqrt, "adamw_sqrt")
    for name in ("item", "__bool__"):
        setattr(torch.Tensor, name, measured(getattr(torch.Tensor, name), name))
    engine = module.FSDPEngine
    engine.optimizer_step = window(engine.optimizer_step, "optimizer")
    engine_head = module.FSDPEngineWithLMHead
    engine_head.forward_step = window(engine_head.forward_step, "reference")

    # The next engine transfer is after existing role completion boundaries.
    # Query pending events here; no device wait is introduced for observation.
    original_to = engine.to

    @wraps(original_to)
    def transfer(*args, **kwargs):
        flush()
        return original_to(*args, **kwargs)

    engine.to = transfer
    emit("stage_probe_installed", scope="Reference input preparation and optimizer boundaries",
         added_cuda_synchronization=False)
