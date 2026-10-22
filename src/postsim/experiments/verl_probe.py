"""Measurement hooks for the pinned verl V1 sync path; no simulator costs."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import importlib
import importlib.abc
import importlib.machinery
import inspect
import itertools
import json
import os
from pathlib import Path
import sys
import threading
import time


_parent = ContextVar("postsim_probe_parent", default=None)
_phase = ContextVar("postsim_probe_phase", default=None)
_poll_stats = ContextVar("postsim_probe_poll_stats", default=None)
_ids = itertools.count()
_installed = False
_nvml = None


def memory_snapshot():
    # Never create a CUDA context in a CPU-only controller just to observe memory.
    result = {"torch_process": None, "nvml_devices": []}
    if os.getenv("POSTSIM_PROBE_MODE") in ("timing", "breakdown"):
        return result
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        try:
            device = torch.cuda.current_device()
            result["torch_process"] = {
                "logical_device": device,
                "allocated_bytes": torch.cuda.memory_allocated(device),
                "reserved_bytes": torch.cuda.memory_reserved(device),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "peak_scope": "process_since_last_reset",
            }
        except Exception as exc:
            result["torch_error"] = f"{type(exc).__name__}: {exc}"
    uuids = os.environ.get("POSTSIM_GPU_UUIDS", "").split(",")
    if not any(uuids):
        return result
    global _nvml
    try:
        if _nvml is None:
            _nvml = importlib.import_module("pynvml")
            _nvml.nvmlInit()
        for uuid in uuids:
            handle = _nvml.nvmlDeviceGetHandleByUUID(uuid)
            memory = _nvml.nvmlDeviceGetMemoryInfo(handle)
            processes = _nvml.nvmlDeviceGetComputeRunningProcesses(handle)
            result["nvml_devices"].append({
                "uuid": uuid, "used_bytes": memory.used, "total_bytes": memory.total,
                "processes": [{"pid": p.pid, "used_bytes": p.usedGpuMemory} for p in processes],
            })
    except Exception as exc:
        result["nvml_error"] = f"{type(exc).__name__}: {exc}"
    return result


def emit(event, **fields):
    directory = Path(os.environ["POSTSIM_PROBE_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    record = {"event": event, "pid": os.getpid(), "monotonic_ns": time.monotonic_ns(),
              "wall_time_ns": time.time_ns(), "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
              **fields}
    with (directory / f"pid-{os.getpid()}.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")


def _synchronize(reset_peak=False):
    torch = sys.modules.get("torch")
    if (os.getenv("POSTSIM_PROBE_MODE") == "diagnostic" and torch is not None
            and torch.cuda.is_initialized()):
        torch.cuda.synchronize()
        if reset_peak:
            torch.cuda.reset_peak_memory_stats()


def engine_state_snapshot(engine):
    """Inspect local tensor metadata only; do not copy or read tensor contents."""
    def payloads(tensors):
        buckets = {}
        for kind, value in tensors:
            local = value.to_local() if hasattr(value, "to_local") else value
            key = (kind, str(local.device), str(local.dtype))
            bucket = buckets.setdefault(key, {"kind": kind, "device": str(local.device),
                "dtype": str(local.dtype), "tensors": 0, "local_payload_bytes": 0,
                "pinned_payload_bytes": 0})
            size = local.numel() * local.element_size()
            bucket["tensors"] += 1
            bucket["local_payload_bytes"] += size
            if local.device.type == "cpu" and local.is_pinned():
                bucket["pinned_payload_bytes"] += size
        return list(buckets.values())

    optimizer = getattr(engine, "optimizer", None)
    states = ((key, value) for state in optimizer.state.values() for key, value in state.items()
              if hasattr(value, "numel")) if optimizer is not None else ()
    return {"forward_only": engine.engine_config.forward_only, "engine_mode": engine.mode,
            "manual_param_offload": engine.is_param_offload_enabled,
            "manual_optimizer_offload": engine.is_optimizer_offload_enabled,
            "fsdp2_cpu_offload_policy": engine._uses_fsdp2_cpu_offload_policy,
            "parameters": payloads(("parameter", p) for p in engine.module.parameters()),
            "optimizer": payloads(states)}


@contextmanager
def span(phase, metadata, reset_peak=False, engine=None):
    identifier = next(_ids)
    parent = _parent.get()
    _synchronize(reset_peak)
    emit("begin", span_id=identifier, parent_span_id=parent, phase=phase,
         metadata=metadata, memory=memory_snapshot(),
         **({"engine_state": engine_state_snapshot(engine)} if engine is not None else {}))
    token = _parent.set(identifier)
    phase_token = _phase.set(phase)
    start = time.monotonic_ns()
    host = None
    if os.getenv("POSTSIM_HOST_PROBE") == "1" and os.getenv("POSTSIM_PROBE_MODE") == "breakdown":
        from . import verl_host_probe as host
    cpu_start = time.thread_time_ns() if host is not None else None
    collector = host.begin_role(phase, start, cpu_start) if host is not None and phase in host.ROLES else None
    status, error = "completed", None
    try:
        yield
    except BaseException as exc:
        status, error = "failed", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed = time.monotonic_ns() - start
        _parent.reset(token)
        _phase.reset(phase_token)
        # A failed CUDA operation must retain its original exception.
        if status == "completed":
            _synchronize()
            elapsed = time.monotonic_ns() - start
        cpu_end = time.thread_time_ns() if host is not None else None
        host_fields = ({"thread_cpu_elapsed_ns": cpu_end - cpu_start,
                        "native_thread_id": threading.get_native_id()} if host is not None else {})
        host_summary = host.finish_role(collector, start + elapsed, cpu_end) if collector is not None else None
        emit("end", span_id=identifier, parent_span_id=parent, phase=phase,
             metadata=metadata, status=status, error=error, elapsed_ns=elapsed, memory=memory_snapshot(),
             **({"engine_state": engine_state_snapshot(engine)} if engine is not None and status == "completed" else {}),
             **host_fields)
        if host_summary is not None:
            emit("host_role_summary", span_id=identifier, metadata=metadata, status=status, **host_summary)


def _metadata(method, instance, args, kwargs):
    bound = inspect.signature(method).bind(instance, *args, **kwargs)
    bound.apply_defaults()
    arguments = bound.arguments
    record = {"class": type(instance).__name__,
              "global_step": arguments.get("global_steps", getattr(instance, "global_steps", None)),
              "role": getattr(instance, "role", None), "rank": getattr(instance, "rank", None),
              "replica_rank": getattr(instance, "replica_rank", None),
              "engine_forward_only": getattr(getattr(instance, "engine_config", None), "forward_only", None)}
    model_config = getattr(getattr(instance, "module", None), "config", None)
    record["attn_implementation"] = getattr(model_config, "_attn_implementation", None)
    record["forward_only"] = arguments.get("forward_only")
    if "tags" in arguments:
        record["tags"] = arguments["tags"]
    if method.__name__ == "to":
        record["transfer_request"] = {key: arguments.get(key) for key in ("device", "model", "optimizer", "grad")}
    batch = arguments.get("micro_batch", arguments.get("data"))
    if batch is not None:
        record["batch_type"] = type(batch).__name__
        # V1 dispatch passes queue metadata before the upstream decorator fetches tensors.
        if not hasattr(batch, "shape"):
            record["batch_size"] = batch.size
            return record
        record["batch_shape"] = [str(x) for x in batch.shape]
        if "input_ids" in batch:
            ids = batch["input_ids"]
            record["input_shape"] = [str(x) for x in ids.shape]
            record["input_dtype"] = str(ids.dtype)
            record["input_num_tokens"] = ids.values().numel() if getattr(ids, "is_nested", False) else ids.numel()
            # These are host metadata on the checked path. Avoid implicit GPU copies.
            if getattr(ids, "is_nested", False) and ids.device.type == "cpu":
                record["sequence_lengths"] = ids.offsets().diff().tolist()
                if "loss_mask" in batch:
                    mask = batch["loss_mask"]
                    if mask.device.type == "cpu":
                        record["response_lengths"] = [int(x.sum()) for x in mask.unbind()]
                if "uid" in batch:
                    record["group_ids"] = list(batch["uid"])
    return record


def capture_workload(instance, batch):
    """Record exact CPU lengths outside timing_s/step, before normal rollout dumping."""
    tq = importlib.import_module("transfer_queue")
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id,
                           select_fields=["prompts", "responses", "rm_scores"])
    prompts, responses = data["prompts"], data["responses"]
    if prompts.device.type != "cpu" or responses.device.type != "cpu":
        raise ValueError("Workload capture expects the native CPU dump tensors")
    scores = data["rm_scores"].sum(dim=1).tolist()
    samples = [{"sample_id": key, "group_id": key.rsplit("_", 2)[0],
                "prompt_tokens": prompt.numel(), "output_tokens": response.numel(), "reward": score}
               for key, prompt, response, score in zip(batch.keys, prompts.unbind(), responses.unbind(), scores)]
    emit("workload_round", round_id=instance.global_steps - 1, samples=samples)


@contextmanager
def publication_profile(instance, phase, metadata):
    # Upstream stops its training profiler before publication. Capture that
    # distinct path once; exporting is outside the observed publication span.
    if (os.getenv("POSTSIM_PROBE_MODE") != "breakdown" or phase != "weight_sync"
            or metadata["global_step"] != 2 or not instance.profiler.check_enable()):
        yield
        return
    import torch
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as profile:
        with torch.profiler.record_function("postsim_publication"):
            yield
    path = Path(os.environ["POSTSIM_PROBE_DIR"]).parent / "traces"
    path.mkdir(exist_ok=True)
    profile.export_chrome_trace(str(path / f"publication-rank{metadata['rank']}-pid{os.getpid()}.json"))


def wrap_method(cls, name, phase, reset_peak=False):
    method = getattr(cls, name)
    if getattr(method, "_postsim_probe", False):
        return
    if inspect.iscoroutinefunction(inspect.unwrap(method)):
        @wraps(method)
        async def wrapped(instance, *args, **kwargs):
            metadata = _metadata(method, instance, args, kwargs)
            with publication_profile(instance, phase, metadata):
                with span(phase, metadata, reset_peak):
                    return await method(instance, *args, **kwargs)
    else:
        @wraps(method)
        def wrapped(instance, *args, **kwargs):
            if phase == "dump_workload":
                bound = inspect.signature(method).bind(instance, *args, **kwargs)
                capture_workload(instance, bound.arguments["batch"])
            engine = instance if (phase in ("engine_transfer", "optimizer_step")
                                  and os.getenv("POSTSIM_PROBE_MODE") != "breakdown") else None
            with span(phase, _metadata(method, instance, args, kwargs), reset_peak, engine=engine):
                return method(instance, *args, **kwargs)
    wrapped._postsim_probe = True
    setattr(cls, name, wrapped)


_TARGETS = {
    "verl.trainer.ppo.v1.trainer_base": [
        ("PPOTrainer", "step", "sample_and_update"), ("PPOTrainer", "_log_rollout_data", "dump_workload")],
    "verl.trainer.ppo.v1.trainer_sync": [
        ("PPOTrainerSync", "on_sample_end", "rollout_sleep_barrier"),
        ("PPOTrainerSync", "on_step_end", "publish_barrier")],
    "verl.workers.engine_workers": [
        ("ActorRolloutRefWorker", "update_actor", "actor_update"),
        ("ActorRolloutRefWorker", "compute_log_prob", "old_log_prob"),
        ("ActorRolloutRefWorker", "compute_ref_log_prob", "reference_log_prob"),
        ("ActorRolloutRefWorker", "update_weights", "weight_sync"),
        ("TrainingWorker", "train_batch", "optimizer_batch")],
    "verl.workers.engine.fsdp.transformer_impl": [
        ("FSDPEngineWithLMHead", "forward_step", "physical_forward"),
        ("FSDPEngine", "to", "engine_transfer"),
        ("FSDPEngine", "optimizer_step", "optimizer_step")],
    "verl.workers.rollout.vllm_rollout.vllm_async_server": [
        ("vLLMHttpServer", "sleep", "rollout_sleep"), ("vLLMHttpServer", "wake_up", "rollout_wake")],
}


def observed_targets():
    if os.getenv("POSTSIM_PROBE_MODE") == "timing":
        return {name: calls for name, calls in _TARGETS.items() if name.startswith("verl.trainer.ppo.v1.")}
    if os.getenv("POSTSIM_PROBE_MODE") == "breakdown":
        return {**_TARGETS, "verl.trainer.ppo.v1.replay_buffer": [],
            "verl.workers.rollout.vllm_rollout.vllm_rollout": [
            ("ServerAdapter", "resume", "resume_rollout"),
            ("ServerAdapter", "update_weights", "transfer_weights")],
            "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer": [
                ("BucketedWeightSender", "_init_buffer", "ipc_init"),
                ("BucketedWeightSender", "_cleanup", "ipc_cleanup")]}
    return _TARGETS


def _patch_module(module):
    for cls, name, phase in observed_targets()[module.__name__]:
        wrap_method(getattr(module, cls), name, phase, reset_peak=phase == "actor_update")
    if os.getenv("POSTSIM_PROBE_MODE") == "breakdown":
        if (module.__name__ == "verl.workers.engine.fsdp.transformer_impl"
                and os.getenv("POSTSIM_STAGE_PROBE") == "1"):
            from .verl_stage_probe import install
            install(module)
        if module.__name__ == "verl.trainer.ppo.v1.replay_buffer":
            measure_replay_polls(module.ReplayBuffer)
        if module.__name__ == "verl.workers.engine_workers":
            _measure_cache_release()
            if os.getenv("POSTSIM_HOST_PROBE") == "1":
                from .verl_host_probe import install
                install(sys.modules["torch"])
        if module.__name__ == "verl.workers.rollout.vllm_rollout.vllm_async_server":
            module.vLLMHttpServer._get_worker_extension_cls = lambda self: (
                "postsim.experiments.verl_breakdown.vLLMBreakdownExtension")
    emit("probe_module_patched", module=module.__name__)


def measure_replay_polls(cls):
    """Aggregate native polling waits; write once per sample, with no device query."""
    sample, wait = cls.sample, cls._wait_for_next_poll
    if getattr(sample, "_postsim_probe", False):
        return

    @wraps(wait)
    def measured_wait(self, *args, **kwargs):
        stats = _poll_stats.get()
        if stats is None:
            return wait(self, *args, **kwargs)
        start = time.monotonic_ns()
        stats["poll_count"] += 1
        stats["requested_sleep_ns"] += round(self.poll_interval * 1e9)
        try:
            return wait(self, *args, **kwargs)
        finally:
            # Includes the original wait's occasional debug logging, not GPU work.
            stats["poll_wait_ns"] += time.monotonic_ns() - start

    @wraps(sample)
    def measured_sample(self, global_steps, partition_id, batch_size):
        stats = {"poll_count": 0, "requested_sleep_ns": 0, "poll_wait_ns": 0}
        token = _poll_stats.set(stats)
        start = time.monotonic_ns()
        status = "failed"
        try:
            result = sample(self, global_steps, partition_id, batch_size)
            status = "completed"
            return result
        finally:
            elapsed = time.monotonic_ns() - start
            _poll_stats.reset(token)
            emit("replay_sample", global_step=global_steps, partition_id=partition_id,
                 batch_size=batch_size, poll_interval_s=self.poll_interval,
                 start_ns=start, elapsed_ns=elapsed, status=status, **stats)

    measured_sample._postsim_probe = True
    cls.sample, cls._wait_for_next_poll = measured_sample, measured_wait


def _measure_cache_release():
    import torch
    for module, name in ((torch.cuda, "empty_cache"), (torch.cuda.memory, "_set_allocator_settings")):
        method = getattr(module, name)
        if getattr(method, "_postsim_probe", False):
            continue
        def wrap(original, label):
            @wraps(original)
            def measured(*args, **kwargs):
                phase = _phase.get()
                if phase is None:
                    return original(*args, **kwargs)
                before = torch.cuda.memory_reserved()
                start = time.monotonic_ns()
                try:
                    return original(*args, **kwargs)
                finally:
                    elapsed = time.monotonic_ns() - start
                    emit("runtime_call", phase=phase, name=label, elapsed_ns=elapsed,
                         reserved_before=before, reserved_after=torch.cuda.memory_reserved(),
                         parent_span_id=_parent.get(), rank=torch.distributed.get_rank())
            measured._postsim_probe = True
            return measured
        setattr(module, name, wrap(method, name))


class _ProbeLoader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        _patch_module(module)


class _ProbeFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname in observed_targets():
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is not None:
                spec.loader = _ProbeLoader(spec.loader)
            return spec
        return None


def install_worker_probe():
    global _installed
    if _installed:
        return
    # Ray runs setup before task-specific GPU binding. Import no CUDA-aware libraries here.
    sys.meta_path.insert(0, _ProbeFinder())
    for name in observed_targets():
        if name in sys.modules:
            _patch_module(sys.modules[name])
    _installed = True
    emit("probe_installed", mode=os.environ["POSTSIM_PROBE_MODE"],
         torch_imported="torch" in sys.modules, targets=observed_targets(),
         host_probe_enabled=os.getenv("POSTSIM_HOST_PROBE") == "1")
