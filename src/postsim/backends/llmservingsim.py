"""Pinned LLMServingSim frontend, sharing the injected native backend clock."""
from contextlib import contextmanager
from dataclasses import asdict
import importlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from ..contracts import Completion, ExecutionPlan
from ..errors import StateConflict, Unsupported


class LLMServingSimGeneration:
    def __init__(self, repository: Path, config: dict, output: Path, *, cost_provider=None):
        self.repository = repository.resolve()
        self.cost_provider = cost_provider
        self.profile_root = Path(config["profile_root"]).resolve() if config.get("profile_root") else None
        self.model_config_root = Path(config["model_config_root"]).resolve() if config.get("model_config_root") else None
        self.cost_provenance = (cost_provider.source if cost_provider is not None else
                                str(self.profile_root) if self.profile_root else "bundled_vendor_profile")
        self.output = output.resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.backend = None
        self.storage = None
        self.batches = []
        self.requests = []
        self.bootstrap = None
        self.prompt_tokens = self.generated_tokens = 0
        self._next_request = 0
        self.managed_residency = config.get("managed_residency", False)
        # These are the pinned CLI defaults, with explicit fixture overrides.
        args = SimpleNamespace(
            max_num_seqs=config["max_num_seqs"], max_num_batched_tokens=config["max_num_batched_tokens"],
            block_size=16, long_prefill_token_threshold=0, enable_chunked_prefill=True,
            enable_prefix_caching=False, npu_memory_utilization=config.get("gpu_memory_utilization", 0.9), reserve_full_isl=True,
            async_scheduling=True, enable_local_offloading=False, enable_attn_offloading=False,
            enable_sub_batch_interleaving=False, enable_block_copy=True,
            num_speculative_tokens=0, spec_acceptance_rate=None, spec_acceptance_policy="FIXED")
        with self._vendor_context():
            self.frontend = importlib.import_module("serving.__main__")
            if Path(self.frontend.__file__).resolve().parent.parent != self.repository:
                raise Unsupported("A different serving repository is already imported in this process")
            cluster_path = self.repository / config["cluster_config"]
            self.cluster = self.frontend.build_cluster_config(
                str(self.repository / "astra-sim"), str(cluster_path), inputs_root=str(self.output / "inputs"))
            if (self.cluster["num_nodes"] != 1 or self.cluster["num_instances"] != 1 or self.cluster["cxl_mem_size"]
                    or self.cluster["power_modeling"] or self.cluster["pim_models"][0] is not None):
                raise Unsupported("Generation supports one instance on one node, without offloading or PIM")
            self.instance = self.cluster["instances"][0]
            if self.instance["pd_type"] is not None or self.instance.get("dp_group") is not None:
                raise Unsupported("Disaggregated and DP generation are not connected yet")
            if self.instance["pp_size"] != 1:
                raise Unsupported("Pipeline-parallel generation is not connected yet")
            self.ranks = tuple(range(self.instance["num_npus"]))
            self.weight_views = (("rollout_weights",) if len(self.ranks) == 1 else
                                 tuple(f"rollout_weights:r{rank}" for rank in self.ranks))
            if self.frontend.num_experts(self.frontend.get_config(self.instance["model_name"])):
                raise Unsupported("The first generation adapter has only checked dense-model scheduling")
            self.runtime = self.frontend._build_instance_runtime_configs(
                [self.instance], args, {"float16": 16, "bfloat16": 16, "float32": 32, "fp8": 8})[0]
            if any(self.runtime[key] for key in (
                    "enable_prefix_caching", "enable_local_offloading", "enable_attn_offloading",
                    "enable_sub_batch_interleaving", "num_speculative_tokens")):
                raise Unsupported("Token identity, cache-version and offloading contracts are not connected yet")
            c = self.runtime
            self.scheduler = self.frontend.Scheduler(
                self.instance["model_name"], 0, 0, c["max_num_seqs"], c["max_num_batched_tokens"],
                len(self.ranks), self.instance["tp_size"], 1,
                self.instance["npu_mem"]["mem_size"], self.cluster["cpu_mem_size"][0],
                0, None, c["fp"], c["block_size"], 0, False, False, None, None,
                enable_chunked_prefill=c["enable_chunked_prefill"],
                long_prefill_token_threshold=c["long_prefill_token_threshold"],
                kv_cache_dtype=c["kv_cache_dtype"], npu_memory_utilization=c["npu_memory_utilization"],
                reserve_full_isl=c["reserve_full_isl"], async_scheduling=c["async_scheduling"])
        self.peak_npu_bytes = self.scheduler.memory.npu_used
        pool = self.scheduler.memory.npu_pool
        self.kv_pool_bytes = pool.num_blocks * pool.bytes_per_block
        self.kv_views = tuple(f"rollout_kv:r{rank}" for rank in self.ranks)
        self.configs = {name: Path(self.cluster[f"{name}_config_path"]) for name in ("system", "network", "memory")}

    def attach_storage(self, storage):
        memory = self.scheduler.memory
        for rank, view in zip(self.ranks, self.weight_views):
            device = f"gpu:{rank}"
            if storage.capacities.get(device) != memory.npu_mem:
                raise StateConflict(f"The shared {device} capacity must match the generation cluster")
            if view not in storage.views:
                raise StateConflict(f"Generation needs a physical {view} view")
            weight = storage.allocations[storage.views[view]]
            if weight.device != device or weight.size_bytes != memory.weight:
                raise StateConflict(f"{view} must match the vendor weight placement and bytes")
        if self.managed_residency:
            for rank, view in zip(self.ranks, self.kv_views):
                if view not in storage.views:
                    raise StateConflict(f"Managed generation needs a persistent {view}")
                allocation = storage.allocations[storage.views[view]]
                if allocation.device != f"gpu:{rank}" or allocation.size_bytes != self.kv_pool_bytes:
                    raise StateConflict("Managed KV reservation must match the fixed vendor pool")
        self.storage = storage

    @contextmanager
    def _vendor_context(self):
        # The vendor frontend uses paths relative to astra-sim. Calls are serial.
        previous = Path.cwd()
        overrides = {"LLMSERVINGSIM_PROFILE_ROOT": self.profile_root,
                     "LLMSERVINGSIM_MODEL_CONFIG_ROOT": self.model_config_root}
        environment = {name: os.environ.get(name) for name in overrides}
        for name, value in overrides.items():
            if value is not None:
                os.environ[name] = str(value)
        sys.path.insert(0, str(self.repository))
        try:
            os.chdir(self.repository / "astra-sim")
            yield
        finally:
            os.chdir(previous)
            sys.path.pop(0)
            for name, value in environment.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def prepare(self, command, outcomes, samples):
        if command.role != "generate" or tuple(p.request.sample_id for p in outcomes) != command.sample_ids:
            raise StateConflict("Generation outcome membership/order does not match the command")
        if any(outcome.request.prompt_tokens < 2 for outcome in outcomes):
            raise Unsupported("The checked generation path requires at least two prompt tokens")
        if self.storage is None:
            raise StateConflict("Generation needs the shared capacity ledger before preparation")
        # Reserve the fixed pool once. Vendor pages subdivide it and are not
        # additional physical allocations in the outer capacity ledger.
        pool = tuple((f"kv_pool:{command.command_id}" + (f":r{rank}" if len(self.ranks) > 1 else ""),
                      f"gpu:{rank}", self.kv_pool_bytes) for rank in self.ranks)
        reads = self.weight_views
        required = tuple((view, f"gpu:{rank}") for rank, view in zip(self.ranks, self.weight_views))
        if self.managed_residency:
            pool = ()
            reads += self.kv_views
            required += tuple((view, f"gpu:{rank}") for rank, view in zip(self.ranks, self.kv_views))
        return (ExecutionPlan(command, (), pool, reads, (), f"LLMServingSim/{self.cost_provenance}",
                              required_devices=required),)

    def execute(self, plan, outcomes):
        if self.backend is None or not self.scheduler.is_request_empty():
            raise StateConflict("Generation requires an attached backend and a drained scheduler")
        if self.backend.capabilities.ranks != self.ranks:
            raise StateConflict("Generation TP ranks must match the attached backend")
        start_ns = self.backend.now_ns
        identifiers = {}
        with self._vendor_context():
            for outcome in outcomes:
                request_id = self._next_request
                self._next_request += 1
                identifiers[request_id] = outcome
                input_tokens = outcome.request.prompt_tokens
                self.scheduler.add_request([request_id, self.instance["model_name"], input_tokens,
                                            input_tokens + outcome.output_tokens, start_ns, 0])
            if start_ns == 0 and self.bootstrap is None:
                # Router.get_first_arrival_time clamps an arrival at zero to
                # one ns before the CLI submits its one-time startup event.
                trace = self.frontend.generate_event(1, inputs_root=str(self.output / "inputs"))
                self.frontend.generate_graph(None, None, len(self.ranks), event=True,
                                             inputs_root=str(self.output / "inputs"), trace=trace)
                prefix = Path(self.frontend.get_workload(None, None, event=True,
                                                        inputs_root=str(self.output / "inputs")))
                self.bootstrap = asdict(self.backend.execute_graph(f"{plan.command.command_id}:bootstrap", prefix))
            while not self.scheduler.is_request_empty():
                batch = self.scheduler.schedule(self.backend.now_ns, 0)
                if batch is None:
                    raise Unsupported("No runnable generation batch; idle-time and memory-pressure recovery need extension")
                c, inst = self.runtime, self.instance
                self.frontend._pad_dp_round({0: (batch, 0)}, {0: c})
                self.peak_npu_bytes = max(self.peak_npu_bytes, self.scheduler.memory.npu_used)
                batch_record = {
                    "command_id": plan.command.command_id, "batch_id": batch.batch_id,
                    "sample_ids": [identifiers[r.id].request.sample_id for r in batch.requests],
                    "scheduled_tokens": {identifiers[k].request.sample_id: n for k, n in batch.scheduled_tokens.items()},
                    "padded_forward_tokens": batch.total_len, "q_list": list(batch.q_list),
                    "kv_list": list(batch.k_list), "cudagraph_mode": batch.cudagraph_mode,
                    "npu_used_bytes_at_schedule": self.scheduler.memory.npu_used}
                trace = self.frontend.generate_trace(
                    batch, inst["hardware"], inst["tp_size"], 1, inst["local_ep"], inst["ep_total"],
                    max_num_batched_tokens=c["max_num_batched_tokens"], max_num_seqs=c["max_num_seqs"],
                    placement=self.cluster["placement"][0], block_mode_on=self.cluster["block_mode_on"][0],
                    fp=c["fp"], dtype=c["dtype"], kv_cache_dtype=c["kv_cache_dtype"],
                    tp_dim=inst["tp_dim"], ep_dim=inst["ep_dim"], enable_block_copy=c["enable_block_copy"],
                    inputs_root=str(self.output / "inputs"), cost_provider=self.cost_provider)
                self.frontend.generate_graph(batch, inst["hardware"], len(self.ranks),
                                             inputs_root=str(self.output / "inputs"), trace=trace)
                prefix = Path(self.frontend.get_workload(batch, inst["hardware"],
                                                        inputs_root=str(self.output / "inputs")))
                completion = self.backend.execute_graph(f"{plan.command.command_id}:batch{batch.batch_id}", prefix)
                # add_done expects local batch_id + 1, not ASTRA's global iteration.
                finished = []
                for rank, end_ns in sorted(completion.per_rank, key=lambda item: (item[1], item[0])):
                    prompt, generated, requests = self.scheduler.add_done(batch.batch_id + 1, rank, end_ns)
                    self.prompt_tokens += prompt
                    self.generated_tokens += generated
                    finished.extend(requests)
                batch_record.update(completion=asdict(completion), finished_sample_ids=[
                    identifiers[r.id].request.sample_id for r in finished])
                self.batches.append(batch_record)
                for request in finished:
                    outcome = identifiers[request.id]
                    if request.num_tokens_reached - request.original_input != outcome.output_tokens:
                        raise StateConflict("Vendor completion does not match the covered output length")
                    self.requests.append({"command_id": plan.command.command_id,
                                          "request": asdict(outcome.request),
                                          "input_tokens": request.original_input,
                                          "output_tokens": outcome.output_tokens,
                                          "end_ns": request.end_time, "latency_ns": request.latency,
                                          "ttft_ns": request.ttft, "tpot_ns": request.tpot})
        if self.scheduler.memory.npu_pool.used_blocks:
            raise StateConflict("Generation completed with live KV blocks despite prefix caching being disabled")
        return Completion(plan.execution_id, start_ns, self.backend.now_ns, completion.per_rank)

    def report(self):
        memory = self.scheduler.memory
        return {"model": self.instance["model_name"], "hardware": self.instance["hardware"],
                "ranks": self.ranks, "tensor_parallel_size": self.instance["tp_size"],
                "cost_provenance": self.cost_provenance,
                "cost_model": self.cost_provider.report() if self.cost_provider is not None else None,
                "validation_only": self.cost_provider is None and self.profile_root is None,
                "accuracy_validated": False,
                "session_bootstrap": self.bootstrap,
                "scheduler": {k: self.runtime[k] for k in (
                    "max_num_seqs", "max_num_batched_tokens", "block_size", "enable_chunked_prefill",
                    "enable_prefix_caching", "async_scheduling", "npu_memory_utilization")},
                "prompt_tokens": self.prompt_tokens, "generated_tokens": self.generated_tokens,
                "requests": self.requests, "batches": self.batches,
                "memory": {"capacity_owner": "PostSim.StorageLedger", "page_owner": "LLMServingSim.MemoryModel",
                           "byte_scope": "per TP rank; the shared ledger reserves weights and KV on every rank",
                           "joint_training_budget_connected": self.storage is not None,
                           "weight_bytes": memory.weight, "kv_capacity_blocks": memory.npu_pool.num_blocks,
                           "kv_pool_bytes": self.kv_pool_bytes,
                           "reservation_lifetime": ("persistent while awake; sleep releases, publication restores"
                                                    if self.managed_residency else
                                                    "generate command only; weights remain resident in this fixture"),
                           "bytes_per_block": memory.npu_pool.bytes_per_block,
                           "vendor_usage_kind": "weights plus used pool pages; do not add this to the shared reservation",
                           "peak_npu_bytes": self.peak_npu_bytes, "final_npu_bytes": memory.npu_used,
                           "final_kv_used_blocks": memory.npu_pool.used_blocks},
                "num_preemptions": self.scheduler.num_preemptions,
                "recompute_tokens": self.scheduler.recompute_tokens}
