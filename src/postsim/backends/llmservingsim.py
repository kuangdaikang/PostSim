"""Pinned LLMServingSim frontend, sharing the injected native backend clock."""
from contextlib import contextmanager
from dataclasses import asdict
import importlib
import json
import math
import os
import random
from pathlib import Path
import sys
from types import SimpleNamespace

from ..contracts import Completion, ExecutionPlan
from ..errors import CoverageMissing, StateConflict, Unsupported
from ..report import _add_work, _inference_node_counter, _work_record
from ..serving_communication import prepare_communication
from ..serving_pd import RequestHandoffs
from ..serving_vision import VisionRequests
from ..vision import vision_layout


@contextmanager
def serving_context(repository, model_config_root=None, profile_root=None):
    """Scope the pinned frontend's relative paths and model catalog."""
    previous = Path.cwd()
    overrides = {"LLMSERVINGSIM_PROFILE_ROOT": profile_root,
                 "LLMSERVINGSIM_MODEL_CONFIG_ROOT": model_config_root}
    environment = {name: os.environ.get(name) for name in overrides}
    sys.path.insert(0, str(repository))
    try:
        for name, value in overrides.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = str(value)
        os.chdir(repository / "astra-sim")
        yield
    finally:
        os.chdir(previous)
        sys.path.pop(0)
        for name, value in environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _add_host_services(prefix, ranks, graph_mode, delays, overlap_ns, work=None):
    """Put submissions on ASTRA's existing CPU slot, retaining GPU dependencies.

    The frontend supports one async batch of lookahead. ``overlap_ns`` is
    work already performed by that same submission thread while the previous
    GPU batch ran; only the unhidden service remains on this graph's clock.
    Collect work during this parse; without host presets, leave the graph untouched.
    """
    from chakra.schema.protobuf.et_def_pb2 import COMP_NODE, MEM_LOAD_NODE, MEM_STORE_NODE, GlobalMetadata, Node
    from chakra.src.third_party.utils.protolib import decodeMessage, encodeMessage

    records = []
    count_node = _inference_node_counter() if work is not None else None
    for rank in ranks:
        totals = work["by_rank"].setdefault(str(rank), _work_record()) if work is not None else None
        path = Path(f"{prefix}.{rank}.et")
        with path.open("rb") as stream:
            metadata = GlobalMetadata()
            decodeMessage(stream, metadata)
            nodes = []
            node = Node()
            while decodeMessage(stream, node):
                if count_node is not None:
                    count_node(totals, node)
                if delays is not None:
                    nodes.append(node)
                node = Node()
        if work is not None:
            work["rank_graphs"] += 1
        if delays is None:
            continue
        identifier = max(node.id for node in nodes) + 1
        output, host_tail, service_ns, submissions = [], None, 0, 0

        def host(name, duration):
            nonlocal identifier, host_tail, service_ns
            # Clip only CPU work already covered by the preceding GPU batch.
            remaining = max(service_ns + duration - overlap_ns, 0) - max(service_ns - overlap_ns, 0)
            service_ns += duration
            node = Node(id=identifier, name=name, type=COMP_NODE, duration_micros=remaining,
                        data_deps=[] if host_tail is None else [host_tail])
            node.attr.add(name="is_cpu_op", bool_val=True)
            node.attr.add(name="num_ops", int64_val=0)
            output.append(node)
            if work is not None:
                # Keep service work distinct from the lookahead-clipped duration.
                _add_work(totals, "host", duration)
            identifier += 1
            host_tail = node.id
            return node.id

        host("postsim/batch_prepare", delays["batch_prepare"])
        forward_submission = None
        head = False
        multimodal = any('_media_merge_' in node.name for node in nodes)
        for node in nodes:
            # vLLM captures model.forward; logits and sampling run outside it.
            head = head or any(name in node.name for name in ("_lm_head_", "_sampler_", "_last_token_pool_", "_pool_cast_", "_score_head_"))
            memory = node.type in (MEM_LOAD_NODE, MEM_STORE_NODE)
            external_vision = '_vision_' in node.name or '_media_merge_' in node.name or (multimodal and '_embedding_' in node.name)
            captured = bool(graph_mode) and not head and not memory and not external_vision
            attention = "_attention_" in node.name
            if graph_mode == 1 and attention:
                # PIECEWISE captures the stretches between attention calls.
                forward_submission = None
                captured = False
            if captured and forward_submission is not None:
                submission = forward_submission
            else:
                submissions += 1
                submission = host(f"postsim/submit/{submissions}", delays["submit"])
                if captured:
                    forward_submission = submission
            node.data_deps.append(submission)
            output.append(node)
        with path.open("wb") as stream:
            encodeMessage(stream, metadata)
            for node in output:
                encodeMessage(stream, node)
        records.append({"rank": rank, "submit_calls": submissions, "service_ns": service_ns,
                        "overlapped_ns": min(service_ns, overlap_ns)})
    return records


class LLMServingSimInference:
    def __init__(self, repository: Path, config: dict, output: Path, *, cost_provider=None, host_delays_ns=None):
        self.repository = repository.resolve()
        self.cost_provider = cost_provider
        self.host_delays_ns = host_delays_ns
        if host_delays_ns is not None and any(
                type(host_delays_ns[key]) is not int or host_delays_ns[key] < 0
                for key in ("batch_prepare", "submit")):
            raise ValueError("Generation host service presets must be nonnegative integer ns")
        self.profile_root = Path(config["profile_root"]).resolve() if config.get("profile_root") else None
        self.model_config_root = Path(config["model_config_root"]).resolve() if config.get("model_config_root") else None
        self.cost_provenance = (cost_provider.source if cost_provider is not None else
                                str(self.profile_root) if self.profile_root else "bundled_vendor_profile")
        self.output = output.resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.backend = None
        self.media_inputs = None
        self.storage = None
        self.batches = []
        self.work = {"status": "available", "rank_graphs": 0, "by_rank": {}}
        self.requests = []
        self.bootstrap = None
        self.prompt_tokens = self.generated_tokens = 0
        self.active_round_id = None
        self.round_peak_bytes = {}
        self._next_request = 0
        self.managed_residency = config.get("managed_residency", False)
        self.moe = config.get("moe")
        self.vision_config = config.get("vision_config")
        self.vision = {}
        self.static_buffer_bytes_by_instance, self.vision_weight_bytes_by_instance = {}, {}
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
            cluster, self.communication = prepare_communication(json.loads(cluster_path.read_text()),
                profile=getattr(cost_provider, "communication_profile", None),
                source=getattr(cost_provider, "communication_source", None))
            cluster_path = self.output / "resolved_cluster.json"
            cluster_path.write_text(json.dumps(cluster, indent=2) + "\n")
            self.cluster = self.frontend.build_cluster_config(
                str(self.repository / "astra-sim"), str(cluster_path), inputs_root=str(self.output / "inputs"))
            if (self.cluster["num_nodes"] != 1 or self.cluster["cxl_mem_size"]
                    or self.cluster["power_modeling"] or any(p is not None for p in self.cluster["pim_models"])):
                raise Unsupported("Generation requires one logical cluster container without offloading or PIM")
            self.instances = self.cluster["instances"]
            architecture = self.frontend.get_config(self.instances[0]["model_name"])
            self.mode = architecture.get("postsim_task", "generate")
            if self.mode not in ("generate", "classify") or config.get("task", self.mode) != self.mode:
                raise Unsupported("Inference task must match the model's generate/classify declaration")
            self.role = "score" if self.mode == "classify" else "generate"
            self.view_prefix = "reward" if self.mode == "classify" else "rollout"
            if len({(inst["model_name"], inst["hardware"]) for inst in self.instances}) != 1:
                raise Unsupported("Generation replicas must share model and hardware")
            stages = {inst["pd_type"] for inst in self.instances}
            self.disaggregated = stages == {"prefill", "decode"}
            if stages != {None} and not self.disaggregated:
                raise Unsupported("Generation needs colocated replicas or both P and D pools")
            if self.disaggregated and (self.mode != "generate" or any(inst.get("pd_handoff") != "request" for inst in self.instances)):
                raise Unsupported("PD requires request handoff for generation")
            self.ranks = tuple(range(self.cluster["total_npu"]))
            self.instance_ranks = {inst["instance_id"]: tuple(inst.get("ranks", range(
                self.cluster["inst2npu_mapping"][inst["instance_id"]],
                self.cluster["inst2npu_mapping"][inst["instance_id"]] + inst["num_npus"]))) for inst in self.instances}
            self.rank_instance = {rank: index for index, ranks in self.instance_ranks.items() for rank in ranks}
            self.scheduler_rank = {rank: self.cluster["inst2npu_mapping"][index] + offset
                for index, ranks in self.instance_ranks.items() for offset, rank in enumerate(ranks)}
            groups = {}
            for inst in self.instances:
                # Dense DP runners execute independently; only MoE peers share token waves.
                key = (("engine", inst["dp_group"]) if inst["dp_group"] is not None
                       and self.frontend.num_experts(architecture) else ("replica", inst["instance_id"]))
                groups.setdefault(key, []).append(inst["instance_id"])
            self.group_members = {index: tuple(members) for members in groups.values() for index in members}
            self.rank_members = {index: frozenset(ranks) for index, ranks in self.instance_ranks.items()}
            self.rank_set = frozenset(self.ranks)
            self.engine_dp_size = None if self.disaggregated else config.get("serving_data_parallel_size", 1)
            if not self.disaggregated and len(self.instances) % self.engine_dp_size:
                raise Unsupported("Generation pool must contain complete vLLM engine DP replicas")
            if self.disaggregated:
                engines = {}
                for inst in self.instances:
                    engines.setdefault(inst["replica_group"], []).append(inst["instance_id"])
                self.replica_groups = tuple(tuple(members) for members in engines.values())
            else:
                self.replica_groups = tuple(tuple(range(start, start + self.engine_dp_size))
                    for start in range(0, len(self.instances), self.engine_dp_size))
            self.prefill_groups = tuple(group for group in self.replica_groups
                if self.instances[group[0]]["pd_type"] in (None, "prefill"))
            self.decode_groups = tuple(group for group in self.replica_groups
                if self.instances[group[0]]["pd_type"] == "decode")
            self.communication_groups = {}
            if self.disaggregated:
                for inst in self.instances:
                    index = inst["instance_id"]
                    self.communication_groups[inst["tp_dim"]] = self.instance_ranks[index]
                    if inst["ep_dim"] != inst["tp_dim"]:
                        self.communication_groups[inst["ep_dim"]] = tuple(
                            rank for peer in self.group_members[index] for rank in self.instance_ranks[peer])
            self.runtimes = self.frontend._build_instance_runtime_configs(
                self.instances, args, {"float16": 16, "bfloat16": 16, "float32": 32, "fp8": 8})
            self.schedulers = {}
            if self.vision_config is not None:
                if not hasattr(cost_provider, "costs"):
                    raise CoverageMissing("Vision generation requires the common operator cost database")
            for inst in self.instances:
                index = inst["instance_id"]
                if inst["pp_size"] != 1:
                    raise Unsupported("Generation supports DP/TP/EP, not PP")
                architecture = self.frontend.get_config(inst["model_name"])
                if self.frontend.num_experts(architecture):
                    if (architecture["model_type"] != "qwen3_moe" or self.moe != {
                            "routing_policy": "BALANCED", "backend": "triton", "dispatcher": "allgather_reducescatter"}
                            or (inst["ep_total"] > 1 and (inst["local_ep"] != inst["tp_size"]
                                or inst["ep_total"] != inst["tp_size"] * len(self.group_members[index])))):
                        raise Unsupported("Qwen3-MoE requires balanced BF16 Triton modular TP or full TP*DP EP")
                c = self.runtimes[index]
                vision_bytes = static_bytes = 0
                if self.vision_config is not None:
                    layout = vision_layout(self.vision_config, inst['tp_size'])
                    vision_bytes = layout['parameter_bytes']
                    static_bytes = (layout['static_bytes'] - vision_bytes
                        + len(self.vision_config['deepstack_visual_indexes']) * c['max_num_batched_tokens']
                        * self.vision_config['out_hidden_size'] * 2)
                self.vision_weight_bytes_by_instance[index] = vision_bytes
                self.static_buffer_bytes_by_instance[index] = static_bytes
                if any(c[key] for key in ("enable_prefix_caching", "enable_local_offloading", "enable_attn_offloading",
                                          "enable_sub_batch_interleaving", "num_speculative_tokens")):
                    raise Unsupported("Prefix caching, speculative decoding and offloading are not modeled")
                self.schedulers[index] = self.frontend.Scheduler(
                    inst["model_name"], 0, index, c["max_num_seqs"], c["max_num_batched_tokens"],
                    inst["num_npus"], inst["tp_size"], 1, inst["npu_mem"]["mem_size"], self.cluster["cpu_mem_size"][0],
                    self.cluster["inst2npu_mapping"][index], inst["pd_type"], c["fp"], c["block_size"], 0, False, False, None, None,
                    enable_chunked_prefill=c["enable_chunked_prefill"],
                    long_prefill_token_threshold=c["long_prefill_token_threshold"], kv_cache_dtype=c["kv_cache_dtype"],
                    ep_size=inst["ep_total"],
                    npu_memory_utilization=c["npu_memory_utilization"], reserve_full_isl=c["reserve_full_isl"],
                    async_scheduling=c["async_scheduling"], additional_weight_bytes=vision_bytes,
                    static_buffer_bytes=static_bytes, pd_handoff="request" if self.disaggregated else None)
                if self.disaggregated and architecture.get("num_key_value_heads", architecture["num_attention_heads"]) % inst["tp_size"]:
                    raise Unsupported("PD KV handoff requires TP to divide KV heads without replication")
                if self.vision_config is not None:
                    self.vision[index] = VisionRequests(self, index, cost_provider.costs, self.vision_config,
                                                       config.get('vision_encoder_budget'))
                    self.schedulers[index].encoder_admission = self.vision[index]
        layouts = {(int(scheduler.memory.weight), int(scheduler.memory.npu_mem),
                    scheduler.memory.npu_pool.num_blocks * scheduler.memory.npu_pool.bytes_per_block)
                   for scheduler in self.schedulers.values()}
        if len(layouts) != 1 and not self.disaggregated:
            raise Unsupported("The colocated generation path requires equal replica weight, capacity and KV budgets")
        if len({size[1] for size in layouts}) != 1:
            raise Unsupported("Generation devices must have the same physical memory capacity")
        self.capacity_bytes = next(iter(layouts))[1]
        self.weight_bytes_by_rank = {rank: int(self.schedulers[index].memory.weight)
            for index, ranks in self.instance_ranks.items() for rank in ranks}
        self.kv_pool_bytes_by_rank = {rank: self.schedulers[index].memory.npu_pool.num_blocks
            * self.schedulers[index].memory.npu_pool.bytes_per_block
            for index, ranks in self.instance_ranks.items() for rank in ranks}
        self.static_buffer_bytes_by_rank = {rank: self.static_buffer_bytes_by_instance[index]
            for index, ranks in self.instance_ranks.items() for rank in ranks}
        static_sizes = set(self.static_buffer_bytes_by_rank.values())
        self.static_buffer_bytes = next(iter(static_sizes)) if len(static_sizes) == 1 else None
        self.weight_bytes = next(iter(layouts))[0] if len(layouts) == 1 else None
        self.kv_pool_bytes = next(iter(layouts))[2] if len(layouts) == 1 else None
        self.handoffs = RequestHandoffs(self) if self.disaggregated else None
        self.weight_views = (("rollout_weights",) if self.mode == "generate" and len(self.ranks) == 1 else
                             tuple(f"{self.view_prefix}_weights:r{rank}" for rank in self.ranks))
        self.kv_views = tuple(f"{self.view_prefix}_kv:r{rank}" for rank in self.ranks)
        self.static_views = tuple(f"{self.view_prefix}_static:r{rank}" for rank in self.ranks) if any(self.static_buffer_bytes_by_rank.values()) else ()
        self.peak_npu_bytes = {index: scheduler.memory.npu_used for index, scheduler in self.schedulers.items()}
        self.peak_kv_used_blocks = {index: 0 for index in self.schedulers}
        self.routing_seed = config["routing_seed"]
        self.routing_rng = random.Random(self.routing_seed)
        self.configs = {name: Path(self.cluster[f"{name}_config_path"]) for name in ("system", "network", "memory")}
        if "endpoint_delay_ns" in config:
            delay = config["endpoint_delay_ns"]
            if type(delay) is not int or delay < 0:
                raise ValueError("endpoint_delay_ns must be a nonnegative integer")
            system = json.loads(self.configs["system"].read_text())
            system["endpoint-delay"] = delay
            self.configs["system"].write_text(json.dumps(system, indent=2) + "\n")

    def attach_storage(self, storage):
        for rank in self.ranks:
            if storage.capacities.get(f"gpu:{rank}") != self.capacity_bytes:
                raise StateConflict(f"The shared gpu:{rank} capacity must match the inference cluster")
        self.storage = storage
        if self.mode == "generate":
            self._validate_residency()

    def _validate_residency(self):
        storage = self.storage
        for rank, view in zip(self.ranks, self.weight_views):
            device = f"gpu:{rank}"
            if view not in storage.views:
                raise StateConflict(f"Inference needs a physical {view} view")
            weight = storage.allocations[storage.views[view]]
            if weight.device != device or weight.size_bytes != self.weight_bytes_by_rank[rank]:
                raise StateConflict(f"{view} must match the vendor weight placement and bytes")
        if self.managed_residency:
            for rank, view in zip(self.ranks, self.kv_views):
                if view not in storage.views:
                    raise StateConflict(f"Managed generation needs a persistent {view}")
                allocation = storage.allocations[storage.views[view]]
                if allocation.device != f"gpu:{rank}" or allocation.size_bytes != self.kv_pool_bytes_by_rank[rank]:
                    raise StateConflict("Managed KV reservation must match the fixed vendor pool")
        for rank, view in zip(self.ranks, self.static_views):
            if view not in storage.views:
                raise StateConflict(f"Inference needs its static model buffer {view}")
            allocation = storage.allocations[storage.views[view]]
            if allocation.device != f"gpu:{rank}" or allocation.size_bytes != self.static_buffer_bytes_by_rank[rank]:
                raise StateConflict("Static model buffers must match the vendor placement and bytes")

    def _record_peak(self):
        if self.storage is None or self.active_round_id is None:
            return
        peaks = self.round_peak_bytes.setdefault(self.active_round_id, {})
        for device in self.storage.capacities:
            peaks[device] = max(peaks.get(device, 0), self.storage.used(device))

    def _vendor_context(self):
        return serving_context(self.repository, self.model_config_root, self.profile_root)

    def prepare(self, command, outcomes, samples):
        if command.role != self.role or tuple(p.request.sample_id for p in outcomes) != command.sample_ids:
            raise StateConflict("Inference task or input membership/order does not match the command")
        if self.mode == "classify" and any(outcome.output_tokens != 0 for outcome in outcomes):
            raise StateConflict("Classification inputs describe complete sequences and require zero generated tokens")
        minimum = 2 if self.mode == "generate" else 1
        if any(outcome.request.prompt_tokens < minimum for outcome in outcomes):
            raise Unsupported(f"{self.mode} inputs require at least {minimum} tokens")
        if self.storage is None:
            raise StateConflict("Inference needs the shared capacity ledger before preparation")
        self._validate_residency()
        # Reserve the fixed pool once. Vendor pages subdivide it and are not
        # additional physical allocations in the outer capacity ledger.
        pool = tuple((f"{self.view_prefix}_kv_pool:{command.command_id}" + (f":r{rank}" if len(self.ranks) > 1 else ""),
                      f"gpu:{rank}", self.kv_pool_bytes_by_rank[rank]) for rank in self.ranks)
        reads = self.weight_views
        required = tuple((view, f"gpu:{rank}") for rank, view in zip(self.ranks, self.weight_views))
        reads += self.static_views
        required += tuple((view, f"gpu:{rank}") for rank, view in zip(self.ranks, self.static_views))
        if self.managed_residency:
            pool = ()
            reads += self.kv_views
            required += tuple((view, f"gpu:{rank}") for rank, view in zip(self.ranks, self.kv_views))
        return (ExecutionPlan(command, (), pool, reads, (), f"LLMServingSim/{self.cost_provenance}",
                              required_devices=required),)

    def execute(self, plan, outcomes):
        if self.backend is None or any(not scheduler.is_request_empty() for scheduler in self.schedulers.values()):
            raise StateConflict("Generation requires an attached backend and drained schedulers")
        if self.backend.event_backend.capabilities.ranks != self.ranks:
            raise StateConflict("Generation ranks must match the attached serving backend")
        start_ns = self.backend.now_ns
        self.active_round_id = plan.command.round_id
        self.active_command_id = plan.command.command_id
        self._record_peak()
        identifiers, running, active, routed = {}, {}, {}, {}
        inflight_requests = {index: 0 for index in self.schedulers}
        drained, observed = set(), set()
        try:
            with self._vendor_context():
                for outcome in outcomes:
                    request_id = self._next_request
                    self._next_request += 1
                    identifiers[request_id] = outcome
                    # verl GlobalRequestLoadBalancer.acquire_server: least in-flight,
                    # random ties. Every input here is one independent request; no
                    # multi-turn sticky session or speculative future route is used.
                    server_load = {members: sum(inflight_requests[i] for i in members) for members in self.prefill_groups}
                    least = min(server_load.values())
                    available = [g for g, count in server_load.items() if count == least]
                    members = available[0] if self.mode == "classify" else self.routing_rng.choice(available)
                    # All requests arrive at this sync boundary. vLLM's internal
                    # DPLB therefore sees waiting-only queues: 4*waiting+running,
                    # with the first local engine winning equal scores.
                    index = min(members, key=lambda i: (inflight_requests[i], i))
                    if self.disaggregated and math.ceil(outcome.request.prompt_tokens /
                            self.schedulers[index].kv.block_size) > self.schedulers[index].memory.npu_pool.num_blocks:
                        raise Unsupported("A PD prompt cannot complete within the prefill KV pool")
                    inflight_requests[index] += 1
                    routed.setdefault(index, []).append(outcome)
                    if self.vision:
                        self.vision[index].register(request_id,outcome.request.media)
                    elif outcome.request.media:
                        raise Unsupported("Media workload requires a configured frozen vision frontend")
                    self.schedulers[index].add_request([request_id, self.instances[index]["model_name"],
                        outcome.request.prompt_tokens, outcome.request.prompt_tokens + outcome.output_tokens, start_ns, index])

                if self.vision:
                    if self.media_inputs is None:
                        raise CoverageMissing("Vision generation requires the shared media input transfer path")
                    self.media_inputs.prepare(plan.command, {index: tuple(batch) for index, batch in routed.items()})
                next_host_start = {index: self.backend.now_ns for index in self.schedulers}
                first = self.backend.event_backend.now_ns == 0 and self.bootstrap is None
                trace = self.frontend.generate_event(1 if first else 0, inputs_root=str(self.output / "inputs"))
                self.frontend.generate_graph(None, None, len(self.ranks), event=True,
                                             inputs_root=str(self.output / "inputs"), trace=trace)
                bootstrap = Path(self.frontend.get_workload(None, None, event=True, inputs_root=str(self.output / "inputs")))

                def wave_idle(index):
                    scheduler = self.schedulers[index]
                    return (not (scheduler.waiting or scheduler.running or scheduler.inflight)
                            if self.disaggregated else scheduler.is_request_empty())

                def ready(rank, iteration, current):
                    index = self.rank_instance[rank]
                    scheduler_rank = self.scheduler_rank[rank]
                    scheduler = self.schedulers[index]
                    observed.add(rank)
                    changed = False
                    if rank in running:
                        batch = running.pop(rank)
                        entry = active[index]
                        entry["ends"][rank] = current
                        if entry["ends"].keys() == self.rank_members[index]:
                            # A TP batch retires only after every rank, not merely
                            # the first/last rank checked by upstream PP logic.
                            finished = []
                            for member in self.instance_ranks[index]:
                                prompt, generated, completed = scheduler.add_done(batch.batch_id + 1, self.scheduler_rank[member], current)
                                self.prompt_tokens += prompt
                                self.generated_tokens += generated
                                finished.extend(completed)
                            record = entry["record"]
                            record.update(completion=asdict(Completion(
                                f"{plan.command.command_id}:instance{index}:batch{batch.batch_id}",
                                record["start_ns"], current, tuple(sorted(entry["ends"].items())))),
                                finished_sample_ids=[identifiers[r.id].request.sample_id for r in finished])
                            if self.disaggregated:
                                record["handoff_sample_ids"] = [identifiers[r.id].request.sample_id for r in finished
                                    if r.id in scheduler.pending_handoffs]
                                record["finished_sample_ids"] = [identifiers[r.id].request.sample_id for r in finished
                                    if r.id not in scheduler.pending_handoffs]
                            for request in finished:
                                if request.id in scheduler.pending_handoffs:
                                    self.handoffs.enqueue(request, index, current, identifiers, inflight_requests)
                                    continue
                                outcome = identifiers[request.id]
                                inflight_requests[index] -= 1  # verl release_server after completion.
                                if request.num_tokens_reached - request.original_input != outcome.output_tokens:
                                    raise StateConflict("Vendor completion differs from the supplied response length")
                                measured = {"command_id": plan.command.command_id, "instance_id": index,
                                    "request": asdict(outcome.request), "input_tokens": request.original_input,
                                    "end_ns": request.end_time, "latency_ns": request.latency}
                                if self.mode == "generate":
                                    measured.update(output_tokens=outcome.output_tokens, ttft_ns=request.ttft, tpot_ns=request.tpot)
                                self.requests.append(measured)
                            self._record_peak()
                            del active[index]
                            changed = True
                    if self.handoffs is not None:
                        self.handoffs.start_ready(current)
                    members = self.group_members[index]
                    group_empty = all(self.schedulers[i].is_request_empty() and i not in active for i in members)
                    if self.disaggregated:
                        # Empty decode replicas must remain available for future
                        # handoffs. No rank retires before the whole role drains.
                        group_empty = not active and all(s.is_request_empty() for s in self.schedulers.values())
                    if group_empty:
                        # Retirement already observed every TP rank. Re-polling an
                        # earlier peer solely to mark it done would add ASTRA's
                        # idle 1 ms quantum after all real work had finished.
                        drained.update(r for i in members for r in self.instance_ranks[i] if r in observed and r not in running)
                        if drained == self.rank_set:
                            return None
                        return "done"
                    existing = active.get(index)
                    if existing is not None and scheduler_rank in existing["batch"].fired and rank not in existing["ends"]:
                        if existing["prefix"] is not None:
                            running[rank] = existing["batch"]
                            return existing["prefix"]
                        batch = existing["batch"]
                    else:
                        batch = scheduler.schedule(current, scheduler_rank,
                            existing["batch"].batch_id if existing is not None else -1)
                    if (batch is None and existing is None and len(members) > 1 and wave_idle(index)
                            and any(i in active and active[i]["prefix"] is None for i in members)):
                        # Native vLLM engine DP participates in its peer's MoE
                        # wave even with no user request. The dummy has no KV or
                        # output request and is retired by the normal scheduler.
                        batch = self._dummy_batch(index, current)
                        batch.fired.append(scheduler_rank)
                    if batch is None:
                        if (rank == self.instance_ranks[index][0] and not scheduler.inflight
                                and not scheduler.is_request_empty()
                                and (not self.disaggregated or (not active and not any(
                                    s.pending_handoffs or s.receiving for s in self.schedulers.values())))):
                            raise Unsupported("No runnable generation batch under the current KV/token budget")
                        return "pass -1" if changed else "pass"
                    if index not in active:
                        active[index] = {"batch": batch, "prefix": None, "record": None, "ends": {}}
                    # Idle members can join this known wave immediately. Waiting
                    # for another host poll would add the backend's idle quantum
                    # even though no modeled work or arrival is outstanding.
                    for member in members:
                        if member not in active and wave_idle(member):
                            active[member] = {"batch": self._dummy_batch(member, current),
                                "prefix": None, "record": None, "ends": {}}
                    if all(i in active and active[i]["prefix"] is None for i in members):
                        if self.disaggregated and self.vision:
                            media_ready = [self.media_inputs.ensure_batch(plan.command, i, active[i]["batch"], identifiers)
                                for i in members]
                            if not all(media_ready):
                                return "pass -1" if changed else "pass"
                        round_batches = {i: (active[i]["batch"], 0) for i in members}
                        _, total, minimum = self.frontend._pad_dp_round(round_batches, self.runtimes)
                        workload_name = (f"{self.instances[index]['hardware']}/{self.instances[index]['model_name']}/"
                                         f"dp_{members[0]}_batch{active[members[0]]['batch'].batch_id}") if len(members) > 1 else None
                        dp_tokens = tuple(active[j]["batch"].total_len for j in members) if len(members) > 1 else ()
                        for dp_rank, i in enumerate(members):
                            prefix, record = self._make_batch_graph(plan, active[i]["batch"], i, current,
                                next_host_start, identifiers, workload_name=workload_name,
                                dp_rank=dp_rank, dp_tokens=dp_tokens, dp_total=total, dp_minimum=minimum)
                            active[i].update(prefix=prefix, record=record)
                    if active[index]["prefix"] is None:
                        return "pass -1"
                    running[rank] = batch
                    return active[index]["prefix"]

                completion = self.backend.execute_stream(plan.execution_id, bootstrap, ready,
                    rank_groups=tuple(self.instance_ranks.values()))
                if first:
                    self.bootstrap = {"duration_ns": 1, "scope": "Native session startup event on every rank"}
        finally:
            if self.media_inputs is not None:
                self.media_inputs.finish()
            self._record_peak()
            self.active_round_id = None
        if any(s.memory.npu_pool.used_blocks for s in self.schedulers.values()):
            raise StateConflict("Generation completed with live KV blocks despite disabled prefix caching")
        for vision in self.vision.values():
            vision.media.clear()
        return Completion(completion.command_id, start_ns, completion.end_ns, completion.per_rank)

    def _dummy_batch(self, index, current):
        scheduler = self.schedulers[index]
        query = self.runtimes[index]["cudagraph"].query_length
        batch = self.frontend.Batch(scheduler.get_batch_id(), self.instances[index]["model_name"],
            query, 1, [query], [], 0, 1, [], [], [1], current, 0, decode_q_len=query)
        batch.scheduled_tokens = {}
        scheduler.inflight.append(batch)
        return batch

    def _make_batch_graph(self, plan, batch, index, current, next_host_start, identifiers, *,
                          workload_name=None, dp_rank=0, dp_tokens=(), dp_total=0, dp_minimum=0):
        inst, c = self.instances[index], self.runtimes[index]
        if self.vision:
            for item in batch.vision_metadata['new_media']:
                item['sample_id'] = identifiers[item['request_id']].request.sample_id
            self.vision[index].start(batch, current, plan.command.command_id)
        if self.disaggregated:
            # Named communicators carry group membership. Each instance can
            # therefore own a separate graph directory, including arbitrary
            # physical rank mappings without file-name collisions.
            workload_name = None
        self._record_peak()
        batch.workload_name = workload_name
        scheduler = self.schedulers[index]
        self.peak_npu_bytes[index] = max(self.peak_npu_bytes[index], scheduler.memory.npu_used)
        self.peak_kv_used_blocks[index] = max(self.peak_kv_used_blocks[index], scheduler.memory.npu_pool.used_blocks)
        record = {"command_id": plan.command.command_id, "instance_id": index, "batch_id": batch.batch_id,
            "start_ns": current, "sample_ids": [identifiers[r.id].request.sample_id for r in batch.requests],
            "scheduled_tokens": {identifiers[k].request.sample_id: n for k,n in batch.scheduled_tokens.items()},
            "padded_forward_tokens": batch.total_len, "q_list": list(batch.q_list), "kv_list": list(batch.k_list),
            "cudagraph_mode": batch.cudagraph_mode, "npu_used_bytes_at_schedule": scheduler.memory.npu_used,
            "engine_dp_tokens": dp_tokens, "dummy": not bool(batch.requests)}
        if self.vision:
            record['vision'] = batch.vision_metadata
        trace = self.frontend.generate_trace(batch, inst["hardware"], inst["tp_size"], 1,
            inst["local_ep"], inst["ep_total"], node_id=0, instance_id=index,
            max_num_batched_tokens=c["max_num_batched_tokens"], max_num_seqs=c["max_num_seqs"],
            placement=self.cluster["placement"][index], block_mode_on=self.cluster["block_mode_on"][index],
            fp=c["fp"], dtype=c["dtype"], kv_cache_dtype=c["kv_cache_dtype"],
            tp_dim=inst["tp_dim"], ep_dim=inst["ep_dim"], enable_block_copy=c["enable_block_copy"],
            expert_routing_policy=self.moe["routing_policy"] if self.moe else "BALANCED",
            dp_rank=dp_rank, dp_token_counts=dp_tokens, dp_sum_total_len=dp_total if dp_tokens else 0,
            dp_min_total_len=dp_minimum if dp_tokens else 0,
            inputs_root=str(self.output / "inputs"), cost_provider=self.cost_provider)
        self.frontend.generate_graph(batch, inst["hardware"], inst["num_npus"], 0, index,
            self.cluster["inst2npu_mapping"][index], workload_name=workload_name, inputs_root=str(self.output / "inputs"), trace=trace)
        prefix = Path(self.frontend.get_workload(batch, inst["hardware"], index,
            workload_name=workload_name, inputs_root=str(self.output / "inputs")))
        if self.disaggregated:
            paths = []
            for rank in self.instance_ranks[index]:
                path = Path(f"{prefix}.{self.scheduler_rank[rank]}.et")
                temporary = path.with_suffix(".moving")
                path.rename(temporary)
                paths.append((temporary, Path(f"{prefix}.{rank}.et")))
            for temporary, path in paths:
                temporary.rename(path)
            record["pd_stage"] = inst["pd_type"]
        host_start = next_host_start[index] if c["async_scheduling"] else current
        hosts = _add_host_services(prefix, self.instance_ranks[index], batch.cudagraph_mode,
                                  self.host_delays_ns, max(current-host_start,0), self.work)
        if self.host_delays_ns is not None:
            next_host_start[index] = max(current,host_start+max(r["service_ns"] for r in hosts))
            record["host_services"] = hosts
        self.batches.append(record)
        return prefix, record

    def report(self):
        memories = []
        for index, scheduler in self.schedulers.items():
            memory, pool = scheduler.memory, scheduler.memory.npu_pool
            memories.append({"instance_id": index, "ranks": self.instance_ranks[index],
                "weight_bytes": memory.weight, "capacity_bytes": memory.npu_mem,
                "vision_weight_bytes": self.vision_weight_bytes_by_instance[index],
                "static_buffer_bytes": self.static_buffer_bytes_by_instance[index],
                "kv_capacity_blocks": pool.num_blocks, "kv_pool_bytes": pool.num_blocks*pool.bytes_per_block,
                "bytes_per_block": pool.bytes_per_block, "peak_npu_bytes": self.peak_npu_bytes[index],
                "peak_kv_used_blocks": self.peak_kv_used_blocks[index],
                "final_npu_bytes": memory.npu_used, "final_kv_used_blocks": pool.used_blocks})
            if self.disaggregated:
                memories[-1].update(pd_stage=self.instances[index]["pd_type"],
                    tensor_parallel_size=self.instances[index]["tp_size"],
                    expert_parallel_size=self.instances[index]["ep_total"])
        return {"task": self.mode, "role": self.role,
            "model": self.instances[0]["model_name"], "hardware": self.instances[0]["hardware"],
            "ranks": self.ranks, "tensor_parallel_size": None if self.disaggregated else self.instances[0]["tp_size"],
            "data_parallel_size": len(self.instances), "cost_provenance": self.cost_provenance,
            "engine_data_parallel_size": self.engine_dp_size,
            "rollout_replicas": self.replica_groups,
            "expert_parallel_size": None if self.disaggregated else self.instances[0]["ep_total"],
            **({"deployment": "pd", "kv_handoff": self.handoffs.report(),
                "pool_work": {stage: {str(rank): self.work["by_rank"].get(str(rank), _work_record())
                    for inst in self.instances if inst["pd_type"] == stage
                    for rank in self.instance_ranks[inst["instance_id"]]} for stage in ("prefill", "decode")}}
               if self.disaggregated else {}),
            "moe": self.moe,
            "communication": self.communication,
            "vision": [self.vision[index].report() for index in self.vision],
            "media_input": self.media_inputs.report() if self.media_inputs is not None else None,
            "cost_model": self.cost_provider.report() if self.cost_provider is not None else None,
            "validation_only": self.cost_provider is None and self.profile_root is None, "accuracy_validated": False,
            "routing": {"policy": "least_inflight_first_tie" if self.mode == "classify" else "verl_least_inflight_random_ties",
                        "seed": self.routing_seed if self.mode == "generate" else None,
                        "engine_dp_policy": "vllm_waiting_times_four_plus_running_first_tie",
                        "scope": "Reproducible simulated ties, not a replay of Ray request arrival order"},
            "host_service_presets_ns": self.host_delays_ns, "session_bootstrap": self.bootstrap,
            "scheduler": [{"instance_id": index, **{key: self.runtimes[index][key] for key in (
                "max_num_seqs", "max_num_batched_tokens", "block_size", "enable_chunked_prefill",
                "enable_prefix_caching", "async_scheduling", "npu_memory_utilization")}} for index in self.schedulers],
            "prompt_tokens": self.prompt_tokens, "generated_tokens": self.generated_tokens,
            "requests": self.requests, "batches": self.batches,
            "work": self.work,
            "round_peak_bytes": self.round_peak_bytes,
            "memory": {"capacity_owner": "PostSim.StorageLedger", "page_owner": "LLMServingSim.MemoryModel",
                "byte_scope": "Per replica TP rank; the ledger reserves weights/KV on every rank",
                "joint_training_budget_connected": self.storage is not None, "instances": memories,
                "reservation_lifetime": "persistent while awake" if self.managed_residency else f"{self.role} command"},
            "num_preemptions": sum(s.num_preemptions for s in self.schedulers.values()),
            "recompute_tokens": sum(s.recompute_tokens for s in self.schedulers.values())}
