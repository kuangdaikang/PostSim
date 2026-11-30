"""Colocated FSDP2 -> vLLM publication and coarse level-2 sleep residency."""
import math

from .contracts import ExecutionPlan, NodeState, Operation
from .errors import CoverageMissing, Unsupported
from .training_state import FSDP2StorageLayout
from .serving_deployment import publication_target


class TransitionCosts:
    """Coarse management-node service times, separate from GPU work.

    None is the explicit zero-cost ablation used by structural fixtures. A
    supplied mapping must cover every boundary; missing entries never mean zero.
    """
    phases = ("sleep", "actor_cache_release", "wake_weights", "wake_kv",
              "publication_bucket_prepare", "publication_ipc_dispatch", "publication_cleanup")

    def __init__(self, durations=None, provenance="transition costs omitted"):
        self.durations = dict.fromkeys(self.phases, 0) if durations is None else dict(durations)
        for phase in self.phases:
            if phase not in self.durations:
                raise CoverageMissing(f"Missing transition cost: {phase}")
            if type(self.durations[phase]) is not int or self.durations[phase] < 0:
                raise ValueError("Transition costs must be nonnegative integer nanoseconds")
        self.provenance = provenance

    def __getitem__(self, phase):
        return self.durations[phase]


class RolloutResidency:
    def __init__(self, ranks, weight_bytes, kv_pool_bytes, static_buffer_bytes=0):
        self.ranks = tuple(ranks)
        self.weight_bytes, self.kv_pool_bytes = weight_bytes, kv_pool_bytes
        if self.ranks != tuple(range(len(self.ranks))) or not self.ranks:
            raise ValueError("Rollout residency needs contiguous GPU ranks")
        self.weight_bytes_by_rank = self._sizes(weight_bytes)
        self.kv_pool_bytes_by_rank = self._sizes(kv_pool_bytes)
        self.static_buffer_bytes_by_rank = self._sizes(static_buffer_bytes, minimum=0)
        self.weight_views = (("rollout_weights",) if len(self.ranks) == 1 else
                             tuple(f"rollout_weights:r{r}" for r in self.ranks))
        self.kv_views = tuple(f"rollout_kv:r{r}" for r in self.ranks)
        self.static_views = tuple(f"rollout_static:r{r}" for r in self.ranks) if any(self.static_buffer_bytes_by_rank.values()) else ()

    def _sizes(self, value, minimum=1):
        sizes = value if isinstance(value, dict) else dict.fromkeys(self.ranks, value)
        if set(sizes) != set(self.ranks) or any(type(n) is not int or n < minimum for n in sizes.values()):
            raise ValueError("Residency sizes must cover all ranks with valid byte counts")
        return dict(sizes)

    def wake_state(self, rank, owner, *, weights=False, kv=False):
        memory, bindings = [], []
        entries = [(weights, self.weight_views[rank], self.weight_bytes_by_rank[rank]),
                   (kv, self.kv_views[rank], self.kv_pool_bytes_by_rank[rank])]
        if self.static_views:
            entries.append((weights, self.static_views[rank], self.static_buffer_bytes_by_rank[rank]))
        for enabled, view, size in entries:
            if enabled:
                allocation = f"{owner}:{view}"
                memory.append((allocation, f"gpu:{rank}", size))
                bindings.append((view, allocation))
        return NodeState(memory=tuple(memory), completed_bindings=tuple(bindings))

    def initial_allocations(self):
        return tuple({"id": view, "device": f"gpu:{rank}", "bytes": size, "views": [view]}
                     for rank in self.ranks for view, size in (
                         (self.weight_views[rank], self.weight_bytes_by_rank[rank]),
                         (self.kv_views[rank], self.kv_pool_bytes_by_rank[rank]),
                         *(((self.static_views[rank], self.static_buffer_bytes_by_rank[rank]),) if self.static_views else ())))


class RolloutSleepModel:
    """Release weights/KV only after the aggregated sleep barrier completes."""
    def __init__(self, residency, transition_costs=None):
        self.residency = residency
        self.transitions = transition_costs or TransitionCosts()

    def prepare(self, command, outcomes, samples):
        if command.role != "sleep":
            raise Unsupported("RolloutSleepModel implements level-2 sleep only")
        operations = []
        for rank in self.residency.ranks:
            views = (self.residency.weight_views[rank], self.residency.kv_views[rank],
                     *((self.residency.static_views[rank],) if self.residency.static_views else ()))
            state = NodeState(write_views=views, required_devices=tuple((v, f"gpu:{rank}") for v in views),
                              released_views=views)
            operations.append(Operation(f"{command.command_id}:r{rank}", "host", rank,
                                        self.transitions["sleep"], state=state))
        return (ExecutionPlan(command, tuple(operations), (), (), (), self.transitions.provenance),)


def qwen3_visual_tp_axis(name):
    """HF visual weights -> native vLLM/Bridge TP partition dimension.

    Packed QKV takes each Q/K/V head slice along dimension 0. This
    function describes the partition's shape, not a contiguous QKV copy.
    """
    if not name.startswith("model.visual."):
        raise Unsupported(f"Not a Qwen3-VL visual parameter: {name}")
    relative = name.removeprefix("model.visual.")
    if ".attn.qkv." in name or ".linear_fc1." in name:
        return 0
    if name.endswith((".attn.proj.weight", ".linear_fc2.weight")):
        return 1
    if (relative in ("patch_embed.proj.weight", "patch_embed.proj.bias", "pos_embed.weight")
            or any(f".{norm}." in name for norm in ("norm", "norm1", "norm2"))
            or name.endswith((".attn.proj.bias", ".linear_fc2.bias"))):
        return None
    raise Unsupported(f"No Qwen3-VL visual TP weight rule for {name}")


class Qwen3TPWeightLayout:
    """Dense decoder and frozen Qwen3-VL visual weight publication."""
    def __init__(self, source, tp):
        model = source["model"]
        if model.get("tie_word_embeddings", False):
            raise Unsupported("Tied embeddings require shared weight publication and storage rules")
        if (type(tp) is not int or tp < 1 or source["ranks"] % tp
                or model["attention_heads"] % tp or model["kv_heads"] % tp):
            raise Unsupported("Publication requires complete colocated TP replicas, without KV-head replication")
        self.tensors = {t["name"]: t | {"unit": u["name"]} for u in model["units"] for t in u["tensors"]}
        try:
            self.order = tuple(model["parameter_order"])
        except KeyError as exc:
            raise CoverageMissing("Regenerate fsdp2-source to obtain the actual state_dict parameter order") from exc
        if len(self.order) != len(self.tensors) or set(self.order) != self.tensors.keys():
            raise ValueError("Publication order must include every model parameter exactly once")
        padded_vocab = math.ceil(model["vocab_size"] / 64) * 64
        if padded_vocab % tp:
            raise Unsupported("Vocabulary padding must divide across TP ranks")
        self.target_numel, self.storage_numel = {}, {}
        vision = model.get("vision_config")
        if vision and vision["num_heads"] % tp:
            raise Unsupported("Visual attention heads must divide rollout TP")
        for name, tensor in self.tensors.items():
            count = math.prod(tensor["shape"])
            if name.startswith("model.visual."):
                if not vision:
                    raise CoverageMissing("Visual publication requires its actual model configuration")
                axis = qwen3_visual_tp_axis(name)
                if axis is not None and tensor["shape"][axis] % tp:
                    raise Unsupported(f"Visual parameter dimension must divide rollout TP: {name}")
                self.target_numel[name] = self.storage_numel[name] = count if axis is None else count // tp
            elif name in ("model.embed_tokens.weight", "lm_head.weight"):
                self.target_numel[name] = count // tp
                self.storage_numel[name] = padded_vocab * model["hidden_size"] // tp
            elif any(f".{part}.weight" in name for part in (
                    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
                self.target_numel[name] = self.storage_numel[name] = count // tp
            elif len(tensor["shape"]) == 1 and "norm" in name:
                self.target_numel[name] = self.storage_numel[name] = count
            else:
                raise Unsupported(f"No dense decoder TP weight rule for {name}")
        self.weight_bytes = sum(self.storage_numel.values()) * 2


class FSDP2PublicationModel:
    """Native FP32 AllGather, bucket packing and local IPC TP loading.

    Each rank serializes GPU publication work while CPU submissions can run ahead.
    The IPC receiver aliases the sender buffer on that GPU; loading casts
    the selected TP slice to BF16.
    Cache release, bucket/IPC management and wake use separate host costs at
    their actual transaction boundaries. A final native barrier precedes KV wake.
    """
    def __init__(self, source, costs, cost_provenance, *, residency, transition_costs=None,
                 operator_submit_ns=0):
        try:
            config = source["publication"]
        except KeyError as exc:
            raise CoverageMissing("Regenerate fsdp2-source to obtain the publication configuration") from exc
        if (config["backend"] != "naive" or not config["free_cache_engine"]
                or config["dtype"] != "bfloat16" or config["layered_summon"]
                or source["settings"]["parameter_offload"]):
            raise Unsupported("Publication currently models naive CUDA IPC, level-2 sleep and resident actor shards")
        layouts = {tp: Qwen3TPWeightLayout(source, tp) for tp in
                   {publication_target(source, rank)["tp"] for rank in residency.ranks}}
        self.target_layouts = {rank: layouts[publication_target(source, rank)["tp"]] for rank in residency.ranks}
        self.tp = self.target_layouts[0]
        if (tuple(range(source["ranks"])) != residency.ranks or any(
                layout.weight_bytes != residency.weight_bytes_by_rank[rank]
                for rank, layout in self.target_layouts.items())):
            raise ValueError("Rollout residency must match the same model and TP weight layout")
        self.source, self.costs, self.cost_provenance = source, costs, cost_provenance
        self.transitions = transition_costs or TransitionCosts()
        if type(operator_submit_ns) is not int or operator_submit_ns < 0:
            raise ValueError("Publication submission cost must be nonnegative integer nanoseconds")
        self.operator_submit_ns = operator_submit_ns
        self.layout, self.residency = FSDP2StorageLayout(source), residency
        self.bucket_bytes = config["bucket_bytes"]
        if type(self.bucket_bytes) is not int or self.bucket_bytes < 4:
            raise ValueError("Publication bucket must hold at least one FP32 value")

    def _cost(self, kernel, count):
        key = kernel, "fp32", (count,), ()
        try:
            value = self.costs[key]
        except KeyError as exc:
            raise CoverageMissing(f"No publication cost for {key}") from exc
        if type(value) is not int or value < 1:
            raise ValueError("Publication GPU costs must be positive integer nanoseconds")
        return value

    def prepare(self, command, outcomes, samples):
        if command.role != "publish":
            raise Unsupported("FSDP2PublicationModel implements weight publication only")
        operations = []
        for rank in self.residency.ranks:
            target = self.target_layouts[rank]
            prefix, device = f"{command.command_id}/r{rank}", f"gpu:{rank}"
            tail, host_tail, pending, offset, flush_index = None, None, [], 0, 0
            bucket, weight = prefix + ":bucket", self.residency.weight_views[rank]

            def node(name, duration=0, *, kind="compute", count=0, state=None):
                nonlocal tail, host_tail
                identifier = f"{prefix}/{name}"
                parents = tuple(dict.fromkeys(p for p in (tail, host_tail) if p))
                operations.append(Operation(identifier, kind, rank, duration, parents,
                                            communication_bytes=count, state=state))
                tail = identifier
                if kind == "host":
                    host_tail = identifier

            def submit(name, count=1):
                nonlocal host_tail
                identifier = f"{prefix}/{name}"
                operations.append(Operation(identifier, "host", rank, count * self.operator_submit_ns,
                                            (host_tail,) if host_tail else (), state=NodeState()))
                host_tail = identifier

            def load(names, view, *, release=False):
                nonlocal flush_index, host_tail
                count = sum(target.target_numel[name] for name in names)
                # Metadata/IPC setup follows ready packed weights; receiver GPU
                # loading and its completion wait remain in the existing chain.
                node(f"ipc_dispatch{flush_index}", self.transitions["publication_ipc_dispatch"], kind="host")
                # One receiver control submission per parameter; retain the
                # existing aggregate GPU copy instead of adding per-tensor kernels.
                submit(f"receiver_prepare{flush_index}", len(names))
                writes = (weight, view) if release else (weight,)
                reads = () if release else (view,)
                state = NodeState(read_views=reads, write_views=writes,
                                  required_devices=tuple((v, device) for v in (*reads, *writes)),
                                  released_views=(view,) if release else ())
                node(f"load{flush_index}", self._cost("vllm_ipc_load_fp32_bf16", count), state=state)
                # The sender's synchronous ACK wait prevents it from submitting
                # the next tensor until the receiver has consumed this payload.
                host_tail = tail
                flush_index += 1

            node("actor_cache_release", self.transitions["actor_cache_release"], kind="host")
            node("wake_weights", self.transitions["wake_weights"], kind="host",
                 state=self.residency.wake_state(rank, prefix, weights=True))
            if publication_target(self.source, rank)["tp_leader"]:
                node("start_receiver_rpc", self.transitions["publication_ipc_dispatch"], kind="host")
            node("allocate_bucket", self.transitions["publication_bucket_prepare"], kind="host",
                 state=NodeState(memory=((bucket, device, self.bucket_bytes),),
                                 completed_bindings=((bucket, bucket),)))
            for index, name in enumerate(target.order):
                tensor = target.tensors[name]
                count, full = math.prod(tensor["shape"]), f"{prefix}:full{index}"
                source_view = self.layout.view(rank, "parameter", name)
                # full_tensor() waits on CUDA streams, not the CPU. Only IPC
                # flush/ACK boundaries gate later host submissions on GPU work.
                submit(f"gather_submit{index}")
                if len(self.residency.ranks) > 1:
                    state = NodeState(memory=((full, device, count * 4),), read_views=(source_view,),
                                      required_devices=((source_view, device),), completed_bindings=((full, full),))
                    node(f"gather{index}", kind="all_gather", count=math.prod(tensor["shard_shape"]) * 4, state=state)
                else:
                    node(f"gather{index}", state=NodeState(read_views=(source_view,),
                                                          completed_aliases=((full, source_view),)))
                # The generator materializes the next tensor before deciding to flush.
                if pending and offset + count * 4 > self.bucket_bytes:
                    load(pending, bucket)
                    pending, offset = [], 0
                if count * 4 > self.bucket_bytes:
                    load((name,), full, release=True)  # Large tensors use direct IPC, not extra buckets.
                else:
                    state = NodeState(write_views=(bucket, full),
                                      required_devices=((bucket, device), (full, device)), released_views=(full,))
                    submit(f"pack_submit{index}")
                    node(f"pack{index}", self._cost("weight_bucket_pack_fp32", count), state=state)
                    pending.append(name)
                    offset += count * 4
            if pending:
                load(pending, bucket)
            else:
                # A final direct-send tensor still needs the sender's empty
                # is_last message; it carries no receiver tensor/GPU work.
                node("final_empty_dispatch", self.transitions["publication_ipc_dispatch"], kind="host")
            node("release_bucket", self.transitions["publication_cleanup"], kind="host",
                 state=NodeState(write_views=(bucket,), released_views=(bucket,)))
            if publication_target(self.source, rank)["tp_leader"]:
                # The receiver future adds a dependency, not a second service.
                # Its cross-rank join is approximated by the existing final
                # barrier; no extra collective or RPC-wait constant is inserted.
                node("clear_kv_rpc", self.transitions["publication_ipc_dispatch"], kind="host")
                node("set_global_steps_rpc", self.transitions["publication_ipc_dispatch"], kind="host")
            if len(self.residency.ranks) > 1:
                node("barrier", kind="all_reduce", count=4)
            node("wake_kv", self.transitions["wake_kv"], kind="host",
                 state=self.residency.wake_state(rank, prefix, kv=True))
        return (ExecutionPlan(command, tuple(operations), (), (), (),
                              self.cost_provenance + "; " + self.transitions.provenance
                              + f"; publication host submission={self.operator_submit_ns} ns per parameter action; "
                              "receiver cross-rank completion uses the existing final-barrier approximation"),)


def publication_cost_keys(source):
    """Shapes needed by the selected bucket/TP layout, without executing it."""
    if "publication" not in source:
        return ()
    config = source["publication"]
    layouts = [Qwen3TPWeightLayout(source, tp) for tp in sorted(
        {publication_target(source, rank)["tp"] for rank in range(source["ranks"])})]
    layout = layouts[0]
    bucket, pending, offset, keys = config["bucket_bytes"], [], 0, []
    def load(names):
        for target in layouts:
            keys.append(("vllm_ipc_load_fp32_bf16", "fp32", (sum(target.target_numel[n] for n in names),), ()))
    for name in layout.order:
        count = math.prod(layout.tensors[name]["shape"])
        if pending and offset + count * 4 > bucket:
            load(pending)
            pending, offset = [], 0
        if count * 4 > bucket:
            load((name,))
        else:
            keys.append(("weight_bucket_pack_fp32", "fp32", (count,), ()))
            pending.append(name)
            offset += count * 4
    if pending:
        load(pending)
    return tuple(dict.fromkeys(keys))
