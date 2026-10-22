"""Colocated FSDP2 -> vLLM publication and coarse level-2 sleep residency."""
import math
import json

from .contracts import ExecutionPlan, NodeState, Operation
from .errors import CoverageMissing, Unsupported
from .training_state import FSDP2StorageLayout


class TransitionCosts:
    """Coarse management-node service times, separate from GPU work.

    None is the explicit zero-cost ablation used by structural fixtures. A
    supplied mapping must cover every boundary; missing entries never mean zero.
    """
    phases = ("sleep", "actor_cache_release", "wake_weights", "wake_kv")

    def __init__(self, durations=None, provenance="transition costs omitted"):
        self.durations = dict.fromkeys(self.phases, 0) if durations is None else dict(durations)
        for phase in self.phases:
            if phase not in self.durations:
                raise CoverageMissing(f"Missing transition cost: {phase}")
            if type(self.durations[phase]) is not int or self.durations[phase] < 0:
                raise ValueError("Transition costs must be nonnegative integer nanoseconds")
        self.provenance = provenance

    @classmethod
    def from_path(cls, path, *, source, generation, hardware):
        profile = json.loads(path.read_text())
        expected = {"hardware": hardware, "parameters": source["model"]["parameters"],
                    "ranks": source["ranks"], "bucket_bytes": source["publication"]["bucket_bytes"],
                    "gradient_checkpointing": source["settings"]["gradient_checkpointing"],
                    **{k: generation[k] for k in ("max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization")},
                    "microbatch_samples": sorted({len(b["sample_ids"]) for step in source["steps"]
                                                  for rank in step["ranks"] for b in rank["micro_batches"]}),
                    "rank_samples": sorted({len(rank["sample_ids"]) for step in source["steps"]
                                            for rank in step["ranks"]})}
        if profile["scope"] != expected:
            raise CoverageMissing("Transition profile does not cover this model, layout or batching configuration")
        return cls(profile["duration_ns"], profile["source"])

    def __getitem__(self, phase):
        return self.durations[phase]


class RolloutResidency:
    def __init__(self, ranks, weight_bytes, kv_pool_bytes):
        self.ranks = tuple(ranks)
        self.weight_bytes, self.kv_pool_bytes = weight_bytes, kv_pool_bytes
        if self.ranks != tuple(range(len(self.ranks))) or not self.ranks:
            raise ValueError("Rollout residency needs contiguous GPU ranks")
        if any(type(n) is not int or n < 1 for n in (weight_bytes, kv_pool_bytes)):
            raise ValueError("Weights and fixed KV pool need positive byte sizes")
        self.weight_views = (("rollout_weights",) if len(self.ranks) == 1 else
                             tuple(f"rollout_weights:r{r}" for r in self.ranks))
        self.kv_views = tuple(f"rollout_kv:r{r}" for r in self.ranks)

    def wake_state(self, rank, owner, *, weights=False, kv=False):
        memory, bindings = [], []
        for enabled, view, size in ((weights, self.weight_views[rank], self.weight_bytes),
                                     (kv, self.kv_views[rank], self.kv_pool_bytes)):
            if enabled:
                allocation = f"{owner}:{view}"
                memory.append((allocation, f"gpu:{rank}", size))
                bindings.append((view, allocation))
        return NodeState(memory=tuple(memory), completed_bindings=tuple(bindings))

    def initial_allocations(self):
        return tuple({"id": view, "device": f"gpu:{rank}", "bytes": size, "views": [view]}
                     for rank in self.ranks for view, size in (
                         (self.weight_views[rank], self.weight_bytes), (self.kv_views[rank], self.kv_pool_bytes)))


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
            views = self.residency.weight_views[rank], self.residency.kv_views[rank]
            state = NodeState(write_views=views, required_devices=tuple((v, f"gpu:{rank}") for v in views),
                              released_views=views)
            operations.append(Operation(f"{command.command_id}:r{rank}", "host", rank,
                                        self.transitions["sleep"], state=state))
        return (ExecutionPlan(command, tuple(operations), (), (), (), self.transitions.provenance),)


class Qwen3TPWeightLayout:
    """Qwen/Llama dense weights: column/row shards, replicated norms, padded vocabulary."""
    def __init__(self, source, tp):
        model = source["model"]
        if model.get("tie_word_embeddings", False):
            raise Unsupported("Tied embeddings require shared weight publication and storage rules")
        if (tp != source["ranks"] or model["attention_heads"] % tp or model["kv_heads"] % tp):
            raise Unsupported("Publication currently uses one colocated TP group, without KV-head replication")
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
        for name, tensor in self.tensors.items():
            count = math.prod(tensor["shape"])
            if name in ("model.embed_tokens.weight", "lm_head.weight"):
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

    Each rank serializes its publication work. The IPC receiver aliases the
    sender buffer on that GPU; loading casts the selected TP slice to BF16.
    Major cache-release/wake barriers use separate host costs. A final native
    barrier precedes KV wake; small IPC bookkeeping remains aggregated/omitted.
    """
    def __init__(self, source, costs, cost_provenance, *, residency, transition_costs=None):
        try:
            config = source["publication"]
        except KeyError as exc:
            raise CoverageMissing("Regenerate fsdp2-source to obtain the publication configuration") from exc
        if (config["backend"] != "naive" or not config["free_cache_engine"]
                or config["dtype"] != "bfloat16" or config["layered_summon"]
                or source["settings"]["parameter_offload"]):
            raise Unsupported("Publication currently models naive CUDA IPC, level-2 sleep and resident actor shards")
        self.tp = Qwen3TPWeightLayout(source, config["tensor_parallel_size"])
        if (tuple(range(source["ranks"])) != residency.ranks or self.tp.weight_bytes != residency.weight_bytes):
            raise ValueError("Rollout residency must match the same model and TP weight layout")
        self.source, self.costs, self.cost_provenance = source, costs, cost_provenance
        self.transitions = transition_costs or TransitionCosts()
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
            prefix, device = f"{command.command_id}/r{rank}", f"gpu:{rank}"
            tail, pending, offset, flush_index = None, [], 0, 0
            bucket, weight = prefix + ":bucket", self.residency.weight_views[rank]

            def node(name, duration=0, *, kind="compute", count=0, state=None):
                nonlocal tail
                identifier = f"{prefix}/{name}"
                operations.append(Operation(identifier, kind, rank, duration, (tail,) if tail else (),
                                            communication_bytes=count, state=state))
                tail = identifier

            def load(names, view, *, release=False):
                nonlocal flush_index
                count = sum(self.tp.target_numel[name] for name in names)
                writes = (weight, view) if release else (weight,)
                reads = () if release else (view,)
                state = NodeState(read_views=reads, write_views=writes,
                                  required_devices=tuple((v, device) for v in (*reads, *writes)),
                                  released_views=(view,) if release else ())
                node(f"load{flush_index}", self._cost("vllm_ipc_load_fp32_bf16", count), state=state)
                flush_index += 1

            node("actor_cache_release", self.transitions["actor_cache_release"], kind="host")
            node("wake_weights", self.transitions["wake_weights"], kind="host",
                 state=self.residency.wake_state(rank, prefix, weights=True))
            node("allocate_bucket", state=NodeState(memory=((bucket, device, self.bucket_bytes),),
                                                     completed_bindings=((bucket, bucket),)))
            for index, name in enumerate(self.tp.order):
                tensor = self.tp.tensors[name]
                count, full = math.prod(tensor["shape"]), f"{prefix}:full{index}"
                source_view = self.layout.view(rank, "parameter", name)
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
                    node(f"pack{index}", self._cost("weight_bucket_pack_fp32", count), state=state)
                    pending.append(name)
                    offset += count * 4
            if pending:
                load(pending, bucket)
            node("release_bucket", state=NodeState(write_views=(bucket,), released_views=(bucket,)))
            if len(self.residency.ranks) > 1:
                node("barrier", kind="all_reduce", count=4)
            node("wake_kv", self.transitions["wake_kv"], kind="host",
                 state=self.residency.wake_state(rank, prefix, kv=True))
        return (ExecutionPlan(command, tuple(operations), (), (), (),
                              self.cost_provenance + "; " + self.transitions.provenance),)


def publication_cost_keys(source):
    """Shapes needed by the selected bucket/TP layout, without executing it."""
    if "publication" not in source:
        return ()
    config = source["publication"]
    layout = Qwen3TPWeightLayout(source, config["tensor_parallel_size"])
    bucket, pending, offset, keys = config["bucket_bytes"], [], 0, []
    def load(names):
        keys.append(("vllm_ipc_load_fp32_bf16", "fp32", (sum(layout.target_numel[n] for n in names),), ()))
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
