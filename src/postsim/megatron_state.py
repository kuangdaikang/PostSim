"""Megatron resident TP/EP parameters and DP optimizer state, in physical bytes."""
import math

from .contracts import NodeState


def parameter_layout(model, parallel):
    """Qwen/Llama Bridge mappings: fused QKV/FC1, column/row TP and local experts.

    Names describe HF outputs of each conversion task. Padding is retained in
    the TP parameter allocation and removed when the Bridge exports embeddings.
    """
    h, d, tp, ep = model["hidden_size"], model["head_dim"], parallel["tp"], parallel["ep"]
    q, k, f = model["attention_heads"] * d, model["kv_heads"] * d, model["intermediate_size"]
    parameters, exports = [], []

    def add(name, shape, axis=None, *, expert=None, outputs=None, sequence=False, frozen=False):
        local = list(shape)
        if axis is not None:
            local[axis] //= tp
        parameter = dict(name=name, shape=list(shape), local_shape=local, numel=math.prod(local),
            tp_axis=axis, expert=expert, sequence_parallel=sequence, frozen=frozen)
        parameters.append(parameter)
        exports.append(dict(name=name, numel=math.prod(shape), local_numel=math.prod(local),
            tp_sharded=axis is not None, expert=expert,
            outputs=outputs or [{"name": name, "shape": list(shape), "tp_axis": axis}]))

    add("model.embed_tokens.weight", (model["padded_vocab_size"], h), 0,
        outputs=[dict(name="model.embed_tokens.weight", shape=[model["vocab_size"], h], tp_axis=0)])
    for layer in range(model["layers"]):
        p = f"model.layers.{layer}"
        add(p + ".input_layernorm.weight", (h,), sequence=True)
        add(p + ".self_attn.qkv.weight", (q + 2 * k, h), 0,
            outputs=[dict(name=p + f".self_attn.{part}_proj.weight", shape=[size, h], tp_axis=0)
                     for part, size in (("q", q), ("k", k), ("v", k))])
        if model["qk_norm"]:
            add(p + ".self_attn.q_norm.weight", (d,), sequence=True)
            add(p + ".self_attn.k_norm.weight", (d,), sequence=True)
        add(p + ".self_attn.o_proj.weight", (h, q), 1)
        add(p + ".post_attention_layernorm.weight", (h,), sequence=True)
        if model["experts"]:
            add(p + ".mlp.gate.weight", (model["experts"], h), sequence=True)
            experts = range(model["experts"])
        else:
            experts = (None,)
        for expert in experts:
            prefix = p + ".mlp" + (f".experts.{expert}" if expert is not None else "")
            add(prefix + ".gate_up.weight", (2 * f, h), 0, expert=expert,
                outputs=[dict(name=prefix + f".{part}_proj.weight", shape=[f, h], tp_axis=0) for part in ("gate", "up")])
            add(prefix + ".down_proj.weight", (h, f), 1, expert=expert)
    add("model.norm.weight", (h,), sequence=True)
    if model["head"]["kind"] == "value":
        add("score.weight", (1, h), sequence=True)
    else:
        add("lm_head.weight", (model["padded_vocab_size"], h), 0,
            outputs=[dict(name="lm_head.weight", shape=[model["vocab_size"], h], tp_axis=0)])
    if "vision_config" in model:
        for parameter in parameters:
            if parameter["name"].startswith("model."):
                parameter["name"] = parameter["name"].replace("model.", "model.language_model.", 1)
        for unit in exports:
            if unit["name"].startswith("model."):
                unit["name"] = unit["name"].replace("model.", "model.language_model.", 1)
            for output in unit["outputs"]:
                if output["name"].startswith("model."):
                    output["name"] = output["name"].replace("model.", "model.language_model.", 1)
        for parameter in model["vision_parameters"]:
            add(parameter["name"], parameter["shape"], parameter["tp_axis"], frozen=True)
    return {"parameters": sum(math.prod(p["shape"]) for p in parameters),
            "parameter_tensors": parameters, "export_units": exports}


class MegatronStorageLayout:
    def __init__(self, source, *, reference=False):
        self.source, self.parallel, self.model = source, source["parallel"], source["model"]
        self.component = "reference" if reference else source["component"]
        self.reference = reference
        self.state_dtypes = source["settings"]["state_dtypes"]
        self.state_bytes = {kind: {"bf16": 2, "fp32": 4}[dtype] for kind, dtype in self.state_dtypes.items()}
        self.offloaded_reference = reference and source["settings"]["reference_param_offload"]
        self.by_rank = {}
        for rank in range(source["ranks"]):
            groups = self.parallel["by_rank"][str(rank)]
            ep_members = self.parallel["groups"][groups["ep"]]
            ep_index = ep_members.index(rank)
            local_experts = self.model["experts"] // self.parallel["ep"]
            tensors = [p for p in self.model["parameter_tensors"] if p["expert"] is None or
                ep_index * local_experts <= p["expert"] < (ep_index + 1) * local_experts]
            categories = {}
            for kind in ("dense", "expert", "vision"):
                selected = [p for p in tensors if ("vision" if p["frozen"] else
                            "expert" if p["expert"] is not None else "dense") == kind]
                if not selected:
                    continue
                group = groups["expert_dp" if kind == "expert" else "dp"]
                dp = len(self.parallel["groups"][group])
                count = sum(p["numel"] for p in selected)
                trainable = kind != "vision" and not reference
                distributed = source["settings"]["use_distributed_optimizer"] and trainable
                # Core's contiguous buffers align parameter starts to 64
                # elements and the bucket end to lcm(DP,128). No allocator model.
                buffer, intervals = 0, []
                for p in reversed(selected):
                    start = math.ceil(buffer / 64) * 64 if distributed else buffer
                    buffer = start + p["numel"]
                    intervals.append((start, buffer))
                if distributed:
                    alignment = math.lcm(dp, 128)
                    buffer = math.ceil(buffer / alignment) * alignment
                if distributed:
                    shard = buffer // dp
                    begin = self.parallel["groups"][group].index(rank) * shard
                    optimizer_count = sum(max(0, min(end, begin + shard) - max(start, begin)) for start, end in intervals)
                else:
                    optimizer_count = count
                categories[kind] = dict(numel=count, buffer_numel=buffer, parameters=len(selected),
                    optimizer_numel=optimizer_count if trainable else 0, dp_group=group,
                    trainable=trainable, tensors=selected)
            self.by_rank[rank] = categories

    def view(self, rank, kind, category):
        return f"{self.component}:r{rank}:{kind}:{category}"

    def parameter_allocations(self):
        result = []
        for rank, categories in self.by_rank.items():
            for category, info in categories.items():
                kinds = {"parameter": info["buffer_numel"] * self.state_bytes["parameter"]}
                if info["trainable"]:
                    kinds["gradient"] = info["buffer_numel"] * self.state_bytes["gradient"]
                    if not self.source["settings"]["precision_aware_optimizer"]:
                        kinds["master"] = info["optimizer_numel"] * self.state_bytes["master"]
                for kind, count in kinds.items():
                    view = self.view(rank, kind, category)
                    if self.offloaded_reference:
                        view += ":cpu"
                    result.append(dict(id=view, device="cpu:0" if self.offloaded_reference else f"gpu:{rank}",
                                       bytes=count, views=[view]))
        return tuple(result)

    def parameter_views(self, rank):
        return tuple(self.view(rank, "parameter", c) for c in self.by_rank[rank])

    def parameter_bytes(self, rank):
        return sum(info["buffer_numel"] for info in self.by_rank[rank].values()) * self.state_bytes["parameter"]

    def reference_transfer_states(self, rank, owner, *, load):
        """Reserve category storage, then publish it after all copies complete."""
        memory, bindings, sources, temporary, aliases, devices = [], [], [], [], [], []
        source_device, target_device = ("cpu:0", f"gpu:{rank}") if load else (f"gpu:{rank}", "cpu:0")
        for category, info in self.by_rank[rank].items():
            view = self.view(rank, "parameter", category)
            source, target = (view + ":cpu", view) if load else (view, view + ":cpu")
            pending = target + (":loading" if load else ":unloading")
            allocation = owner + ":" + target
            memory.append((allocation, target_device, info["buffer_numel"] * self.state_bytes["parameter"]))
            bindings.append((pending, allocation))
            sources.append(source)
            temporary.append(pending)
            aliases.append((target, pending))
            devices.append((source, source_device))
        begin = NodeState(memory=tuple(memory), read_views=tuple(sources),
            completed_bindings=tuple(bindings), required_devices=tuple(devices))
        end = NodeState(write_views=tuple(sources + temporary), completed_aliases=tuple(aliases),
            required_devices=tuple(devices + [(view, target_device) for view in temporary]),
            released_views=tuple(sources + temporary))
        return begin, end

    def optimizer_initialization(self, rank, owner):
        memory, bindings = [], []
        for category, info in self.by_rank[rank].items():
            if not info["trainable"]:
                continue
            # Precision-aware FusedAdam owns its master and creates it on the
            # first optimizer step; ordinary MCore creates its master at init.
            kinds = ("master", "exp_avg", "exp_avg_sq") if self.source["settings"]["precision_aware_optimizer"] else ("exp_avg", "exp_avg_sq")
            for kind in kinds:
                view = self.view(rank, kind, category)
                allocation = owner + ":" + view
                memory.append((allocation, f"gpu:{rank}", info["optimizer_numel"] * self.state_bytes[kind]))
                bindings.append((view, allocation))
        return NodeState(memory=tuple(memory), completed_bindings=tuple(bindings))

    def optimizer_views(self, rank):
        return tuple(self.view(rank, kind, c) for c in self.by_rank[rank]
                     if self.by_rank[rank][c]["trainable"]
                     for kind in ("parameter", "gradient", "master", "exp_avg", "exp_avg_sq"))
