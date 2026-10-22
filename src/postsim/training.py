"""Dense decoder major-operator work and FSDP2 boundaries, independent of execution costs."""
from dataclasses import dataclass, replace

from .contracts import ExecutionPlan, NodeState, Operation
from .errors import CoverageMissing, StateConflict, Unsupported
from .preparation import add_fsdp_preparation
from .training_state import FSDP2StorageLayout, Qwen3ActivationBudget, merge_states, qk_normalization


@dataclass(frozen=True)
class TrainingTask:
    task_id: str
    rank: int
    kind: str
    kernel: str
    shape: tuple[int, ...]
    dtype: str
    depends_on: tuple[str, ...]
    phase: str
    unit: str
    sequence_lengths: tuple[int, ...] = ()
    communication_bytes: int = 0
    stream: str = "default"
    memory_bytes: int = 0
    transfer_path: tuple[str, ...] = ()

    @property
    def cost_key(self):
        return self.kernel, self.dtype, self.shape, self.sequence_lengths


class _RankGraph:
    def __init__(self, rank, prefix):
        self.rank, self.prefix = rank, prefix
        self.tasks = []
        self.compute_tails = {}
        self.communication_tail = None
        self.reduce_scatter_tail = None

    @property
    def compute_tail(self):
        return self.compute_tails.get("default")

    def compute(self, name, kernel, shape, phase, unit, *, dtype="bf16", lengths=(), after=(), stream="default", control=False):
        task_id = f"{self.prefix}/r{self.rank}/{name}"
        dependencies = tuple(dict.fromkeys(x for x in (*after, self.compute_tails.get(stream)) if x))
        self.tasks.append(TrainingTask(task_id, self.rank, "control" if control else "compute", kernel, tuple(shape), dtype,
                                       dependencies, phase, unit, tuple(lengths), stream=stream))
        self.compute_tails[stream] = task_id
        return task_id

    def collective(self, name, kind, count, dtype, phase, unit, after):
        task_id = f"{self.prefix}/r{self.rank}/{name}"
        dependencies = tuple(dict.fromkeys(x for x in (*after, self.communication_tail) if x))
        self.tasks.append(TrainingTask(task_id, self.rank, kind, kind, (), dtype, dependencies,
                                       phase, unit, communication_bytes=count))
        self.communication_tail = task_id
        return task_id

    def transfer(self, name, count, path, phase, unit, *, after=(), stream="default"):
        task_id = f"{self.prefix}/r{self.rank}/{name}"
        dependencies = tuple(dict.fromkeys(x for x in (*after, self.compute_tails.get(stream)) if x))
        self.tasks.append(TrainingTask(task_id, self.rank, "transfer", "host_to_device_fp32", (), "fp32",
                                       dependencies, phase, unit, stream=stream,
                                       memory_bytes=count, transfer_path=tuple(path)))
        self.compute_tails[stream] = task_id
        return task_id


class FSDP2OperatorWorkload:
    """Packed dense decoder work with FSDP2 backward prefetch and stream dependencies."""
    def __init__(self, source):
        self.source = source
        self.model, self.settings = source["model"], source["settings"]
        if self.model.get("tie_word_embeddings", False):
            raise Unsupported("Tied embeddings require shared root-unit gradient and publication rules")
        self.units = {unit["name"]: unit for unit in self.model["units"]}
        expected = {"root", "model.embed_tokens", "lm_head"} | {
            f"model.layers.{i}" for i in range(self.model["layers"])}
        if set(self.units) != expected:
            raise Unsupported("Operator expansion needs separate embedding/layer/head/root FSDP units")
        self.qk_norm = qk_normalization(self.model)
        if self.settings["forward_prefetch"]:
            raise Unsupported("Explicit forward-prefetch dependencies are not implemented")

    def tasks(self, index):
        step = self.source["steps"][index]
        prefix = f"round{step['round_id']}/epoch{step['epoch_id']}/minibatch{step['minibatch_id']}"
        tasks = []
        for rank_input in step["ranks"]:
            graph = _RankGraph(rank_input["rank"], prefix)
            for micro, batch in enumerate(rank_input["micro_batches"]):
                self._microbatch(graph, micro, batch)
            self._optimizer(graph, first_step=index == 0)
            tasks.extend(graph.tasks)
        return tuple(tasks)

    def operations(self, index, costs):
        """Bind explicitly supplied costs; missing shapes never receive a placeholder duration."""
        return self.bind_costs(self.tasks(index), costs)

    @staticmethod
    def bind_costs(tasks, costs):
        operations = []
        for task in tasks:
            duration = 0
            if task.kind == "compute":
                try:
                    duration = costs[task.cost_key]
                except KeyError as exc:
                    raise CoverageMissing(f"No compute cost for {task.cost_key}; task={task.task_id}") from exc
                if type(duration) is not int or duration < 1:
                    raise ValueError("Compute costs must be positive integer nanoseconds")
            operations.append(Operation(task.task_id, "compute" if task.kind == "control" else task.kind,
                                        task.rank, duration, task.depends_on,
                                        communication_bytes=task.communication_bytes,
                                        memory_bytes=task.memory_bytes, transfer_path=task.transfer_path))
        # The role must still supply storage actions and the optimizer completion boundary.
        return tuple(operations)

    def forward_tasks(self, round_id, role):
        if role not in ("old_log_prob", "reference"):
            raise Unsupported(f"No forward-only FSDP2 role: {role}")
        try:
            source = next(f for f in self.source["forwards"] if f["round_id"] == round_id and f["role"] == role)
        except (KeyError, StopIteration) as exc:
            raise CoverageMissing(f"No {role} batches for round {round_id}") from exc
        tasks = []
        for rank_input in source["ranks"]:
            graph = _RankGraph(rank_input["rank"], f"round{round_id}/{role}")
            for micro, batch in enumerate(rank_input["micro_batches"]):
                self._forward(graph, micro, batch, role=role)
            tasks.extend(graph.tasks)
        return tuple(tasks)

    def _gather(self, graph, name, unit, *, backward=False, cpu_offload=False, after=(), stream="default"):
        if backward and not self.settings["reshard_after_forward"]:
            return graph.compute_tail
        if cpu_offload and self.settings.get("analytic_transfers", False):
            try:
                path = self.source["transfer_paths"][str(graph.rank)]
            except KeyError as exc:
                raise CoverageMissing(f"No host transfer path for rank {graph.rank}") from exc
            if not path:
                raise CoverageMissing(f"Empty host transfer path for rank {graph.rank}")
            group = self.units[unit]
            copied = graph.transfer(name + "/h2d", group["shard_numel"] * 4, path,
                                    "forward", unit, after=after, stream=stream)
            ready = graph.compute(name + "/cast", "gpu_cast_fp32_bf16",
                                  (group["shard_numel"], group["parameters"]), "forward", unit,
                                  dtype="fp32", after=(copied,), stream=stream)
        elif cpu_offload:
            # Coarse blocking copy per wrap unit; no CPU paging or copy-stream overlap.
            ready = graph.compute(name + "/h2d", "host_to_device_fp32_bf16", (self.units[unit]["shard_numel"],),
                                  "forward", unit, dtype="fp32", after=after, stream=stream)
        else:
            shape = (self.units[unit]["shard_numel"],)
            if self.settings.get("portable_costs", False):
                shape += (self.units[unit]["parameters"],)
            ready = graph.compute(name + "/cast", "fsdp_param_cast", shape,
                                  "backward" if backward else "forward", unit, dtype="fp32", after=after, stream=stream)
        if self.source["ranks"] == 1:
            return ready
        # The public AllGather payload is each rank's input; adapters normalize native conventions.
        return graph.collective(name, "all_gather", self.units[unit]["shard_numel"] * 2,
                                "bf16", "backward" if backward else "forward", unit, (ready,))

    def _reduce(self, graph, name, unit, batch, micro):
        ready = graph.compute_tail
        if micro and self.settings["defer_gradient_sync"]:
            ready = graph.compute(name + "/accumulate", "gradient_accumulate_bf16_fp32", (self.units[unit]["numel"],),
                                  "backward", unit, dtype="fp32")
        elif not micro and not batch["sync_gradients"]:
            ready = graph.compute(name + "/cast_gradient", "gradient_cast_bf16_fp32", (self.units[unit]["numel"],),
                                  "backward", unit, dtype="fp32")
        if batch["sync_gradients"]:
            # Native copy-in runs on the default stream, after the preceding
            # RS event (recorded before its per-parameter accumulation).
            ready = graph.compute(name + "/pack", "fsdp_reduce_pack",
                                  (self.units[unit]["numel"], self.units[unit]["parameters"], self.source["ranks"]),
                                  "backward", unit, dtype="fp32" if self.settings["defer_gradient_sync"] and micro else "bf16",
                                  after=(ready, graph.reduce_scatter_tail))
            if self.source["ranks"] > 1:
                ready = graph.collective(name + "/reduce_scatter", "reduce_scatter", self.units[unit]["numel"] * 4,
                                         "fp32", "backward", unit,
                                         (ready, graph.compute_tails.get("reduce_scatter")))
            else:
                ready = graph.compute(name + "/reduce_local", "fsdp_reduce_local", (self.units[unit]["numel"],),
                                      "backward", unit, dtype="fp32", after=(ready,), stream="reduce_scatter", control=True)
            graph.reduce_scatter_tail = ready
            ready = graph.compute(name + "/finalize", "fsdp_reduce_finalize",
                                  (self.units[unit]["shard_numel"], self.units[unit]["parameters"]),
                                  "backward", unit, dtype="fp32", after=(ready,), stream="reduce_scatter", control=True)
        if micro and not self.settings["defer_gradient_sync"]:
            shape = (self.units[unit]["shard_numel"],)
            if self.settings.get("portable_costs", False):
                shape += (self.units[unit]["parameters"],)
            graph.compute(name + "/accumulate", "gradient_accumulate", shape,
                          "backward", unit, dtype="fp32", after=(ready,), stream="reduce_scatter")

    def _layer_forward(self, graph, prefix, unit, batch, phase, after=(), *, replay=False):
        m = self.model
        tokens, hidden, intermediate = batch["tokens"], m["hidden_size"], m["intermediate_size"]
        qdim, kvdim = m["attention_heads"] * m["head_dim"], m["kv_heads"] * m["head_dim"]
        c = lambda name, kernel, shape, **kw: graph.compute(prefix + "/" + name, kernel, shape, phase, unit, **kw)
        c("input_norm", "rms_norm", (tokens, hidden), after=after)
        c("q_proj", "gemm_nt", (tokens, qdim, hidden))
        if self.qk_norm:
            c("q_norm", "rms_norm", (tokens * m["attention_heads"], m["head_dim"]))
        c("k_proj", "gemm_nt", (tokens, kvdim, hidden))
        if self.qk_norm:
            c("k_norm", "rms_norm", (tokens * m["kv_heads"], m["head_dim"]))
        c("v_proj", "gemm_nt", (tokens, kvdim, hidden))
        attention_shape = (tokens, m["attention_heads"], m["kv_heads"], m["head_dim"])
        c("rope", "rope", attention_shape)
        c("attention", "flash_attention_varlen", attention_shape, lengths=batch["sequence_lengths"])
        c("o_proj", "gemm_nt", (tokens, hidden, qdim))
        c("attention_residual", "add", (tokens, hidden))
        c("post_attention_norm", "rms_norm", (tokens, hidden))
        c("gate_proj", "gemm_nt", (tokens, intermediate, hidden))
        c("silu", "silu", (tokens, intermediate))
        c("up_proj", "gemm_nt", (tokens, intermediate, hidden))
        c("gate_multiply", "multiply", (tokens, intermediate))
        # Non-reentrant checkpoint replay stops after the last saved input to down_proj.
        if not replay:
            c("down_proj", "gemm_nt", (tokens, hidden, intermediate))
            c("mlp_residual", "add", (tokens, hidden))

    def _linear_backward(self, graph, prefix, unit, tokens, out_features, in_features, after=()):
        graph.compute(prefix + "/dgrad", "gemm_nn", (tokens, in_features, out_features), "backward", unit, after=after)
        graph.compute(prefix + "/wgrad", "gemm_tn", (out_features, in_features, tokens), "backward", unit)

    def _layer_backward(self, graph, prefix, unit, batch, after):
        m = self.model
        tokens, hidden, intermediate = batch["tokens"], m["hidden_size"], m["intermediate_size"]
        qdim, kvdim = m["attention_heads"] * m["head_dim"], m["kv_heads"] * m["head_dim"]
        c = lambda name, kernel, shape, **kw: graph.compute(prefix + "/" + name, kernel, shape, "backward", unit, **kw)
        self._linear_backward(graph, prefix + "/down_proj", unit, tokens, hidden, intermediate, after)
        c("gate_multiply", "multiply_backward", (tokens, intermediate))
        self._linear_backward(graph, prefix + "/up_proj", unit, tokens, intermediate, hidden)
        c("silu", "silu_backward", (tokens, intermediate))
        self._linear_backward(graph, prefix + "/gate_proj", unit, tokens, intermediate, hidden)
        c("mlp_input_grad_sum", "add", (tokens, hidden))
        c("post_attention_norm", "rms_norm_backward", (tokens, hidden))
        c("attention_residual_grad_sum", "add", (tokens, hidden))
        self._linear_backward(graph, prefix + "/o_proj", unit, tokens, hidden, qdim)
        attention_shape = (tokens, m["attention_heads"], m["kv_heads"], m["head_dim"])
        c("attention", "flash_attention_varlen_backward", attention_shape, lengths=batch["sequence_lengths"])
        c("rope", "rope_backward", attention_shape)
        self._linear_backward(graph, prefix + "/v_proj", unit, tokens, kvdim, hidden)
        if self.qk_norm:
            c("k_norm", "rms_norm_backward", (tokens * m["kv_heads"], m["head_dim"]))
        self._linear_backward(graph, prefix + "/k_proj", unit, tokens, kvdim, hidden)
        if self.qk_norm:
            c("q_norm", "rms_norm_backward", (tokens * m["attention_heads"], m["head_dim"]))
        self._linear_backward(graph, prefix + "/q_proj", unit, tokens, qdim, hidden)
        c("qk_input_grad_sum", "add", (tokens, hidden))
        c("qkv_input_grad_sum", "add", (tokens, hidden))
        c("input_norm", "rms_norm_backward", (tokens, hidden))
        c("input_residual_grad_sum", "add", (tokens, hidden))

    def _forward(self, graph, micro, batch, *, role=None):
        prefix = f"micro{micro}"
        m, settings = self.model, self.settings
        tokens, hidden, vocab = batch["tokens"], m["hidden_size"], m["vocab_size"]
        cpu_offload = role == "reference"
        ready = graph.compute_tail
        if self.source["ranks"] > 1 and micro == 0:
            ready = graph.collective(prefix + "/loss_tokens", "all_reduce", 8, "int64", "control", "root", (ready,))
        root_ready = self._gather(graph, prefix + "/root/gather", "root", cpu_offload=cpu_offload)
        embed_ready = self._gather(graph, prefix + "/embedding/gather", "model.embed_tokens", cpu_offload=cpu_offload)
        graph.compute(prefix + "/embedding", "embedding", (tokens, vocab, hidden), "forward", "model.embed_tokens",
                      after=(ready, root_ready, embed_ready, graph.compute_tails.get("reduce_scatter")))
        graph.compute(prefix + "/position_embeddings", "rotary_embedding", (tokens, m["head_dim"]), "forward", "root")
        for layer in range(m["layers"]):
            unit = f"model.layers.{layer}"
            after = self._gather(graph, prefix + f"/layer{layer}/gather", unit, cpu_offload=cpu_offload)
            self._layer_forward(graph, prefix + f"/layer{layer}/forward", unit, batch, "forward", after=(after,))
        graph.compute(prefix + "/final_norm", "rms_norm", (tokens, hidden), "forward", "root")
        ready = self._gather(graph, prefix + "/lm_head/gather", "lm_head", cpu_offload=cpu_offload)
        graph.compute(prefix + "/lm_head", "gemm_nt", (tokens, vocab, hidden), "forward", "lm_head", after=(ready,))
        if settings["temperature"] != 1:
            graph.compute(prefix + "/temperature", "temperature_scale", (tokens, vocab), "forward", "loss")
        graph.compute(prefix + "/logprob", settings["logprob_kernel"], (tokens, vocab), "forward", "loss")
        if role == "old_log_prob":
            # verl requests entropy for old-log-prob even when actor entropy loss is disabled.
            graph.compute(prefix + "/entropy", "entropy_from_logits", (tokens, vocab), "forward", "loss")

    def _microbatch(self, graph, micro, batch):
        self._forward(graph, micro, batch)
        prefix = f"micro{micro}"
        m, settings = self.model, self.settings
        tokens, hidden, vocab = batch["tokens"], m["hidden_size"], m["vocab_size"]
        loss = "grpo_kl_loss" if settings["use_kl_loss"] else "grpo_policy_loss"
        graph.compute(prefix + "/loss", loss, (batch["response_tokens"],), "forward", "loss", dtype="fp32")
        graph.compute(prefix + "/loss/backward", loss + "_backward", (batch["response_tokens"],),
                      "backward", "loss", dtype="fp32")
        graph.compute(prefix + "/logprob/backward", settings["logprob_kernel"] + "_backward",
                      (tokens, vocab), "backward", "loss")
        if settings["temperature"] != 1:
            graph.compute(prefix + "/temperature/backward", "temperature_scale", (tokens, vocab), "backward", "loss")
        root_ready = self._gather(graph, prefix + "/root/backward_gather", "root", backward=True,
                                  after=(graph.compute_tail,), stream="all_gather_copy_in")
        ready = self._gather(graph, prefix + "/lm_head/backward_gather", "lm_head", backward=True,
                            after=(root_ready, graph.compute_tail), stream="all_gather_copy_in")
        # Reverse post-forward order is root, head, decoder layers, embedding.
        # Copy-out is currently zero-cost: both the current AG and default
        # stream must be ready before submitting the next unit's prefetch.
        last_layer = m["layers"] - 1
        next_ready = self._gather(graph, prefix + f"/layer{last_layer}/backward_gather",
                                 f"model.layers.{last_layer}", backward=True,
                                 after=(ready, graph.compute_tail), stream="all_gather_copy_in")
        self._linear_backward(graph, prefix + "/lm_head/backward", "lm_head", tokens, vocab, hidden, (ready,))
        self._reduce(graph, prefix + "/lm_head/backward", "lm_head", batch, micro)
        graph.compute(prefix + "/final_norm/backward", "rms_norm_backward", (tokens, hidden), "backward", "root",
                      after=(root_ready,))
        for layer in reversed(range(m["layers"])):
            unit = f"model.layers.{layer}"
            ready = next_ready
            next_name = f"layer{layer - 1}" if layer else "embedding"
            next_unit = f"model.layers.{layer - 1}" if layer else "model.embed_tokens"
            next_ready = self._gather(graph, prefix + f"/{next_name}/backward_gather", next_unit, backward=True,
                                     after=(ready, graph.compute_tail), stream="all_gather_copy_in")
            if settings["gradient_checkpointing"]:
                self._layer_forward(graph, prefix + f"/layer{layer}/recompute", unit, batch,
                                    "recompute", after=(ready,), replay=True)
                ready = graph.compute_tail
            self._layer_backward(graph, prefix + f"/layer{layer}/backward", unit, batch, (ready,))
            self._reduce(graph, prefix + f"/layer{layer}/backward", unit, batch, micro)
        graph.compute(prefix + "/embedding/backward", "embedding_backward", (tokens, vocab, hidden),
                      "backward", "model.embed_tokens", after=(next_ready,))
        self._reduce(graph, prefix + "/embedding/backward", "model.embed_tokens", batch, micro)
        self._reduce(graph, prefix + "/root/backward", "root", batch, micro)

    def _optimizer(self, graph, *, first_step):
        count = sum(unit["shard_numel"] for unit in self.units.values())
        parameters = sum(unit["parameters"] for unit in self.units.values())
        shape = (count, parameters)
        ready = graph.compute("optimizer/norm", "grad_norm", shape, "optimizer", "all", dtype="fp32",
                              after=(graph.communication_tail, *graph.compute_tails.values()))
        if self.source["ranks"] > 1:
            ready = graph.collective("optimizer/norm_reduce", "all_reduce", 4, "fp32", "optimizer", "all", (ready,))
        graph.compute("optimizer/clip", "grad_clip", shape, "optimizer", "all", dtype="fp32", after=(ready,))
        if first_step:
            graph.compute("optimizer/init_moments", "init_optimizer_moments", (count, parameters, 2),
                          "optimizer", "all", dtype="fp32")
        graph.compute("optimizer/adamw", "adamw", shape, "optimizer", "all", dtype="fp32")


class FSDP2TrainingModel:
    """Bind resident master shards, reduced gradients and moments to native node time."""
    def __init__(self, workload, costs, cost_provenance, *, preparation_delays_ns=None):
        self.workload, self.costs, self.cost_provenance = workload, costs, cost_provenance
        self.preparation_delays_ns = preparation_delays_ns
        self.layout = FSDP2StorageLayout(workload.source)
        if workload.settings["parameter_offload"] or workload.settings["optimizer_offload"]:
            raise Unsupported("The FSDP2 training role currently requires GPU-resident parameters and optimizer")
        self._step_indices = {(s["round_id"], s["epoch_id"], s["minibatch_id"]): i
                              for i, s in enumerate(workload.source["steps"])}

    def prepare(self, command, outcomes, samples):
        if command.role != "update":
            raise Unsupported("FSDP2TrainingModel implements the actor update role only")
        operations, previous = [], {}
        for step_index, step in enumerate(command.steps):
            key = command.round_id, step.epoch_id, step.minibatch_id
            try:
                source_index = self._step_indices[key]
            except KeyError as exc:
                raise CoverageMissing(f"No FSDP2 work for round/epoch/minibatch={key}") from exc
            source_step = self.workload.source["steps"][source_index]
            self._check_samples(step, source_step, samples)
            pending, gradients = {}, set()
            tasks = self.workload.tasks(source_index)
            weights = self.layout.weight_states(tasks)
            buffers = self.layout.gradient_buffer_states(tasks)
            activations = Qwen3ActivationBudget(self.workload.source).states(tasks, training=True)
            step_operations, start_after = [], dict(previous)
            for task, op in zip(tasks, self.workload.bind_costs(tasks, self.costs)):
                if not op.depends_on and op.rank in previous:
                    op = replace(op, depends_on=(previous[op.rank],))
                state = merge_states(self._state(task, pending, gradients),
                                     weights.get(task.task_id), buffers.get(task.task_id), activations.get(task.task_id))
                if task.kernel == "adamw":
                    previous[op.rank] = op.operation_id
                    op = replace(op, optimizer_step=step_index)
                step_operations.append(replace(op, state=state))
            if self.preparation_delays_ns is not None:
                step_operations = add_fsdp_preparation(tasks, step_operations, self.preparation_delays_ns,
                                                      after_by_rank=start_after)
            operations.extend(step_operations)
        provenance = self.cost_provenance
        if self.preparation_delays_ns is not None:
            provenance += "; transaction-local CPU/VMM presets"
        return (ExecutionPlan(command, tuple(operations), (), (), (), provenance),)

    @staticmethod
    def _check_samples(step, source_step, samples, *, ordered=True):
        ids = tuple(sample for rank in source_step["ranks"] for sample in rank["sample_ids"])
        if (ids != step.sample_ids if ordered else sorted(ids) != sorted(step.sample_ids)):
            raise StateConflict("Sample membership/order differs from the FSDP2 work input")
        for rank in source_step["ranks"]:
            for batch in rank["micro_batches"]:
                selected = [samples[s] for s in batch["sample_ids"]]
                lengths = tuple(s.request.prompt_tokens + s.output_tokens for s in selected)
                if (lengths != tuple(batch["sequence_lengths"]) or sum(lengths) != batch["tokens"]
                        or sum(s.output_tokens for s in selected) != batch["response_tokens"]):
                    raise StateConflict("Sample lengths differ from the FSDP2 work input")

    def _state(self, task, pending, gradients):
        rank, unit = task.rank, task.unit
        device = f"gpu:{rank}"
        key = rank, unit
        if task.kind == "reduce_scatter" or task.kernel == "fsdp_reduce_local":
            memory, _ = self.layout.gradient_reservation(rank, unit, task.task_id)
            raw = task.task_id + ":reduced"
            pending[key] = raw
            return NodeState(memory=memory, completed_bindings=((raw, memory[0][0]),))
        if task.kernel == "fsdp_reduce_finalize":
            raw = pending[key]
            if key not in gradients:
                gradients.add(key)
                return NodeState(write_views=(raw,),
                                 completed_aliases=tuple((v, raw) for v in self.layout.gradient_views(rank, unit)),
                                 released_views=(raw,))
            return NodeState(write_views=(raw,))
        if task.kernel == "gradient_accumulate":
            raw = pending[key]
            return NodeState(write_views=(raw, *self.layout.gradient_views(rank, unit)), released_views=(raw,))
        if task.phase != "optimizer":
            return None
        grad_views = tuple(v for name in self.layout.units for v in self.layout.gradient_views(rank, name))
        if task.kernel == "grad_norm":
            return NodeState(read_views=grad_views, required_devices=tuple((v, device) for v in grad_views))
        if task.kernel == "grad_clip":
            return NodeState(write_views=grad_views, required_devices=tuple((v, device) for v in grad_views))
        if task.kernel == "init_optimizer_moments":
            memory, bindings = self.layout.optimizer_reservation(rank, task.task_id)
            return NodeState(memory=memory, completed_bindings=bindings)
        if task.kernel == "adamw":
            parameters = tuple(v for name in self.layout.units for v in self.layout.parameter_views(rank, name))
            writes = (*parameters, *self.layout.optimizer_views(rank), *grad_views)
            # EngineTrainModeCtx clears gradients after each minibatch; moments survive.
            # torch.optim foreach AdamW materializes sqrt(exp_avg_sq).
            workspace = ((task.task_id + ":adamw_workspace", device, task.shape[0] * 4),)
            return NodeState(memory=workspace, write_views=writes, required_devices=tuple((v, device) for v in writes),
                             released_views=grad_views)
        return None
