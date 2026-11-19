"""Megatron DP/TP/EP operator graphs for the native SimAI execution backend."""
from dataclasses import dataclass, replace
from .contracts import ExecutionPlan, NodeState, Operation
from .costs import _CostKeyCollector, _cost_batch_signature
from .errors import CoverageMissing, StateConflict
from .megatron_state import MegatronStorageLayout
from .training_state import merge_states
from .preparation import add_role_io
from .frozen_components import frozen_vision_states, vision_input_work
from .vision import vision_graph, vision_language_keys


@dataclass(frozen=True, slots=True)
class MegatronTask:
    task_id: str
    rank: int
    kind: str
    kernel: str = ""
    shape: tuple = ()
    dtype: str = "bf16"
    sequence_lengths: tuple = ()
    depends_on: tuple = ()
    communication_bytes: int = 0
    communication_group: str = "world"
    peer_bytes: tuple = ()
    state: NodeState | None = None
    optimizer_step: int | None = None
    vision_metadata: dict | None = None
    memory_bytes: int = 0
    transfer_path: tuple = ()

    @property
    def cost_key(self):
        return self.kernel, self.dtype, self.shape, self.sequence_lengths


class _Graph:
    def __init__(self, source, rank, prefix):
        self.source, self.rank, self.prefix = source, rank, prefix
        self.tasks, self.compute_tail, self.comm_tails = [], None, {}
        self.indices = {}

    def compute(self, name, kernel, shape, *, dtype="bf16", lengths=(), after=(), state=None, vision_metadata=None):
        identity = self.prefix + "/" + name
        deps = tuple(dict.fromkeys(x for x in (*after, self.compute_tail) if x))
        self.tasks.append(MegatronTask(identity, self.rank, "compute", kernel, tuple(shape), dtype,
            tuple(lengths), deps, state=state, vision_metadata=vision_metadata))
        self.indices[identity] = len(self.tasks) - 1
        self.compute_tail = identity
        return identity

    def collective(self, name, kind, count, group_kind, *, after=(), matrix=(), state=None):
        parallel = self.source["parallel"]
        group = parallel["by_rank"][str(self.rank)][group_kind]
        members = parallel["groups"][group]
        if len(members) == 1 or (count == 0 and not matrix):
            return next((x for x in reversed(after) if x), self.compute_tail)
        identity = self.prefix + "/" + name
        deps = tuple(dict.fromkeys(x for x in (*after, self.comm_tails.get(group)) if x))
        if matrix:
            count = sum(matrix[members.index(self.rank)])
        self.tasks.append(MegatronTask(identity, self.rank, kind, depends_on=deps,
            communication_bytes=count, communication_group=group, peer_bytes=matrix, state=state))
        self.indices[identity] = len(self.tasks) - 1
        self.comm_tails[group] = identity
        return identity

    def transfer(self, name, count, path, *, after=(), state=None, blocking=True):
        identity = self.prefix + "/" + name
        deps = tuple(dict.fromkeys(x for x in (*after, self.compute_tail) if x))
        self.tasks.append(MegatronTask(identity, self.rank, "transfer", depends_on=deps,
            memory_bytes=count, transfer_path=tuple(path), state=state))
        self.indices[identity] = len(self.tasks) - 1
        if blocking:
            self.compute_tail = identity
        return identity

    def host(self, name, *, after=(), state=None, transaction=""):
        identity = self.prefix + "/" + name
        self.tasks.append(MegatronTask(identity, self.rank, "host", kernel=transaction,
            depends_on=tuple(x for x in after if x), state=state))
        self.indices[identity] = len(self.tasks) - 1
        return identity

    def interval(self, first, last, name, size):
        if not size:
            return
        view = first + ":" + name
        i = self.indices[first]
        state = NodeState(memory=((view, f"gpu:{self.rank}", size),),
            completed_bindings=((view, view),) if first != last else ())
        self.tasks[i] = replace(self.tasks[i], state=merge_states(self.tasks[i].state, state))
        if first != last:
            i = self.indices[last]
            state = NodeState(write_views=(view,), released_views=(view,))
            self.tasks[i] = replace(self.tasks[i], state=merge_states(self.tasks[i].state, state))


class MegatronOperatorWorkload:
    def __init__(self, source):
        self.source, self.model, self.settings = source, source["model"], source["settings"]
        self.component, self.parallel = source["component"], source["parallel"]
        self.layout = MegatronStorageLayout(source)

    def tasks(self, index):
        step = self.source["steps"][index]
        tasks = []
        for entry in step["ranks"]:
            for rank in entry["physical_ranks"]:
                g = _Graph(self.source, rank,
                    f"{self.component}/round{step['round_id']}/epoch{step['epoch_id']}/minibatch{step['minibatch_id']}/r{rank}")
                ready = self._batch_tokens(g)
                for micro, batch in enumerate(entry["micro_batches"]):
                    routing = self._routing(step["ranks"], micro, rank)
                    self._micro(g, micro, batch, routing, training=True, role="update", after=(ready,) if micro == 0 else ())
                self._optimizer(g, first=index == 0)
                tasks.extend(g.tasks)
        states = frozen_vision_states(tasks, training=True, retain_fp32=True)
        return tuple(replace(t, state=merge_states(t.state, states.get(t.task_id))) for t in tasks)

    def forward_tasks(self, round_id, role):
        row = next((r for r in self.source["forwards"] if (r["round_id"], r["role"]) == (round_id, role)), None)
        if row is None:
            raise CoverageMissing(f"No Megatron {role} input for round {round_id}")
        tasks = []
        layout = MegatronStorageLayout(self.source, reference=role == "reference")
        for entry in row["ranks"]:
            for rank in entry["physical_ranks"]:
                g = _Graph(self.source, rank, f"{self.component}/round{round_id}/{role}/r{rank}")
                if layout.offloaded_reference:
                    try:
                        path = self.source["transfer_paths"][str(rank)]
                    except KeyError as exc:
                        raise CoverageMissing(f"No reference transfer path for rank {rank}") from exc
                    self._reference_transfer(g, layout, path, load=True)
                ready = self._batch_tokens(g)
                for micro, batch in enumerate(entry["micro_batches"]):
                    self._micro(g, micro, batch, self._routing(row["ranks"], micro, rank), training=False,
                        role=role, after=(ready,) if micro == 0 else ())
                first = next(i for i, task in enumerate(g.tasks) if task.kind == "compute")
                views = layout.parameter_views(rank)
                g.tasks[first] = replace(g.tasks[first], state=merge_states(g.tasks[first].state,
                    NodeState(read_views=views, required_devices=tuple((view, f"gpu:{rank}") for view in views))))
                if layout.offloaded_reference:
                    parents = {parent for task in g.tasks for parent in task.depends_on}
                    sinks = tuple(task.task_id for task in g.tasks if task.task_id not in parents)
                    self._reference_transfer(g, layout, path, load=False, after=sinks)
                tasks.extend(g.tasks)
        states = frozen_vision_states(tasks, training=False, retain_fp32=True)
        return tuple(replace(t, state=merge_states(t.state, states.get(t.task_id))) for t in tasks)

    def _batch_tokens(self, g):
        ready = g.collective("batch_tokens", "all_reduce", 8, "dp", after=(g.compute_tail,))
        ready = g.host("batch_tokens_ready", after=(ready,))
        if self.model.get("calculate_per_token_loss", False):
            ready = g.collective("routed_tokens", "all_reduce", 8, "dp", after=(ready,))
            ready = g.host("routed_tokens_ready", after=(ready,))
        return ready

    def _reference_transfer(self, g, layout, path, *, load, after=()):
        label = "reference/" + ("load" if load else "unload")
        begin, end = layout.reference_transfer_states(g.rank, g.prefix + "/" + label, load=load)
        ready = g.host(label + "/prepare", after=after, state=begin, transaction="reference_copy_prepare")
        ep = self.parallel["groups"][self.parallel["by_rank"][str(g.rank)]["ep"]].index(g.rank)
        local = self.model["experts"] // self.parallel["ep"]
        for index, parameter in enumerate(self.model["parameter_tensors"]):
            if parameter["expert"] is not None and not ep * local <= parameter["expert"] < (ep + 1) * local:
                continue
            ready = g.transfer(f"{label}/parameter{index}", parameter["numel"] * layout.state_bytes["parameter"],
                path, after=(ready,))
            if not load:
                # .to('cpu') is blocking; the next call cannot be submitted yet.
                g.host(f"{label}/parameter{index}/ready", after=(ready,))
        # Retain category budgets, and publish only after every parameter is ready.
        i = g.indices[ready]
        g.tasks[i] = replace(g.tasks[i], state=end)
        g.host(label + "/cleanup", transaction="operator_submit")

    def cost_keys(self):
        """Collect actual local work, sharing batch shapes and EP routing counts."""
        graph, seen = _CostKeyCollector(), set()
        rows = [(row, True, "update", index == 0) for index, row in enumerate(self.source["steps"])]
        rows.extend((row, False, row["role"], False) for row in self.source["forwards"])
        for row, training, role, first in rows:
            routed, batches_by_micro = {}, {}
            for entry in row["ranks"]:
                for rank in entry["physical_ranks"]:
                    graph.rank = rank
                    for micro, batch in enumerate(entry["micro_batches"]):
                        routing = None
                        if self.model["experts"]:
                            group = self.parallel["by_rank"][str(rank)]["ep"]
                            key = micro, group
                            if key not in routed:
                                if micro not in batches_by_micro:
                                    batches_by_micro[micro] = {r: item["micro_batches"][micro]
                                        for item in row["ranks"] for r in item["physical_ranks"]}
                                routed[key] = self._cost_routing(group, batches_by_micro[micro])
                            routing = routed[key][rank]
                        route_shape = tuple(routing["expert_tokens"]) if routing else ()
                        # Sequence-parallel visual injection can differ across TP positions.
                        tp_position = 0
                        if self.model.get("vision_config") and self.parallel["sequence_parallel"]:
                            members = self.parallel["groups"][self.parallel["by_rank"][str(rank)]["tp"]]
                            tp_position = members.index(rank)
                        signature = training, role, tp_position, route_shape, _cost_batch_signature(batch)
                        if signature not in seen:
                            seen.add(signature)
                            self._micro(graph, micro, batch, routing, training=training, role=role)
                    if training:
                        graph.keys.update(dict.fromkeys(self._optimizer_cost_keys(rank, first=first).values()))
        return tuple(graph.keys)

    def _cost_routing(self, group, batches):
        """EP-local expert counts only; communication matrices are not cost inputs."""
        p, m = self.parallel, self.model
        members, experts = p["groups"][group], m["experts"]
        local_experts = experts // p["ep"]
        tokens = [batches[rank]["execution_tokens"] // p["tp"] if p["sequence_parallel"]
                  else batches[rank]["execution_tokens"] for rank in members]
        counts = [divmod(count * m["top_k"], experts) for count in tokens]
        result = {}
        for index, rank in enumerate(members):
            assignments = [sum(count + (expert < remainder) for count, remainder in counts)
                           for expert in range(index * local_experts, (index + 1) * local_experts)]
            result[rank] = dict(expert_tokens=[count * p["tp"] for count in assignments],
                local_assignments=tokens[index] * m["top_k"], received=sum(assignments),
                uniform=False, matrix=())
        return result

    def _routing(self, entries, micro, rank):
        if not self.model["experts"]:
            return None
        p, experts, topk = self.parallel, self.model["experts"], self.model["top_k"]
        group = p["groups"][p["by_rank"][str(rank)]["ep"]]
        by_rank = {r: entry["micro_batches"][micro] for entry in entries for r in entry["physical_ranks"]}
        rows = []
        for member in group:
            tokens = by_rank[member]["execution_tokens"] // p["tp"] if p["sequence_parallel"] else by_rank[member]["execution_tokens"]
            count, remainder = divmod(tokens * topk, experts)
            rows.append([count + (e < remainder) for e in range(experts)])
        local_experts = experts // p["ep"]
        matrix = tuple(tuple(sum(row[e * local_experts:(e + 1) * local_experts]) for e in range(p["ep"])) for row in rows)
        index = group.index(rank)
        counts = [sum(row[e] for row in rows) * p["tp"] for e in range(index * local_experts, (index + 1) * local_experts)]
        uniform = all(value == matrix[0][0] for row in matrix for value in row)
        return dict(matrix=matrix, uniform=uniform, local_assignments=sum(matrix[index]),
            received=sum(row[index] for row in matrix), expert_tokens=counts)

    @staticmethod
    def bind_costs(tasks, costs):
        result = []
        for task in tasks:
            try:
                duration = costs[task.cost_key] if task.kind == "compute" else 0
            except KeyError as exc:
                raise CoverageMissing(f"No compute cost for {task.cost_key}") from exc
            if task.kind == "compute" and (type(duration) is not int or duration <= 0):
                raise ValueError("Megatron compute costs must be positive nanoseconds")
            result.append(Operation(task.task_id, task.kind, task.rank, duration, task.depends_on,
                communication_bytes=task.communication_bytes, communication_group=task.communication_group,
                peer_bytes=task.peer_bytes, state=task.state, optimizer_step=task.optimizer_step,
                memory_bytes=task.memory_bytes, transfer_path=task.transfer_path))
        return tuple(result)

    def _column_forward(self, g, p, t, out, hidden, *, after=()):
        sp, tp = self.parallel["sequence_parallel"], self.parallel["tp"]
        ready = g.collective(p + "/input_gather", "all_gather", t // tp * hidden * 2, "tp", after=after) if sp else None
        return g.compute(p, "gemm_nt", (t, out // tp, hidden), after=(*after, ready))

    def _row_forward(self, g, p, t, out, incoming):
        ready = g.compute(p, "gemm_nt", (t, out, incoming // self.parallel["tp"]))
        return g.collective(p + "/output_reduce", "reduce_scatter" if self.parallel["sequence_parallel"] else "all_reduce",
            t * out * 2, "tp", after=(ready,))

    def _linear_backward(self, g, p, t, out, incoming, *, after=()):
        dgrad = g.compute(p + "/dgrad", "gemm_nn", (t, incoming, out), after=after)
        g.compute(p + "/wgrad", "gemm_tn", (out, incoming, t))
        return dgrad

    def _column_backward(self, g, p, t, out, incoming, *, after=()):
        tp, sp = self.parallel["tp"], self.parallel["sequence_parallel"]
        gathered = g.collective(p + "/saved_input_gather", "all_gather", t // tp * incoming * 2,
            "tp", after=after) if sp else None
        dgrad = g.compute(p + "/dgrad", "gemm_nn", (t, incoming, out // tp), after=after)
        reduced = g.collective(p + "/input_grad_reduce", "reduce_scatter" if sp else "all_reduce",
            t * incoming * 2, "tp", after=(dgrad,))
        # Native dgrad communication overlaps the following weight-gradient GEMM.
        g.compute(p + "/wgrad", "gemm_tn", (out // tp, incoming, t), after=(gathered,))
        return reduced

    def _row_backward(self, g, p, t, out, incoming, *, after=()):
        tp, sp = self.parallel["tp"], self.parallel["sequence_parallel"]
        gathered = g.collective(p + "/output_grad_gather", "all_gather", t // tp * out * 2,
            "tp", after=after) if sp else None
        return self._linear_backward(g, p, t, out, incoming // tp, after=(*after, gathered))

    def _attention(self, g, p, batch, *, backward=False, after=()):
        m, tp = self.model, self.parallel["tp"]
        t, h, d = batch["execution_tokens"], m["hidden_size"], m["head_dim"]
        q, k = m["attention_heads"] * d, m["kv_heads"] * d
        local = t // tp if self.parallel["sequence_parallel"] else t
        shape = (t, m["attention_heads"] // tp, m["kv_heads"] // tp, d)
        if backward:
            self._row_backward(g, p + "/projection", t, h, q, after=after)
            g.compute(p + "/attention", "flash_attention_varlen_backward", shape, lengths=batch["execution_lengths"])
            g.compute(p + "/rope", "rope_backward", shape)
            if m["qk_norm"]:
                g.compute(p + "/q_norm", "rms_norm_backward", (t * m["attention_heads"] // tp, d))
                g.compute(p + "/k_norm", "rms_norm_backward", (t * m["kv_heads"] // tp, d))
            ready = self._column_backward(g, p + "/qkv", t, q + 2 * k, h, after=(g.compute_tail,))
            g.compute(p + "/norm", "rms_norm_backward", (local, h), after=(ready,))
            return g.compute(p + "/residual", "add", (local, h))
        first = g.compute(p + "/norm", "rms_norm", (local, h), after=after)
        self._column_forward(g, p + "/qkv", t, q + 2 * k, h, after=(first,))
        if m["qk_norm"]:
            g.compute(p + "/q_norm", "rms_norm", (t * m["attention_heads"] // tp, d))
            g.compute(p + "/k_norm", "rms_norm", (t * m["kv_heads"] // tp, d))
        g.compute(p + "/rope", "rope", shape)
        g.compute(p + "/attention", "flash_attention_varlen", shape, lengths=batch["execution_lengths"])
        ready = self._row_forward(g, p + "/projection", t, h, q)
        return first, g.compute(p + "/residual", "add", (local, h), after=(ready,))

    def _dense_mlp(self, g, p, t, routing=None, *, backward=False, after=()):
        h, f, tp = self.model["hidden_size"], self.model["intermediate_size"], self.parallel["tp"]
        if backward:
            self._row_backward(g, p + "/down", t, h, f, after=after)
            g.compute(p + "/multiply", "multiply_backward", (t, f // tp))
            g.compute(p + "/silu", "silu_backward", (t, f // tp))
            return self._column_backward(g, p + "/gate_up", t, 2 * f, h, after=(g.compute_tail,))
        self._column_forward(g, p + "/gate_up", t, 2 * f, h, after=after)
        g.compute(p + "/silu", "silu", (t, f // tp))
        g.compute(p + "/multiply", "multiply", (t, f // tp))
        return self._row_forward(g, p + "/down", t, h, f)

    def _moe(self, g, p, t, routing, *, backward=False, after=()):
        m, tp = self.model, self.parallel["tp"]
        h, f, experts, topk = m["hidden_size"], m["intermediate_size"], m["experts"], m["top_k"]
        local = t // tp if self.parallel["sequence_parallel"] else t
        outgoing, received = routing["local_assignments"], routing["received"]
        matrix = routing["matrix"]
        def exchange(name, size, transpose, dependency):
            if routing['uniform']:
                return g.collective(p + "/" + name, "all_to_all", routing['local_assignments'] * size,
                    "ep", after=(dependency,))
            counts = tuple(zip(*matrix)) if transpose else matrix
            values = tuple(tuple(v * size for v in row) for row in counts)
            return g.collective(p + "/" + name, "all_to_all", 0, "ep", after=(dependency,), matrix=values)
        if not backward:
            g.compute(p + "/gate", "gemm_nt", (local, experts, h), after=after)
            ready = g.compute(p + "/route", "moe_route", (local, experts, topk), dtype="fp32")
            ready = g.collective(p + "/routing_counts", "all_gather", experts * 8, "tp_ep", after=(ready,))
            path = self.source["transfer_paths"][str(g.rank)]
            metadata = []
            for name, count in (("expert_counts", experts // self.parallel["ep"]),
                    ("input_splits", self.parallel["ep"]), ("output_splits", self.parallel["ep"]),
                    ("tp_splits", tp)):
                metadata.append(g.transfer(p + "/metadata/" + name, count * 8, path,
                    after=(metadata[-1] if metadata else ready,), blocking=False))
        else:
            ready = next((x for x in after if x), g.compute_tail)
        ready = g.compute(p + "/permute", "moe_permute", (local, experts, topk, h), after=(ready,))
        if not backward:
            # The CPU consumes splits before dispatch, while permutation stays live.
            g.host(p + "/metadata_ready", after=metadata)
        ready = exchange("dispatch", h * 2, False, ready)
        if not backward:
            ready = exchange("probabilities", 4, False, ready)
        gathered = g.collective(p + "/expert_input_gather", "all_gather", received * h * 2, "tp", after=(ready,))
        if not backward:
            gathered = g.collective(p + "/expert_probability_gather", "all_gather", received * 4, "tp", after=(gathered,))
        lengths = tuple(n for n in routing["expert_tokens"] if n)
        total = sum(lengths)
        if total and len(routing["expert_tokens"]) > 1:
            chunks = tuple(count // tp for _ in range(tp) for count in routing["expert_tokens"])
            gathered = g.compute(p + "/expert_sort", "moe_chunk_sort", (total, h, len(chunks)),
                                 lengths=chunks, after=(gathered,))
        if total:
            def grouped(name, kind, out, incoming, *, after=()):
                return g.compute(p + "/experts/" + name, "grouped_gemm_" + kind,
                    (len(lengths), out, incoming), lengths=lengths, after=after)
            if backward:
                grouped("down/dgrad", "nn", f // tp, h, after=(gathered,))
                grouped("down/wgrad", "tn", h, f // tp)
                g.compute(p + "/experts/probability_weight", "multiply_backward", (total, f // tp))
                g.compute(p + "/experts/multiply", "multiply_backward", (total, f // tp))
                g.compute(p + "/experts/silu", "silu_backward", (total, f // tp))
                grouped("gate_up/dgrad", "nn", h, 2 * f // tp)
                grouped("gate_up/wgrad", "tn", 2 * f // tp, h)
            else:
                grouped("gate_up", "nt", 2 * f // tp, h, after=(gathered,))
                g.compute(p + "/experts/silu", "silu", (total, f // tp))
                g.compute(p + "/experts/multiply", "multiply", (total, f // tp))
                g.compute(p + "/experts/probability_weight", "multiply", (total, f // tp))
                grouped("down", "nt", h, f // tp)
        if total and len(routing["expert_tokens"]) > 1:
            chunks = tuple(count // tp for count in routing["expert_tokens"] for _ in range(tp))
            g.compute(p + "/expert_unsort", "moe_chunk_sort", (total, h, len(chunks)), lengths=chunks)
        ready = g.collective(p + "/expert_output_reduce", "reduce_scatter", received * tp * h * 2,
            "tp", after=(g.compute_tail, gathered))
        if backward:
            ready = g.collective(p + "/expert_probability_grad_reduce", "reduce_scatter", received * tp * 4,
                "tp", after=(ready,))
            ready = exchange("probability_gradients", 4, True, ready)
        ready = exchange("combine", h * 2, True, ready)
        ready = g.compute(p + "/unpermute", "moe_unpermute", (local, experts, topk, h), after=(ready,))
        if backward:
            g.compute(p + "/route", "moe_route_backward", (local, experts, topk), dtype="fp32")
            self._linear_backward(g, p + "/gate", local, experts, h)
            ready = g.compute_tail
        return ready

    def _layer_forward(self, g, p, batch, routing):
        first, ready = self._attention(g, p + "/attention", batch)
        t, h, tp = batch["execution_tokens"], self.model["hidden_size"], self.parallel["tp"]
        local = t // tp if self.parallel["sequence_parallel"] else t
        g.compute(p + "/mlp_norm", "rms_norm", (local, h), after=(ready,))
        mlp = self._moe if self.model["experts"] else self._dense_mlp
        ready = mlp(g, p + "/mlp", t, routing, after=(g.compute_tail,))
        return first, g.compute(p + "/residual", "add", (local, h), after=(ready,))

    def _vision(self, g, prefix, batch, after):
        if "vision_config" not in self.model or not batch.get("media"):
            return None
        config, tp = self.model["vision_config"], self.parallel["tp"]
        input_work = vision_input_work(batch, config)
        try:
            path = self.source["transfer_paths"][str(g.rank)]
        except KeyError as exc:
            raise CoverageMissing(f"No visual input transfer path for rank {g.rank}") from exc
        ready = g.transfer(prefix + "/vision/input/h2d", input_work["transfer_bytes"], path, after=after)
        # The native patch embed casts the full local pixel tensor before TP projection.
        ready = g.compute(prefix + "/vision/input/cast", "gpu_cast_fp32_bf16",
            (input_work["pixel_elements"], 1), dtype="fp32", after=(ready,))
        grids = [item["grid_thw"] for item in batch["media"]]
        result = vision_graph(config, grids, tp=tp)
        call = prefix + "/vision"
        for index, operator in enumerate(result["operators"]):
            metadata = {"call": g.prefix + "/" + call, "operator": operator}
            if index == 0:
                metadata["graph"] = result
            ready = g.compute(call + "/" + operator.name, operator.kernel, operator.shape,
                dtype=operator.dtype, lengths=operator.lengths, after=(ready,),
                vision_metadata=metadata)
            if operator.all_reduce_bytes:
                ready = g.collective(call + "/" + operator.name + "/tp_reduce", "all_reduce",
                    operator.all_reduce_bytes, "tp", after=(ready,))
        visual = sum(sum(span[1] for span in item["token_spans"]) for item in batch["media"])
        if visual != result["merged_tokens"]:
            raise StateConflict("Media token spans differ from actual vision patch merging")
        cost = vision_language_keys(tokens=batch["execution_tokens"], visual_tokens=visual,
            hidden_size=self.model["hidden_size"], levels=len(config["deepstack_visual_indexes"]), implementation="megatron")
        local_tokens, local_visual = batch["execution_tokens"], visual
        if self.parallel["sequence_parallel"]:
            members = self.parallel["groups"][self.parallel["by_rank"][str(g.rank)]["tp"]]
            local_tokens //= tp
            start = members.index(g.rank) * local_tokens
            local_visual = sum(max(0, min(start + local_tokens, offset + count) - max(start, offset))
                for offset, count in batch["visual_token_spans"])
        local = vision_language_keys(tokens=local_tokens, visual_tokens=local_visual,
            hidden_size=self.model["hidden_size"], levels=len(config["deepstack_visual_indexes"]), implementation="megatron")
        return dict(cost, ready=ready, levels=len(config["deepstack_visual_indexes"]), visual_tokens=visual,
            deepstack_add=local["deepstack_add"], deepstack_backward=local["deepstack_backward"])

    @staticmethod
    def _vision_language(g, prefix, keys, *, after=(), feature=None):
        ready = next((parent for parent in after if parent), g.compute_tail)
        for index, (kernel, dtype, shape, lengths) in enumerate(keys):
            ready = g.compute(f"{prefix}/op{index}", kernel, shape, dtype=dtype, lengths=lengths, after=(ready,),
                              vision_metadata={"consume": feature} if feature is not None else None)
        return ready

    def _micro(self, g, micro, batch, routing, *, training, role, after=()):
        m, tp = self.model, self.parallel["tp"]
        t, h, v = batch["execution_tokens"], m["hidden_size"], m["padded_vocab_size"]
        local = t // tp if self.parallel["sequence_parallel"] else t
        p = f"micro{micro}"
        vision = self._vision(g, p, batch, after)
        first = g.compute(p + "/embedding", "embedding", (t, v // tp, h), after=(*after, vision["ready"] if vision else None))
        ready = g.collective(p + "/embedding_reduce", "reduce_scatter" if self.parallel["sequence_parallel"] and not vision else "all_reduce",
            t * h * 2, "tp", after=(first,))
        if vision:
            ready = self._vision_language(g, p + "/visual_embedding", vision["prepare"], after=(ready,), feature="merger")
        g.compute(p + "/positions", "rotary_embedding", (t, m["head_dim"]), after=(ready,))
        layers = []
        for layer in range(m["layers"]):
            boundary = self._layer_forward(g, p + f"/layer{layer}", batch, routing)
            if vision and layer < vision["levels"]:
                end = self._vision_language(g, p + f"/vision/deepstack{layer}/inject", vision["deepstack_add"], feature=f"deepstack{layer}")
                boundary = boundary[0], end
            layers.append(boundary)
        g.compute(p + "/final_norm", "rms_norm", (local, h))
        value = m["head"]["kind"] == "value"
        output_count = local if value else t * (v // tp)
        if value:
            head = g.compute(p + "/head", "gemm_nt", (local, 1, h))
            head_output = g.compute(p + "/head_output_cast", "gradient_cast_bf16_fp32", (output_count,), dtype="fp32")
            ready = g.collective(p + "/values_gather", "all_gather", local * 4, "tp", after=(head_output,)) if self.parallel["sequence_parallel"] else head_output
        else:
            head = self._column_forward(g, p + "/head", t, v, h, after=(g.compute_tail,))
            # Float16Module returns FP32 logits; the value head casts locally
            # before gathering. Both paths retain BF16 GEMMs and gradients.
            head_output = g.compute(p + "/head_output_cast", "gradient_cast_bf16_fp32", (output_count,), dtype="fp32")
            g.host(p + "/temperature_ready", after=(head_output,))
            ready = g.compute(p + "/temperature", "temperature_scale", (t, v // tp), dtype="fp32")
            if role == "old_log_prob":
                clone = g.compute(p + "/logits_clone", "tensor_copy", (output_count,), dtype="fp32", after=(ready,))
                ready = g.compute(p + "/entropy", "entropy_from_logits", (t, v // tp), dtype="fp32", after=(ready,))
                for name in ("max", "sum", "weighted_sum"):
                    ready = g.collective(p + "/entropy_" + name, "all_reduce", t * 4, "tp", after=(ready,))
            ready = g.compute(p + "/logprob", "vocab_parallel_cross_entropy", (t, v // tp), dtype="fp32", after=(ready,))
            for name in ("max", "sum", "target"):
                ready = g.collective(p + "/logprob_" + name, "all_reduce", t * 4, "tp", after=(ready,))
            if role == "old_log_prob":
                g.interval(clone, ready, "entropy_logits", output_count * 4)
        if training:
            loss = "value_loss" if value else ("grpo_kl_loss" if self.settings["use_kl_loss"] else "grpo_policy_loss")
            shape = (len(batch["sample_ids"]), batch["max_response_length"]) if value else (batch["response_tokens"],)
            g.compute(p + "/loss", loss, shape, dtype="fp32", after=(ready,))
            g.compute(p + "/loss_backward", loss + "_backward", shape, dtype="fp32")
            if value:
                g.compute(p + "/head_gradient_cast", "gpu_cast_fp32_bf16", (output_count, 1), dtype="fp32")
                self._linear_backward(g, p + "/head_backward", local, 1, h)
                ready = g.compute_tail
            else:
                g.compute(p + "/logprob_backward", "vocab_parallel_cross_entropy_backward", (t, v // tp), dtype="fp32")
                g.compute(p + "/temperature_backward", "temperature_scale", (t, v // tp), dtype="fp32")
                g.compute(p + "/head_gradient_cast", "gpu_cast_fp32_bf16", (output_count, 1), dtype="fp32")
                ready = self._column_backward(g, p + "/head_backward", t, v, h, after=(g.compute_tail,))
            head_end = g.compute_tail
            g.compute(p + "/final_norm_backward", "rms_norm_backward", (local, h), after=(ready,))
            mlp = self._moe if m["experts"] else self._dense_mlp
            for layer in reversed(range(m["layers"])):
                prefix = p + f"/layer{layer}"
                if self.settings["gradient_checkpointing"]:
                    recomputed = self._layer_forward(g, prefix + "/recompute", batch, routing)
                    if vision and layer < vision["levels"]:
                        self._vision_language(g, prefix + f"/recompute/vision/deepstack{layer}/inject",
                                              vision["deepstack_add"], feature=f"deepstack{layer}")
                if vision and layer < vision["levels"]:
                    self._vision_language(g, prefix + "/backward/visual_gradient", vision["deepstack_backward"])
                ready = mlp(g, prefix + "/backward/mlp", t, routing, backward=True, after=(g.compute_tail,))
                g.compute(prefix + "/backward/mlp_norm", "rms_norm_backward", (local, h), after=(ready,))
                last = self._attention(g, prefix + "/backward/attention", batch, backward=True)
                saved = local * h * 2 if self.settings["gradient_checkpointing"] else self._saved_bytes(batch, routing)
                g.interval(layers[layer][0], last, "saved", saved)
                if self.settings["gradient_checkpointing"]:
                    g.interval(recomputed[0], last, "recomputed_saved", self._saved_bytes(batch, routing))
            ready = g.collective(p + "/embedding_grad_gather", "all_gather", local * h * 2,
                "tp", after=(g.compute_tail,)) if self.parallel["sequence_parallel"] else g.compute_tail
            if vision:
                ready = self._vision_language(g, p + "/visual_gradient_mask", vision["backward_mask"], after=(ready,))
            last = g.compute(p + "/embedding_backward", "embedding_backward", (t, v // tp, h), after=(ready,))
        else:
            last = g.compute(p + "/output_materialize", "tensor_copy", (batch["response_tokens"],), dtype="fp32", after=(ready,))
            head_end = last
        g.interval(first, last, "hidden", local * h * 6)
        g.interval(head, head_output, "head_bf16_output", output_count * 2)
        g.interval(head_output, head_end, "head_output", (t if value else output_count) * 4)
        for begin, end in layers:
            g.interval(begin, end, "layer_workspace", self._workspace_bytes(batch, routing))

    def _saved_bytes(self, batch, routing):
        m, tp = self.model, self.parallel["tp"]
        t, h, f = batch["execution_tokens"], m["hidden_size"], m["intermediate_size"]
        local = t // tp if self.parallel["sequence_parallel"] else t
        mlp_tokens = sum(routing["expert_tokens"]) if routing else t
        return local * h * 8 + t * (m["attention_heads"] + 2 * m["kv_heads"]) * m["head_dim"] // tp * 4 + mlp_tokens * f // tp * 8

    def _workspace_bytes(self, batch, routing):
        t, h, f = batch["execution_tokens"], self.model["hidden_size"], self.model["intermediate_size"]
        tp = self.parallel["tp"]
        mlp_tokens = sum(routing["expert_tokens"]) if routing else t
        return max(t * h * 4, mlp_tokens * f // tp * 6)

    def _optimizer_cost_keys(self, rank, *, first):
        categories = [info for info in self.layout.by_rank[rank].values() if info["trainable"]]
        dtypes = self.settings["state_dtypes"]
        sizes = {name: 2 if dtype == "bf16" else 4 for name, dtype in dtypes.items()}
        count = sum(info["optimizer_numel"] for info in categories)
        parameters = sum(info["parameters"] for info in categories)
        keys = {"norm": ("grad_norm", dtypes["gradient"], (count, parameters), ()),
                "clip": ("grad_clip", dtypes["gradient"], (count, parameters), ())}
        if first:
            keys["init"] = ("init_optimizer_moments", "fp32", (count, parameters, sizes["exp_avg"], sizes["exp_avg_sq"]), ())
            if self.settings["precision_aware_optimizer"]:
                keys["master_init"] = ("gradient_cast_bf16_fp32", "fp32", (count,), ())
        keys["adamw"] = ("adamw", "fp32", (count, parameters, sizes["gradient"], sizes["exp_avg"], sizes["exp_avg_sq"]), ())
        keys["cast"] = ("gpu_cast_fp32_bf16", "fp32", (count, parameters), ())
        keys["zero_grad"] = ("gradient_zero", dtypes["gradient"], (sum(info["buffer_numel"] for info in categories),), ())
        return keys

    def _optimizer(self, g, *, first):
        keys = self._optimizer_cost_keys(g.rank, first=first)
        def compute(name, **kwargs):
            kernel, dtype, shape, lengths = keys[name]
            return g.compute("optimizer/" + name, kernel, shape, dtype=dtype, lengths=lengths, **kwargs)
        ready = g.compute_tail
        dtypes = self.settings["state_dtypes"]
        sizes = {name: 2 if dtype == "bf16" else 4 for name, dtype in dtypes.items()}
        categories = {name: info for name, info in self.layout.by_rank[g.rank].items() if info["trainable"]}
        def views(*kinds):
            return tuple(self.layout.view(g.rank, kind, category) for category in categories for kind in kinds)
        for category, info in categories.items():
            ready = g.collective("grad_sync/" + category,
                "reduce_scatter" if self.settings["use_distributed_optimizer"] else "all_reduce",
                info["buffer_numel"] * sizes["gradient"], "expert_dp" if category == "expert" else "dp", after=(ready,),
                state=NodeState(write_views=(self.layout.view(g.rank, "gradient", category),)))
        sequence = sum(p["numel"] for c in categories.values() for p in c["tensors"] if p["sequence_parallel"])
        if not self.parallel["sequence_parallel"]:
            sequence = sum(p["numel"] for c in categories.values() for p in c["tensors"]
                if ".q_norm." in p["name"] or ".k_norm." in p["name"])
        if sequence:
            ready = g.collective("sequence_parameter_grads", "all_reduce", sequence * sizes["gradient"], "tp", after=(ready,))
        compute("norm", after=(ready,),
            state=NodeState(read_views=views("gradient")))
        ready = g.collective("optimizer/norm_reduce", "all_reduce", 4, "dp", after=(g.compute_tail,))
        ready = g.collective("optimizer/norm_tp", "all_reduce", 4, "tp", after=(ready,))
        compute("clip", after=(ready,),
            state=NodeState(write_views=views("gradient")))
        if first:
            compute("init",
                state=self.layout.optimizer_initialization(g.rank, g.prefix + "/optimizer/init"))
            if self.settings["precision_aware_optimizer"]:
                compute("master_init",
                    state=NodeState(read_views=views("parameter"), write_views=views("master")))
        compute("adamw",
            state=NodeState(read_views=views("gradient", "master", "exp_avg", "exp_avg_sq"),
                write_views=views("master", "exp_avg", "exp_avg_sq")))
        ready = compute("cast",
            state=NodeState(read_views=views("master"), write_views=views("parameter")))
        if self.settings["use_distributed_optimizer"]:
            for category, info in categories.items():
                ready = g.collective("parameter_sync/" + category, "all_gather", info["buffer_numel"] // len(self.parallel["groups"][info["dp_group"]]) * sizes["parameter"],
                    "expert_dp" if category == "expert" else "dp", after=(ready,))
        compute("zero_grad", after=(ready,),
            state=NodeState(write_views=views("gradient")))
        g.tasks[-1] = replace(g.tasks[-1], optimizer_step=0)


def _bind_role(tasks, costs, preparation):
    operations = MegatronOperatorWorkload.bind_costs(tasks, costs)
    hosts, result = {}, []
    for task, op in zip(tasks, operations):
        if task.kind == "host":
            parents = tuple(dict.fromkeys((*op.depends_on, hosts.get(op.rank))))
            result.append(replace(op, duration_ns=preparation[task.kernel] if preparation and task.kernel else 0,
                depends_on=tuple(p for p in parents if p)))
            hosts[op.rank] = op.operation_id
            continue
        name = op.operation_id + "/host_submit"
        parents = (hosts[op.rank],) if op.rank in hosts else ()
        transaction = {"init_optimizer_moments": "optimizer_state_prepare",
                       "adamw": "optimizer_workspace_prepare"}.get(task.kernel, "operator_submit")
        result.append(Operation(name, "host", op.rank, preparation[transaction] if preparation else 0, parents))
        hosts[op.rank] = name
        result.append(replace(op, depends_on=(*op.depends_on, name)))
        # Real verl reads the global token count and detached loss on CPU.
        # Only future submissions wait; GPU work already submitted stays live.
        if (task.task_id.endswith("/output_materialize")
                or task.kernel in ("grpo_kl_loss", "grpo_policy_loss", "value_loss", "grad_clip")):
            name = op.operation_id + "/cpu_value_ready"
            result.append(Operation(name, "host", op.rank, 0, (op.operation_id, hosts[op.rank])))
            hosts[op.rank] = name
    return result


def _check_samples(row, expected, samples, *, ordered):
    ids = tuple(s for entry in row["ranks"] for s in entry["sample_ids"])
    mismatch = ids != tuple(expected) if ordered else sorted(ids) != sorted(expected)
    if mismatch:
        raise StateConflict("Megatron source sample membership differs from workload")
    for entry in row["ranks"]:
        for batch in entry["micro_batches"]:
            lengths = [samples[s].request.prompt_tokens + samples[s].output_tokens for s in batch["sample_ids"]]
            if lengths != batch["sequence_lengths"]:
                raise StateConflict("Megatron source token lengths differ from workload")
            expected_media = [(m.media_id, m.kind, m.grid_thw, m.token_spans)
                for sample in batch["sample_ids"] for m in samples[sample].request.media]
            actual_media = [(m["media_id"], m["kind"], tuple(m["grid_thw"]), tuple(tuple(s) for s in m["token_spans"]))
                for m in batch.get("media", ())]
            if actual_media != expected_media:
                raise StateConflict("Megatron source media differs from workload")


class MegatronTrainingModel:
    def __init__(self, workload, costs, cost_provenance, *, preparation_delays_ns=None, role_io_delays_ns=None):
        self.workload, self.costs, self.cost_provenance = workload, costs, cost_provenance
        self.layout = workload.layout
        self.role_io_delays_ns = role_io_delays_ns
        self.preparation = preparation_delays_ns

    def prepare(self, command, outcomes, samples):
        expected = "update_critic" if self.workload.component == "critic" else "update"
        if command.role != expected or command.component != self.workload.component:
            raise StateConflict("Megatron training component differs from command")
        operations, previous = [], {}
        for step_index, step in enumerate(command.steps):
            index = next((i for i, s in enumerate(self.workload.source["steps"])
                if (s["round_id"], s["epoch_id"], s["minibatch_id"]) == (command.round_id, step.epoch_id, step.minibatch_id)), None)
            if index is None:
                raise CoverageMissing("Megatron optimizer step was not prepared by verl")
            _check_samples(self.workload.source["steps"][index], step.sample_ids, samples, ordered=True)
            for op in _bind_role(self.workload.tasks(index), self.costs, self.preparation):
                if not op.depends_on and op.rank in previous:
                    op = replace(op, depends_on=(previous[op.rank],))
                if op.optimizer_step is not None:
                    op = replace(op, optimizer_step=step_index)
                    previous[op.rank] = op.operation_id
                operations.append(op)
        if self.role_io_delays_ns is not None:
            operations = add_role_io(operations, self.role_io_delays_ns, forward=False)
        return (ExecutionPlan(command, tuple(operations), (), (), (), self.cost_provenance),)


class MegatronForwardModel:
    def __init__(self, workload, costs, cost_provenance, *, role, preparation_delays_ns=None, role_io_delays_ns=None):
        self.workload, self.costs, self.cost_provenance, self.role = workload, costs, cost_provenance, role
        self.layout = MegatronStorageLayout(workload.source, reference=role == "reference")
        self.role_io_delays_ns = role_io_delays_ns
        self.preparation = preparation_delays_ns

    def parameter_allocations(self):
        return self.layout.parameter_allocations() if self.role == "reference" else ()

    def prepare(self, command, outcomes, samples):
        if command.role != self.role:
            raise StateConflict("Megatron forward role differs from command")
        row = next(r for r in self.workload.source["forwards"] if (r["round_id"], r["role"]) == (command.round_id, self.role))
        _check_samples(row, command.sample_ids, samples, ordered=False)
        operations = _bind_role(self.workload.forward_tasks(command.round_id, self.role), self.costs, self.preparation)
        if self.role_io_delays_ns is not None:
            operations = add_role_io(operations, self.role_io_delays_ns, forward=True)
        return (ExecutionPlan(command, tuple(operations), (), (), (), self.cost_provenance),)
