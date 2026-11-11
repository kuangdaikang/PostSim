"""Request-local vision execution/cache on the native serving batch schedule."""
from collections import defaultdict
import math

from .contracts import Command, ExecutionPlan, NodeState, Operation
from .errors import CoverageMissing, StateConflict, Unsupported
from .execution import execute_plan
from .frozen_components import vision_input_work
from .vision import vision_graph, vision_language_keys


class MediaInputs:
    """Upload processed CPU media once to the TP ranks selected by routing."""
    def __init__(self, generation, costs, transfer_paths):
        self.generation, self.costs, self.paths = generation, costs, transfer_paths
        self.source_view = None
        self.views, self.records, self.round_peak_bytes = [], [], {}

    @property
    def storage(self):
        return self.generation.storage

    def _release(self, view):
        allocation = self.storage.views[view]
        self.storage.unbind(view)
        self.storage.release(allocation)

    def prepare(self, command, assignments):
        operations, sources, records = [], [], []
        try:
            for instance, outcomes in assignments.items():
                for outcome in outcomes:
                    for media in outcome.request.media:
                        work = vision_input_work({'media': [{'grid_thw': media.grid_thw}]}, self.generation.vision_config)
                        prefix = f'{self.generation.view_prefix}:{command.command_id}:media:{outcome.request.sample_id}:{media.media_id}'
                        source = self.source_view(outcome.request, media) if self.source_view else None
                        if source is None:
                            source = prefix + ':cpu'
                            self.storage.allocate(source, 'cpu:0', work['fp32_bytes'])
                            self.storage.bind(source, source)
                            sources.append(source)
                        grid = prefix + ':grid'
                        self.storage.allocate(grid, 'cpu:0', work['grid_bytes'])
                        self.storage.bind(grid, grid)
                        sources.append(grid)
                        if source not in self.storage.views:
                            raise StateConflict(f'Policy media is not ready: {source}')
                        for rank in self.generation.instance_ranks[instance]:
                            gpu, fp32 = prefix + f':r{rank}:bf16', prefix + f':r{rank}:fp32'
                            gpu_grid = prefix + f':r{rank}:grid'
                            upload, cast = fp32 + '/h2d', gpu + '/cast'
                            operations.append(Operation(upload, 'transfer', rank, 0,
                                memory_bytes=work['transfer_bytes'], transfer_path=tuple(self.paths[str(rank)]),
                                state=NodeState(memory=((fp32,f'gpu:{rank}',work['fp32_bytes']),
                                                        (gpu_grid,f'gpu:{rank}',work['grid_bytes'])),
                                    read_views=(source,grid), completed_bindings=((fp32,fp32),(gpu_grid,gpu_grid)))))
                            cost = self.costs[('gpu_cast_fp32_bf16','fp32',(work['pixel_elements'],1),())]
                            operations.append(Operation(cast, 'compute', rank, cost, (upload,), state=NodeState(
                                memory=((gpu,f'gpu:{rank}',work['bf16_bytes']),), write_views=(fp32,),
                                released_views=(fp32,), completed_bindings=((gpu,gpu),))))
                            self.views.extend((gpu,gpu_grid))
                            records.append(dict(instance_id=instance,rank=rank,sample_id=outcome.request.sample_id,
                                media_id=media.media_id,transfer_bytes=work['transfer_bytes'],
                                fp32_bytes=work['fp32_bytes'],bf16_bytes=work['bf16_bytes'],cast_ns=cost))
            if not operations:
                return
            start = self.generation.backend.now_ns
            peak = self.round_peak_bytes.setdefault(command.round_id, {})
            def observe(event, state):
                for device in self.storage.capacities:
                    peak[device] = max(peak.get(device,0), self.storage.used(device))
            prepared = Command(command.command_id + '.media_input', 'media_input', command.round_id, command.sample_ids,
                               command.input_version)
            plan = ExecutionPlan(prepared, tuple(operations), (), (), (), 'Processed CPU pixels/grid, TP-local upload and cast')
            execute_plan(self.generation.backend, self.storage, plan, observe)
            self.records.append(dict(command_id=command.command_id,round_id=command.round_id,start_ns=start,
                end_ns=self.generation.backend.now_ns,inputs=records,
                transfer_bytes=sum(record['transfer_bytes'] for record in records)))
        except Exception:
            self.finish()
            raise
        finally:
            for source in sources:
                self._release(source)

    def finish(self):
        for view in self.views:
            if view in self.storage.views:
                self._release(view)
        self.views.clear()

    def report(self):
        return dict(records=self.records,round_peak_bytes=self.round_peak_bytes,
            scope='Processed FP32 CPU pixels and int64 grids upload to each routed TP rank, then BF16 cast. All routed inputs are prepared at generate entry, creating an explicit DP preparation barrier; BF16 pixels and grids remain through the call. This conservatively advances residency and omits interleaving uploads with independent replica computation. CPU processing is outside this boundary; encoder workspace excludes these inputs.')


class VisionRequests:
    def __init__(self, generation, instance_id, costs, config, budget):
        self.generation, self.instance_id, self.costs = generation, instance_id, costs
        self.config, self.budget = config, budget
        if budget is None:
            raise CoverageMissing("Vision generation needs the native encoder compute/cache token budgets")
        if any(type(budget[key]) is not int or budget[key] < 1 for key in ("compute_tokens", "cache_tokens")):
            raise ValueError("Vision encoder budgets must be positive token counts")
        self.media, self.cache, self.pending, self.workspace = {}, {}, {}, {}
        self.compute_remaining = budget["compute_tokens"]
        self.records, self.peak_cache_bytes = [], 0

    @property
    def memory(self):
        return self.generation.schedulers[self.instance_id].memory

    def register(self, request_id, media):
        self.media[request_id] = media
        if any(self.tokens(item) > min(self.budget["compute_tokens"], self.budget["cache_tokens"]) for item in media):
            raise Unsupported("A media input exceeds the resolved native encoder budget")

    def tokens(self, item):
        return math.prod(item.grid_thw) // self.config["spatial_merge_size"] ** 2

    def hits(self, request_id, start, count):
        return [item for item in self.media.get(request_id, ()) if any(
            offset < start + count and offset + length > start for offset, length in item.token_spans)]

    def begin_batch(self):
        self.compute_remaining = self.budget["compute_tokens"]
        self.pending = {}

    def limit(self, request_id, start, count):
        compute, slots = self.compute_remaining, self.budget["cache_tokens"] - sum(
            self.tokens(item) for item in self.cache.values())
        for item in self.hits(request_id, start, count):
            if (request_id, item.media_id) in self.cache:
                continue
            tokens = self.tokens(item)
            if tokens > compute or tokens > slots:
                first = min(offset for offset, length in item.token_spans if offset + length > start)
                return max(0, first - start)
            compute -= tokens
            slots -= tokens
        return count

    def _allocate(self, name, size):
        from serving.core.block_pool import Device
        self.memory.allocate(size, Device.NPU)
        for rank in self.generation.instance_ranks[self.instance_id]:
            self.generation.storage.allocate(f"{self.generation.view_prefix}:vision:{self.instance_id}:{name}:r{rank}", f"gpu:{rank}", size)
        self.generation._record_peak()

    def _free(self, name, size):
        from serving.core.block_pool import Device
        self.memory.free(size, Device.NPU)
        for rank in self.generation.instance_ranks[self.instance_id]:
            self.generation.storage.release(f"{self.generation.view_prefix}:vision:{self.instance_id}:{name}:r{rank}")

    def cache_bytes(self, item):
        return self.tokens(item) * self.config["out_hidden_size"] * 2 * (1 + len(self.config["deepstack_visual_indexes"]))

    def commit(self, request_id, start, count):
        for item in self.hits(request_id, start, count):
            key = (request_id, item.media_id)
            if key in self.cache:
                continue
            self.compute_remaining -= self.tokens(item)
            self._allocate(f"cache:{request_id}:{item.media_id}", self.cache_bytes(item))
            self.cache[key] = self.pending[key] = item
        self.peak_cache_bytes = max(self.peak_cache_bytes, sum(self.cache_bytes(item) for item in self.cache.values()))

    def preempt(self, request_id):
        for key in list(self.cache):
            if key[0] == request_id:
                self._release(key)

    def _release(self, key):
        item = self.cache.pop(key)
        self.pending.pop(key, None)
        self._free(f"cache:{key[0]}:{key[1]}", self.cache_bytes(item))

    def build_batch(self, batch):
        grouped = defaultdict(list)
        for key, item in self.pending.items():
            grouped[item.kind].append(item)
        tp = self.generation.instances[self.instance_id]["tp_size"]
        calls = []
        for kind, items in grouped.items():
            grids = [item.grid_thw for item in items]
            graph = vision_graph(self.config, grids, tp)
            execution = []
            for op in graph["operators"]:
                cost = self.costs.lookup(op.cost_key)
                execution.append(dict(name=f"{kind}/{op.name}", kernel=op.kernel, dtype=op.dtype,
                    shape=op.shape, sequence_lengths=op.lengths, all_reduce_bytes=op.all_reduce_bytes,
                    gpu_active_ns=cost["duration_ns"], kind=cost["kind"], source=cost["source"]))
            calls.append(dict(grid_thw=grids, tensor_parallel_size=tp, execution=execution,
                gpu_active_ns=sum(event["gpu_active_ns"] for event in execution),
                workspace_bytes=graph["workspace_bytes"], output_bytes=graph["output_bytes"]))
        execution = [event for call in calls for event in call["execution"]]
        visual_tokens = 0
        ends = {}
        for request, start, count in zip(batch.requests, batch.k_list, batch.q_list):
            ends[request.id] = start + count
            for item in self.hits(request.id, start, count):
                if (request.id, item.media_id) not in self.cache:
                    raise StateConflict("Scheduled visual tokens have no encoder output cache")
                visual_tokens += sum(max(0, min(start + count, offset + length) - max(start, offset))
                                     for offset, length in item.token_spans)
        language = None
        if visual_tokens:
            keys = vision_language_keys(tokens=batch.total_len, visual_tokens=visual_tokens,
                hidden_size=self.config["out_hidden_size"], levels=len(self.config["deepstack_visual_indexes"]),
                implementation="vllm")
            language = {stage + "_ns": sum(self.costs[key] for key in keys[stage])
                        for stage in ("prepare", "deepstack_add", "clear")}
        transient = max((call["workspace_bytes"] for call in calls), default=0)
        if transient:
            self._allocate(f"workspace:{batch.batch_id}", transient)
        self.workspace[batch.batch_id] = transient
        batch.vision_execution, batch.vision_language = execution, language
        batch.vision_levels = len(self.config["deepstack_visual_indexes"])
        batch.vision_ends = ends
        batch.vision_metadata = {"new_media": [{"request_id": key[0], "media_id": key[1]} for key in self.pending],
            "visual_tokens": visual_tokens, "encoder_gpu_active_ns": sum(call["gpu_active_ns"] for call in calls),
            "cached_output_bytes": sum(self.cache_bytes(item) for item in self.cache.values()),
            "workspace_bytes": transient, "costs": calls}
        self.records.append({"batch_id": batch.batch_id, "start_ns": batch.batch_time, **batch.vision_metadata})

    def complete(self, batch, finish):
        transient = self.workspace.pop(batch.batch_id)
        if transient:
            self._free(f"workspace:{batch.batch_id}", transient)
        released = []
        for key, item in list(self.cache.items()):
            if batch.vision_ends.get(key[0], 0) >= max(offset + length for offset, length in item.token_spans):
                released.append(key[1])
                self._release(key)
        record = next(record for record in reversed(self.records) if record["batch_id"] == batch.batch_id)
        record.update(end_ns=finish, released_media=released,
                      retained_cache_bytes=sum(self.cache_bytes(item) for item in self.cache.values()))

    def report(self):
        return {"instance_id": self.instance_id, "budget": self.budget,
                "peak_encoder_cache_bytes_per_rank": self.peak_cache_bytes,
                "final_encoder_cache_bytes_per_rank": sum(self.cache_bytes(item) for item in self.cache.values()),
                "calls": self.records,
                "scope": "Frozen TP vision expanded into shape-keyed operators; request-local encoder cache retained through final media span; no cross-sample cache reuse. Transient tensor peak reserved through its batch."}
