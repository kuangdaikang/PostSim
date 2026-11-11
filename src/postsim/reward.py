"""Frozen vLLM classification with colocated level-one sleep and pooling."""
from dataclasses import asdict, replace

from .contracts import Completion, ExecutionPlan, NodeState, Operation, OutcomePlan
from .errors import StateConflict
from .execution import execute_plan


class NeuralReward:
    def __init__(self, inference, native_backend, backend, transfer_paths, presets):
        self.inference, self.native_backend, self.backend = inference, native_backend, backend
        self.transfer_paths, self.presets = transfer_paths, presets
        self.storage = None
        self.records, self.round_peak_bytes = [], {}
        self.backup_views = tuple(f"reward_backup:r{rank}" for rank in inference.ranks)

    def initial_allocations(self):
        allocations = [dict(id=view, device="cpu:0", bytes=self.inference.weight_bytes, views=[view])
                       for view in self.backup_views]
        allocations.extend(dict(id=view, device=f"gpu:{rank}", bytes=self.inference.static_buffer_bytes,
                                views=[view]) for rank, view in zip(self.inference.ranks, self.inference.static_views))
        return allocations

    def attach_storage(self, storage):
        self.storage = storage
        self.inference.attach_storage(storage)

    def prepare(self, command, outcomes, samples):
        if command.role != "score" or tuple(p.request.sample_id for p in outcomes) != command.sample_ids:
            raise StateConflict("Reward inputs must match the scored round samples")
        return (ExecutionPlan(command, (), (), (), (), "Frozen classification; native level-one wake, pooling and sleep"),)

    def _peak(self, round_id):
        peaks = self.round_peak_bytes.setdefault(str(round_id), {})
        for device in self.storage.capacities:
            peaks[device] = max(peaks.get(device, 0), self.storage.used(device))

    def _state(self, command, *, wake):
        stage = "wake" if wake else "sleep"
        state_command = replace(command, command_id=f"{command.command_id}.{stage}", role="reward_state")
        operations = []
        for rank, backup, weights, kv in zip(self.inference.ranks, self.backup_views,
                                            self.inference.weight_views, self.inference.kv_views):
            device = f"gpu:{rank}"
            prefix = f"{state_command.command_id}/r{rank}"
            if wake:
                prepare = prefix + "/weights_prepare"
                operations.append(Operation(prepare, "host", rank, self.presets["wake_weights"], state=NodeState()))
                source, target, target_device = backup, weights, device
            else:
                prepare = None
                source, target, target_device = weights, backup, "cpu:0"
            copy = prefix + "/weights_copy"
            operations.append(Operation(copy, "transfer", rank, 0, (prepare,) if prepare else (),
                memory_bytes=self.inference.weight_bytes, transfer_path=tuple(self.transfer_paths[str(rank)]),
                state=NodeState(memory=((target, target_device, self.inference.weight_bytes),),
                    write_views=(source,), required_devices=((source, "cpu:0" if wake else device),),
                    completed_bindings=((target, target),), released_views=(source,))))
            kv_state = (NodeState(memory=((kv, device, self.inference.kv_pool_bytes),),
                                  completed_bindings=((kv, kv),)) if wake else
                        NodeState(write_views=(kv,), required_devices=((kv, device),), released_views=(kv,)))
            operations.append(Operation(prefix + "/cache", "host", rank,
                self.presets["wake_kv"] if wake else self.presets["sleep"], (copy,), state=kv_state))
        plan = ExecutionPlan(state_command, tuple(operations), (), (), (), "Native reward weight copies and common management presets")
        completion = execute_plan(self.backend, self.storage, plan,
                                  on_event=lambda event, state: self._peak(command.round_id))
        self.records.append(dict(round_id=command.round_id, stage=stage, **asdict(completion),
                                 transfer_bytes=len(self.inference.ranks) * self.inference.weight_bytes))

    def execute(self, plan, outcomes):
        start = self.backend.now_ns
        self._peak(plan.command.round_id)
        self._state(plan.command, wake=True)
        # Token lengths are workload quantities; no reward values are executed.
        scoring = tuple(OutcomePlan(replace(p.request,
            prompt_tokens=p.request.prompt_tokens + p.output_tokens), 0,
            "Classification of the supplied prompt and response lengths") for p in outcomes)
        inner, = self.inference.prepare(plan.command, scoring, {})
        inner = replace(inner, fragment_id="pooling")
        admission = self.storage.admit(inner.execution_id, inner.memory, inner.read_views,
            inner.write_views, inner.completed_bindings, inner.required_devices)
        completed = False
        try:
            with self.backend.serving_session(self.native_backend):
                completion = self.inference.execute(inner, scoring)
            completed = True
        finally:
            self.storage.finish(admission, completed=completed)
        self._peak(plan.command.round_id)
        self.records.append(dict(round_id=plan.command.round_id, stage="classify", **asdict(completion)))
        self._state(plan.command, wake=False)
        self._peak(plan.command.round_id)
        return Completion(plan.execution_id, start, self.backend.now_ns,
                          tuple((rank, self.backend.now_ns) for rank in self.backend.capabilities.ranks))

    def report(self):
        return {"inference": self.inference.report(), "records": self.records,
                "round_peak_bytes": self.round_peak_bytes,
                "scope": "Independent frozen LAST-pooling scalar model. Colocated level-one sleep keeps CPU weight backups only while asleep; each score call restores weights and KV, then backs up weights and returns KV. No training or actor publication. Input lengths use the supplied prompt plus response; retokenization content is not executed."}
