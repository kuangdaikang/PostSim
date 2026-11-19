"""Synchronous graph-boundary coordinator: the backend owns simulated time."""
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from .contracts import Completion, GeneratedSample, GenerationExecutor, OutcomePlan
from .errors import PostSimError, StateConflict
from .execution import execute_plan
from .state import StorageLedger, VersionState
from .workflow import SyncRL
from . import __version__


def _optimizer_participants(operations):
    participants = {}
    for op in operations:
        if op.optimizer_step is not None:
            ranks = participants.setdefault(op.optimizer_step, set())
            if op.rank in ranks:
                raise StateConflict("Each optimizer step needs one completion per participating rank")
            ranks.add(op.rank)
    return participants


class Simulator:
    def __init__(self, config, backend, workload, role_models, generation: GenerationExecutor | None = None,
                 role_executors=None, round_cleanup=None):
        self.config = config
        self.backend = backend
        self.workload = workload
        self.models = role_models
        self.generation = generation
        self.role_executors = dict(role_executors or {})
        self.round_cleanup = round_cleanup
        if generation is not None:
            if "generate" in self.role_executors:
                raise StateConflict("Specify generation once")
            self.role_executors["generate"] = generation
        self.workflow = SyncRL(workload, **config.get("workflow", {}))
        self.versions = VersionState()
        self.storage = StorageLedger(config["storage"]["capacities"])
        for allocation in config["storage"]["allocations"]:
            self.storage.allocate(allocation["id"], allocation["device"], allocation["bytes"])
            for view in allocation["views"]:
                self.storage.bind(view, allocation["id"])
        for executor in self.role_executors.values():
            executor.attach_storage(self.storage)
        self.events = []
        self._outcomes = ()  # Kept outside the workflow's visible state.

    def _record(self, event: str, command=None, **data):
        entry = {"id": len(self.events), "time_ns": self.backend.now_ns, "event": event,
                 "cause": len(self.events) - 1 if self.events else None, **data}
        if command is not None:
            entry["command"] = asdict(command)
        self.events.append(entry)

    def _node_observer(self, command, plan):
        operations = {op.operation_id: op for op in plan.operations
                      if op.state is not None or op.optimizer_step is not None}
        participants = _optimizer_participants(plan.operations)
        done = {step: set() for step in participants}
        state_devices = {}

        def observe(event, state):
            if event.phase == "start":
                devices = {device for _, device, _ in state.memory}
                devices.update(self.storage.allocations[self.storage.views[view]].device
                               for view in state.write_views)
                state_devices[event.operation_id] = tuple(sorted(devices))
            else:
                devices = state_devices.pop(event.operation_id)
            step_index = operations[event.operation_id].optimizer_step
            if event.phase == "complete" and step_index is not None:
                done[step_index].add(event.rank)
                if done[step_index] == participants[step_index]:
                    step = command.steps[step_index]
                    parent = command.input_version + step_index
                    self.versions.update(parent, parent + 1, step.sample_ids, command.round_id,
                                         step.epoch_id, step.minibatch_id, event.time_ns, component=command.component)
                    self._record("optimizer_completed", command, optimizer_step=step_index,
                                 training_version=self.versions.for_component(command.component))
            self._record("node_" + event.phase, operation_id=event.operation_id, rank=event.rank,
                         # NodeState contains only immutable tuples and scalar values.
                         optimizer_step=step_index, state=vars(state).copy(),
                         # Phase boundaries keep complete snapshots; node events
                         # record only devices whose allocations can change.
                         used_bytes={d: self.storage.used(d) for d in devices},
                         peak_bytes={d: self.storage.peak_bytes[d] for d in devices})
        return observe

    def run(self, output: Path) -> dict:
        wall_start, phase_wall = perf_counter(), []
        status, diagnosis = "completed", None
        try:
            self._record("initial_state", versions=self.versions.snapshot(), storage=self.storage.snapshot())
            while not self.workflow.finished:
                phase_start = perf_counter()
                command = self.workflow.next_command(self.versions)
                if command.role == "generate":
                    self._outcomes = tuple(self.workload.resolve(r) for r in self.workflow.requests(self.versions))
                executor = self.role_executors.get(command.role)
                model = executor if executor is not None else self.models
                plans = model.prepare(command, self._outcomes, dict(self.workflow.generated))
                graph_ready = perf_counter()
                if not plans or any(plan.command != command for plan in plans):
                    raise StateConflict("Role model needs nonempty fragments of the original workflow command")
                if len({plan.execution_id for plan in plans}) != len(plans):
                    raise StateConflict("Role fragments need distinct execution identities")
                declared = []
                for plan in plans:
                    node_steps = _optimizer_participants(plan.operations)
                    if plan.optimizer_step is not None:
                        if node_steps:
                            raise StateConflict("A step cannot commit at both node and fragment completion")
                        declared.append(plan.optimizer_step)
                    else:
                        declared.extend(sorted(node_steps))
                steps = tuple(declared)
                if steps != tuple(range(len(command.steps))):
                    raise StateConflict("Fragments must complete each optimizer step once in command order")
                if executor is not None and len(plans) != 1:
                    raise StateConflict("Dynamic role executors require one outer fragment")
                role_start_ns = self.backend.now_ns
                for plan in plans:
                    admission = self.storage.admit(plan.execution_id, plan.memory, plan.read_views, plan.write_views,
                                                   plan.completed_bindings, plan.required_devices)
                    self._record("admitted", command, execution_id=plan.execution_id,
                                 storage=self.storage.snapshot(), cost_provenance=plan.cost_provenance)
                    completed = False
                    start_ns = self.backend.now_ns
                    try:
                        completion = (executor.execute(plan, self._outcomes) if executor is not None
                                      else execute_plan(self.backend, self.storage, plan, self._node_observer(command, plan)))
                        if (completion.command_id != plan.execution_id or completion.start_ns != start_ns
                                or completion.end_ns != self.backend.now_ns):
                            raise StateConflict("Backend completion identity/time mismatch")
                        completed = True
                    finally:
                        self.storage.finish(admission, completed=completed)
                    if plan.optimizer_step is not None:
                        step = command.steps[plan.optimizer_step]
                        parent = command.input_version + plan.optimizer_step
                        self.versions.update(parent, parent + 1, step.sample_ids, command.round_id,
                                             step.epoch_id, step.minibatch_id, completion.end_ns, component=command.component)
                    self._record("fragment_completed", command, execution_id=plan.execution_id,
                                 completion=asdict(completion), optimizer_step=plan.optimizer_step,
                                 versions=self.versions.snapshot(), storage=self.storage.snapshot())
                completion = Completion(command.command_id, role_start_ns, self.backend.now_ns, completion.per_rank)
                generated = ()
                visible = {}
                if command.role == "generate":
                    generated = tuple(GeneratedSample(p.request, p.output_tokens, p.provenance) for p in self._outcomes)
                    visible = {"generated": [asdict(s) for s in generated]}
                elif command.role == "score":
                    visible = {"scored_sample_ids": list(command.sample_ids),
                               "ready_groups": list(self.workflow.groups)}
                elif command.role in ("update", "update_critic"):
                    if self.versions.for_component(command.component) != command.output_version:
                        raise StateConflict(f"{command.component} call did not complete the expected parameter updates")
                elif command.role == "publish":
                    self.versions.publish(command.input_version, completion.end_ns)
                    if self.round_cleanup is not None:
                        self.round_cleanup(command.round_id)
                self.workflow.completed(command, generated)
                if command.role == "generate":
                    self._outcomes = tuple(OutcomePlan(s.request, s.output_tokens, s.provenance)
                                           for s in self.workflow.generated.values())
                self._record("completed", command, completion=asdict(completion),
                             versions=self.versions.snapshot(), storage=self.storage.snapshot(), **visible)
                phase_end = perf_counter()
                phase_wall.append({"round_id":command.round_id, "role":command.role,
                    "outer_graph_prepare_s":graph_ready-phase_start,
                    "execute_and_bookkeeping_s":phase_end-graph_ready,
                    "total_s":phase_end-phase_start})
                if command.role == "publish":
                    self._outcomes = ()
        except PostSimError as exc:
            status, diagnosis = exc.code, str(exc)
            self._record("stopped", status=status, diagnosis=diagnosis)
        except Exception as exc:
            status, diagnosis = "invalid_input_or_internal_error", f"{type(exc).__name__}: {exc}"
            self._record("stopped", status=status, diagnosis=diagnosis)
        finally:
            self.backend.close()
        summary = {"framework": "PostSim", "version": __version__, "status": status,
                   "diagnosis": diagnosis, "scope": self.config["scope"],
                   "workload_kind": self.workload.provenance,
                   "clock_owner": type(self.backend).__name__, "total_ns": self.backend.now_ns,
                   "completed_rounds": self.workflow.round_id, "versions": self.versions.snapshot(),
                   "storage": self.storage.snapshot(), "backend_capabilities": asdict(self.backend.capabilities),
                   "limitations": self.config["limitations"],
                   "execution_wall_time":{"runner_before_output_s":perf_counter()-wall_start,
                       "phases":phase_wall,
                       "scope":"Measured CPU wall time, separate from simulated time; dynamic generation graph construction is included in execute_and_bookkeeping_s. Input/cost preparation and final report writing are outside these phase windows."}}
        if self.generation is not None:
            summary["generation"] = self.generation.report()
        if any(role != "generate" for role in self.role_executors):
            summary["native_roles"] = {role: executor.report() for role, executor in self.role_executors.items()
                                       if role != "generate"}
        with (output / "events.jsonl").open("w") as stream:
            for event in self.events:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        from .report import write_report
        write_report(output, summary=summary, config=self.config, events=self.events)
        return summary
