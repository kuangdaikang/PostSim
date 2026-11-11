"""Actor/reference/critic forwards and synchronous advantage preparation."""
from dataclasses import replace

from .advantage import estimate_gae
from .frozen_components import frozen_vision_states
from .contracts import Completion, ExecutionPlan, NodeState
from .errors import CoverageMissing, Unsupported
from .preparation import add_fsdp_preparation, add_role_io
from .training import FSDP2TrainingModel
from .training_state import FSDP2StorageLayout, Qwen3ActivationBudget, merge_states, last_parameter_uses


class FSDP2ForwardModel:
    """Reuse actor master shards, or FP32 CPU reference shards.

    Reference copies and casting are aggregated per wrap unit and block its
    forward. The portable path separates FP32 transfer from BF16 GPU casting;
    only gathered BF16 weights survive until that unit finishes.
    """
    def __init__(self, workload, costs, cost_provenance, *, role, preparation_delays_ns=None, role_io_delays_ns=None):
        if role not in ("old_log_prob", "reference", "values"):
            raise ValueError("Forward role must be old_log_prob, reference or values")
        if (role == "values") != (workload.component == "critic"):
            raise ValueError("Values forward requires the independent critic model")
        if not workload.settings["reshard_after_forward"]:
            raise Unsupported("The forward-only state model currently requires reshard_after_forward")
        self.workload, self.costs, self.cost_provenance, self.role = workload, costs, cost_provenance, role
        self.layout = FSDP2StorageLayout(workload.source)
        self.preparation_delays_ns = preparation_delays_ns
        self.role_io_delays_ns = role_io_delays_ns

    @staticmethod
    def reference_view(rank, unit):
        return f"reference:r{rank}:parameter:{unit}"

    def parameter_allocations(self):
        if self.role != "reference":
            return ()  # Uses the corresponding training component's master shards.
        return tuple({"id": self.reference_view(rank, name), "device": "cpu:0",
                      "bytes": unit["shard_numel"] * 4, "views": [self.reference_view(rank, name)]}
                     for rank in range(self.workload.source["ranks"]) for name, unit in self.layout.units.items())

    def prepare(self, command, outcomes, samples):
        if command.role != self.role:
            raise Unsupported(f"{self.role} model cannot execute {command.role}")
        try:
            source = next(f for f in self.workload.source["forwards"]
                          if (f["round_id"], f["role"]) == (command.round_id, self.role))
        except (KeyError, StopIteration) as exc:
            raise CoverageMissing(f"No {self.role} input for round {command.round_id}") from exc
        FSDP2TrainingModel._check_samples(command, source, samples, ordered=False)
        tasks = self.workload.forward_tasks(command.round_id, self.role)
        activations = Qwen3ActivationBudget(self.workload.source).states(tasks, training=False)
        vision = frozen_vision_states(tasks, training=False)
        last_uses = last_parameter_uses(tasks)
        operations, local, gathered, copied = [], {}, {}, {}
        for task, op in zip(tasks, self.workload.bind_costs(tasks, self.costs)):
            key, device = (task.rank, task.unit), f"gpu:{task.rank}"
            unit = self.layout.units.get(task.unit)
            state = None
            if task.kind == "transfer" and task.unit != "vision_input":
                view = task.task_id + ":copy_input"
                source_view = self.reference_view(task.rank, task.unit)
                copied[key] = view
                state = NodeState(memory=((view, device, unit["shard_numel"] * 4),),
                                  read_views=(source_view,), required_devices=((source_view, "cpu:0"),),
                                  completed_bindings=((view, view),))
            elif task.kernel == "gpu_cast_fp32_bf16" and task.unit != "vision_input":
                view, source_view = task.task_id + ":local", copied.pop(key)
                state = NodeState(memory=((view, device, unit["shard_numel"] * 2),),
                                  write_views=(source_view,), required_devices=((source_view, device),),
                                  completed_bindings=((view, view),), released_views=(source_view,))
                (gathered if self.workload.source["ranks"] == 1 else local)[key] = view
            elif task.kernel in ("host_to_device_fp32_bf16", "fsdp_param_cast"):
                view = task.task_id + ":local"
                memory = ((view, device, unit["shard_numel"] * 2),)
                if self.role == "reference":
                    reads = (self.reference_view(task.rank, task.unit),)
                    required = ((reads[0], "cpu:0"),)
                    memory += ((view + ":copy_input", device, unit["shard_numel"] * 4),)
                else:
                    reads = self.layout.parameter_views(task.rank, task.unit)
                    required = tuple((v, device) for v in reads)
                state = NodeState(memory=memory, read_views=reads, required_devices=required,
                                  completed_bindings=((view, view),))
                if self.workload.source["ranks"] == 1:
                    gathered[key] = view
                else:
                    local[key] = view
            elif task.kind == "all_gather":
                view = task.task_id + ":full"
                gathered[key] = view
                memory = ((view, device, unit["shard_numel"] * self.workload.source["ranks"] * 2),)
                source_view = local.pop(key)
                state = NodeState(memory=memory, write_views=(source_view,),
                                  required_devices=((source_view, device),),
                                  completed_bindings=((view, view),), released_views=(source_view,))
            elif (unit is not None and task.kind == "compute"
                  and task.kernel not in ("fsdp_gather_pack", "fsdp_gather_copy_out")):
                last = task.task_id in last_uses
                if last and key in gathered:
                    view = gathered.pop(key)
                    state = NodeState(write_views=(view,), required_devices=((view, device),), released_views=(view,))
                elif self.role != "reference" and self.workload.source["ranks"] == 1:
                    reads = self.layout.parameter_views(task.rank, task.unit)
                    state = NodeState(read_views=reads, required_devices=tuple((v, device) for v in reads))
            operations.append(replace(op, state=merge_states(state, activations.get(task.task_id), vision.get(task.task_id))))
        provenance = self.cost_provenance
        if self.preparation_delays_ns is not None:
            operations = add_fsdp_preparation(tasks, operations, self.preparation_delays_ns,
                                              forward_role=self.role)
            provenance += "; transaction-local CPU/VMM presets"
        if self.role_io_delays_ns is not None:
            operations = add_role_io(operations, self.role_io_delays_ns, forward=True)
        return (ExecutionPlan(command, tuple(operations), (), (), (), provenance),)


class SyncControllerRoles:
    """Rule scoring and advantage services at their actual sync phases.

    Numeric reward values are not performance inputs and do not change samples.
    """
    def __init__(self, backend, advantage_ns, *, score_ns, algorithm, cpu_memory_bandwidth_bytes_per_s, submission_ns):
        self.backend = backend
        self.score_ns, self.advantage_ns = score_ns, advantage_ns
        self.algorithm = algorithm
        self.cpu_memory_bandwidth_bytes_per_s = cpu_memory_bandwidth_bytes_per_s
        self.submission_ns = submission_ns
        self.gae = []

    def attach_storage(self, storage):
        pass

    def prepare(self, command, outcomes, samples):
        if command.role not in ("score", "advantage"):
            raise Unsupported(f"No controller implementation for {command.role}")
        return (ExecutionPlan(command, (), (), (), (), "rule_scoring_and_advantage_bookkeeping_preset"),)

    def execute(self, plan, outcomes):
        now = self.backend.now_ns
        duration = self.score_ns if plan.command.role == "score" else self.advantage_ns
        if plan.command.role == "advantage":
            if self.algorithm == "ppo":
                estimate = estimate_gae(len(outcomes), max(p.output_tokens for p in outcomes),
                                        memory_bandwidth_bytes_per_s=self.cpu_memory_bandwidth_bytes_per_s,
                                        submission_ns=self.submission_ns)
                self.gae.append({"round_id": plan.command.round_id, **estimate})
                duration += estimate["duration_ns"]
        with self.backend.external_phase() as advance:
            advance(duration)
        end = self.backend.now_ns
        return Completion(plan.execution_id, now, end, tuple((rank, end) for rank in self.backend.capabilities.ranks))

    def report(self):
        return {"roles": ["score", "advantage"], "rule_score_ns": self.score_ns, "advantage_ns": self.advantage_ns,
                "algorithm": self.algorithm, "gae": self.gae,
                "approximation": "Separate common presets for rule scoring and advantage bookkeeping; PPO adds CPU GAE"}
