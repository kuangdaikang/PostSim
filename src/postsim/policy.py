"""Forward-only policy work and coarse reference residency for synchronous GRPO."""
from dataclasses import replace

from .contracts import Completion, ExecutionPlan, NodeState
from .errors import CoverageMissing, Unsupported
from .preparation import add_fsdp_preparation
from .training import FSDP2TrainingModel
from .training_state import FSDP2StorageLayout, Qwen3ActivationBudget, merge_states


class FSDP2ForwardModel:
    """Reuse actor master shards, or FP32 CPU reference shards.

    Reference copies and casting are aggregated per wrap unit and block its
    forward. The portable path separates FP32 transfer from BF16 GPU casting;
    only gathered BF16 weights survive until that unit finishes.
    """
    def __init__(self, workload, costs, cost_provenance, *, role, host_submission=None, preparation_delays_ns=None):
        if role not in ("old_log_prob", "reference"):
            raise ValueError("Forward policy role must be old_log_prob or reference")
        if not workload.settings["reshard_after_forward"]:
            raise Unsupported("The forward-only state model currently requires reshard_after_forward")
        self.workload, self.costs, self.cost_provenance, self.role = workload, costs, cost_provenance, role
        self.layout = FSDP2StorageLayout(workload.source)
        if host_submission is not None and role != "old_log_prob":
            raise Unsupported("Host submission is only supported for resident actor old-logprob")
        self.host_submission = host_submission
        if host_submission is not None and preparation_delays_ns is not None:
            raise ValueError("Use preset preparation or diagnostic host costs, not both")
        self.preparation_delays_ns = preparation_delays_ns

    @staticmethod
    def reference_view(rank, unit):
        return f"reference:r{rank}:parameter:{unit}"

    def parameter_allocations(self):
        if self.role == "old_log_prob":
            return ()  # Uses actor parameters already declared by the training model.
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
        operations, local, gathered, copied = [], {}, {}, {}
        for task, op in zip(tasks, self.workload.bind_costs(tasks, self.costs)):
            key, device = (task.rank, task.unit), f"gpu:{task.rank}"
            unit = self.layout.units.get(task.unit)
            state = None
            if task.kind == "transfer":
                view = task.task_id + ":copy_input"
                source_view = self.reference_view(task.rank, task.unit)
                copied[key] = view
                state = NodeState(memory=((view, device, unit["shard_numel"] * 4),),
                                  read_views=(source_view,), required_devices=((source_view, "cpu:0"),),
                                  completed_bindings=((view, view),))
            elif task.kernel == "gpu_cast_fp32_bf16":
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
                memory = ((view, device, unit["numel"] * 2),)
                source_view = local.pop(key)
                state = NodeState(memory=memory, write_views=(source_view,),
                                  required_devices=((source_view, device),),
                                  completed_bindings=((view, view),), released_views=(source_view,))
            elif unit is not None and task.kind == "compute":
                last = (task.kernel == "embedding" or task.unit == "lm_head"
                        or task.task_id.endswith("/final_norm") or task.task_id.endswith("/forward/mlp_residual"))
                if last and key in gathered:
                    view = gathered.pop(key)
                    state = NodeState(write_views=(view,), required_devices=((view, device),), released_views=(view,))
                elif self.role == "old_log_prob" and self.workload.source["ranks"] == 1:
                    reads = self.layout.parameter_views(task.rank, task.unit)
                    state = NodeState(read_views=reads, required_devices=tuple((v, device) for v in reads))
            operations.append(replace(op, state=merge_states(state, activations.get(task.task_id))))
        provenance = self.cost_provenance
        if self.host_submission is not None:
            operations = self.host_submission.apply(tasks, operations, self.layout.units)
            provenance += f"; host: {self.host_submission.source}"
        if self.preparation_delays_ns is not None:
            operations = add_fsdp_preparation(tasks, operations, self.preparation_delays_ns)
            provenance += "; transaction-local CPU/VMM presets"
        return (ExecutionPlan(command, tuple(operations), (), (), (), provenance),)


class GRPOControllerRoles:
    """Rules use the supplied rewards; small CPU bookkeeping time is omitted."""
    def __init__(self, backend):
        self.backend = backend

    def attach_storage(self, storage):
        pass

    def prepare(self, command, outcomes, samples):
        if command.role not in ("score", "advantage"):
            raise Unsupported(f"No controller implementation for {command.role}")
        return (ExecutionPlan(command, (), (), (), (), "rule_reward_and_advantage_cpu_time_omitted"),)

    def execute(self, plan, outcomes):
        now = self.backend.now_ns
        return Completion(plan.execution_id, now, now, tuple((rank, now) for rank in self.backend.capabilities.ranks))

    def report(self):
        return {"roles": ["score", "advantage"], "approximation": "Rule reward and GRPO CPU bookkeeping time omitted"}
