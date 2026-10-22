"""Fixed preparation costs at FSDP transaction sites, on the existing host slot."""
from dataclasses import replace

from .contracts import NodeState, Operation


def add_fsdp_preparation(tasks, operations, durations, *, after_by_rank=None):
    """Separate CPU submission order from GPU completion dependencies.

    Ordinary submissions take zero modeled CPU time. A preparation blocks its
    consumer and later submissions on that rank, but not GPU work already
    submitted. Only known CPU reads (packed positions and finite grad norm)
    wait for GPU completion. Existing compute/communication edges stay intact.
    """
    result = []
    tails = dict(after_by_rank or {})
    ropes, norms = {}, {}

    def host(task, name, duration, after=()):
        identifier = task.task_id + "/" + name
        dependencies = tuple(dict.fromkeys(p for p in (tails.get(task.rank), *after) if p))
        result.append(Operation(identifier, "host", task.rank, duration, dependencies, state=NodeState()))
        tails[task.rank] = identifier

    for task, operation in zip(tasks, operations):
        transaction = None
        after = ()
        if task.kernel == "fsdp_param_cast":
            transaction = "parameter_prepare"
        elif task.kind == "transfer" or task.kernel == "host_to_device_fp32_bf16":
            transaction = "reference_copy_prepare"
        elif task.kernel == "fsdp_reduce_pack":
            transaction = "gradient_pack_prepare"
        elif task.kernel == "init_optimizer_moments":
            transaction = "optimizer_state_prepare"
            after = (norms[task.rank],)
        elif task.kernel == "adamw":
            transaction = "optimizer_workspace_prepare"
            after = (norms[task.rank],)

        if task.kernel == "flash_attention_varlen":
            # The packed-position scalar read precedes attention submission.
            host(task, "position_ready", 0, after=(ropes[task.rank],))
        if transaction is not None:
            host(task, transaction, durations[transaction], after)
        if task.rank in tails:
            operation = replace(operation, depends_on=tuple(dict.fromkeys(
                (*operation.depends_on, tails[task.rank]))))
        result.append(operation)
        if task.kernel == "rope":
            ropes[task.rank] = task.task_id
        if task.kernel == "grad_norm" or task.task_id.endswith("/optimizer/norm_reduce"):
            norms[task.rank] = task.task_id
    return tuple(result)
