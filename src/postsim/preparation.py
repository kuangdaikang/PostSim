"""Fixed preparation costs at FSDP transaction sites, on the existing host slot."""
from dataclasses import replace

from .contracts import NodeState, Operation


def add_fsdp_preparation(tasks, operations, durations, *, after_by_rank=None, forward_role=None):
    """Separate CPU submission order from GPU completion dependencies.

    Major-operation submission covers ordinary module/tensor organization and
    dispatch, not only a ready-input kernel call. FSDP unit hooks and buffer
    management already belong to their dedicated preparation transactions;
    they are not charged again as ordinary submissions. A preparation blocks
    its consumer and later submissions on that rank, but not GPU work already
    submitted. Scalar CPU reads wait for GPU completion without extra service.
    Existing compute/communication edges stay intact.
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
        elif (task.kind == "transfer" and task.unit != "vision_input") or task.kernel == "host_to_device_fp32_bf16":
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
        elif task.kind in ("compute", "transfer") and task.kernel not in (
                "fsdp_gather_pack", "fsdp_gather_copy_out", "gpu_cast_fp32_bf16"):
            # The excluded copies/cast share the preceding unit preparation.
            submit = "autograd_submit" if task.phase in ("backward", "recompute") else "operator_submit"
            host(task, submit, durations[submit])
        if task.rank in tails:
            operation = replace(operation, depends_on=tuple(dict.fromkeys(
                (*operation.depends_on, tails[task.rank]))))
        result.append(operation)
        if task.task_id.endswith("/loss_tokens"):
            # forward_backward_batch reads the reduced token count before
            # preparing microbatches, on each rank independently.
            host(task, "tokens_ready", 0, after=(task.task_id,))
        if (task.kernel in ("grpo_kl_loss", "grpo_policy_loss", "value_loss")
                or (forward_role == "old_log_prob" and task.task_id.endswith("/entropy"))
                or (forward_role == "reference" and task.task_id.endswith("/logprob"))
                or (forward_role == "values" and task.task_id.endswith("/score"))):
            # verl forward_step returns loss.detach().item() even in forward-only
            # mode. Later CPU submissions wait; already submitted GPU work does not.
            host(task, "result_ready", 0, after=(task.task_id,))
        if task.kernel == "rope":
            ropes[task.rank] = task.task_id
        # The finite-norm CPU read follows clipping on the default stream.
        if task.kernel in ("grad_norm", "grad_clip") or task.task_id.endswith("/optimizer/norm_reduce"):
            norms[task.rank] = task.task_id
    return tuple(result)


def add_role_io(operations, durations, *, forward):
    """Input organization precedes work; result collection follows local sinks.

    These are actual role boundaries, not a relocation of internal preparations.
    Each rank retains its own dependencies and all internal overlap.
    """
    prefix = "forward" if forward else "update"
    first = {}
    for op in operations:
        first.setdefault(op.rank, op.operation_id)
    inputs = {rank: identifier + "/" + prefix + "_input_prepare" for rank, identifier in first.items()}
    result = [Operation(identifier, "host", rank, durations[prefix + "_input_prepare"], state=NodeState())
              for rank, identifier in inputs.items()]
    parents = {dependency for op in operations for dependency in op.depends_on}
    for op in operations:
        result.append(replace(op, depends_on=(inputs[op.rank],)) if not op.depends_on else op)
    for rank, identifier in first.items():
        sinks = tuple(op.operation_id for op in operations if op.rank == rank and op.operation_id not in parents)
        result.append(Operation(identifier + "/" + prefix + "_result_collect", "host", rank,
                                durations[prefix + "_result_collect"], sinks, state=NodeState()))
    return tuple(result)
