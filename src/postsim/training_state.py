"""FSDP2 tensor storage derived from the real meta parameter layout."""
import math
from dataclasses import fields

from .contracts import NodeState
from .errors import Unsupported


def merge_states(*states):
    present = [state for state in states if state is not None]
    return NodeState(**{field.name: tuple(item for state in present for item in getattr(state, field.name))
                        for field in fields(NodeState)}) if present else None



def trainable_unit(unit, ranks):
    tensors = [t for t in unit["tensors"] if t.get("trainable", True)]
    return unit | {"tensors": tensors, "parameters": len(tensors),
        "numel": sum(math.prod(t["shape"]) for t in tensors),
        "shard_numel": sum(math.prod(t["shard_shape"]) for t in tensors),
        "local_numel": [sum(math.prod(t["local_shapes"][rank]) for t in tensors) for rank in range(ranks)]}


def last_parameter_uses(tasks):
    """Last compute use before each unit is gathered again, including repeated media calls."""
    tails, last = {}, set()
    for task in tasks:
        key = task.rank, task.unit
        if task.kernel in ("fsdp_param_cast", "host_to_device_fp32_bf16", "gpu_cast_fp32_bf16"):
            if key in tails:
                last.add(tails.pop(key))
        elif task.kind == "compute" and task.kernel not in (
                "fsdp_reduce_finalize", "gradient_accumulate", "gradient_accumulate_bf16_fp32",
                "gradient_cast_bf16_fp32", "fsdp_reduce_pack", "fsdp_gather_pack", "fsdp_gather_copy_out"):
            tails[key] = task.task_id
    last.update(tails.values())
    return last

def qk_normalization(model):
    """Check Q/K normalization against actual parameter tensors."""
    names = {tensor["name"] for unit in model["units"] for tensor in unit["tensors"]}
    enabled = []
    for layer in range(model["layers"]):
        pair = [f"model.layers.{layer}.self_attn.{part}_norm.weight" in names for part in ("q", "k")]
        if pair[0] != pair[1]:
            raise Unsupported("Q and K normalization must use the same expanded operator path")
        enabled.append(pair[0])
    if len(set(enabled)) != 1 or ("qk_norm" in model and model["qk_norm"] != enabled[0]):
        raise Unsupported("Q/K normalization metadata must match every decoder layer")
    return enabled[0]


class Qwen3ActivationBudget:
    """Major tensor envelopes, not an allocator or exact tensor-liveness model.

    Retained layer inputs/saved tensors, wrap-local workspaces and the logits
    have separate lifetimes. Workspaces bound the principal attention/MLP
    intermediates; small metadata and CUDA library scratch are excluded.
    """
    def __init__(self, source):
        self.model, self.settings = source["model"], source["settings"]
        self.qk_norm = qk_normalization(self.model)

    def layer_bytes(self, tokens):
        m = self.model
        h, i = m["hidden_size"], m["intermediate_size"]
        q, k = m["attention_heads"] * m["head_dim"], m["kv_heads"] * m["head_dim"]
        # BF16 residual/norm, Q/K/V and attention output, or three MLP
        # intermediates; FP32 normalization is an alternative working peak.
        normalized = q + k if self.qk_norm else 0
        forward = tokens * max(2 * (2*h + 2*q + 3*k + normalized), 2 * (2*h + 3*i), 10*h)
        saved = tokens * (2 * (3*h + 2*q + 3*k + 4*i + normalized) + 4 * (2*h + normalized))
        backward = tokens * 2 * max(h + q + 2*k, h + 2*i)
        return {"input": tokens * h * 2, "forward_workspace": forward,
                "saved": saved, "backward_workspace": backward}

    def states(self, tasks, *, training):
        states, batches = {}, {}
        for task in tasks:
            if "/micro" in task.task_id:
                prefix, tail = task.task_id.rsplit("/micro", 1)
                micro = tail.split("/", 1)[0]
                batches.setdefault((task.rank, prefix, micro), []).append(task)

        def interval(first, last, label, size):
            view = first.task_id + ":" + label
            memory = ((view, f"gpu:{first.rank}", size),)
            if first == last:
                states[first.task_id] = merge_states(states.get(first.task_id), NodeState(memory=memory))
            else:
                states[first.task_id] = merge_states(states.get(first.task_id),
                    NodeState(memory=memory, completed_bindings=((view, view),)))
                states[last.task_id] = merge_states(states.get(last.task_id),
                    NodeState(write_views=(view,), released_views=(view,)))

        for group in batches.values():
            embedding = next(t for t in group if t.kernel == "embedding")
            tokens = embedding.shape[0]
            sizes = self.layer_bytes(tokens)
            # One running hidden state plus final-norm/head inputs. Charging
            # this envelope across the microbatch avoids per-element tracking.
            interval(embedding, group[-1], "hidden", tokens * self.model["hidden_size"] * (6 if training else 2))
            for layer in range(self.model["layers"]):
                unit = f"model.layers.{layer}"
                forward = [t for t in group if t.unit == unit and t.phase == "forward"
                           and t.kind == "compute" and t.kernel not in (
                               "host_to_device_fp32_bf16", "gpu_cast_fp32_bf16", "fsdp_param_cast",
                               "fsdp_gather_pack", "fsdp_gather_copy_out")]
                interval(forward[0], forward[-1], "layer_workspace", sizes["forward_workspace"])
                if not training:
                    continue
                backward = [t for t in group if t.unit == unit and t.phase in ("recompute", "backward")
                            and t.kind == "compute" and t.kernel not in (
                                "fsdp_param_cast", "fsdp_reduce_finalize", "gradient_accumulate",
                                "gradient_accumulate_bf16_fp32", "gradient_cast_bf16_fp32", "fsdp_reduce_pack",
                                "fsdp_gather_pack", "fsdp_gather_copy_out")]
                checkpoint = self.settings["gradient_checkpointing"]
                interval(forward[0], backward[-1], "saved_activations",
                         sizes["input"] if checkpoint else sizes["saved"])
                interval(backward[0], backward[-1], "backward_workspace",
                         sizes["backward_workspace"] + (sizes["saved"] if checkpoint else 0))
            descriptor = self.model["head"]
            head = next(t for t in group if t.task_id.endswith("/" + descriptor["name"]))
            head_backward = [t for t in group if t.unit == descriptor["unit"] and t.kernel == "gemm_tn"]
            last_logits = head_backward[-1] if training else group[-1]
            logits = tokens * descriptor["out_features"] * 2
            interval(head, last_logits, "values" if descriptor["kind"] == "value" else "logits", logits)
            for task in group:
                if task.kernel == "temperature_scale":
                    interval(task, task, "temperature_workspace", logits)
                elif task.kernel == "entropy_from_logits":
                    interval(task, task, "entropy_workspace", 2 * logits)
                elif task.kernel.startswith("log_softmax"):
                    interval(task, task, "logprob_workspace", logits)
                elif task.kernel in ("value_loss", "value_loss_backward"):
                    interval(task, task, "value_loss_workspace", math.prod(task.shape) * 32)
        return states


class FSDP2StorageLayout:
    def __init__(self, source):
        self.component = source["component"]
        self.ranks = source["ranks"]
        self.units = {unit["name"]: unit for unit in source["model"]["units"]}
        self.settings = source["settings"]
        self.trainable_units = {name: trainable_unit(unit, self.ranks) for name, unit in self.units.items()}
        self.parameter_order = source["model"].get("parameter_order", tuple(
            tensor["name"] for unit in self.units.values() for tensor in unit["tensors"]))

    def weight_states(self, tasks):
        """BF16 cast inputs and full wrap-unit weights around actual gathers."""
        states, local, full = {}, {}, {}
        last_uses = last_parameter_uses(tasks)
        for task in tasks:
            key = task.rank, task.unit
            device = f"gpu:{task.rank}"
            state = None
            if task.kernel == "fsdp_param_cast":
                view = task.task_id + ":bf16"
                reads = self.parameter_views(task.rank, task.unit)
                state = NodeState(memory=((view, device, self.units[task.unit]["shard_numel"] * 2),),
                                  read_views=reads, required_devices=tuple((v, device) for v in reads),
                                  completed_bindings=((view, view),))
                (local if self.ranks > 1 else full)[key] = view
            elif task.kind == "all_gather":
                view = task.task_id + ":full"
                source = local.pop(key)
                state = NodeState(memory=((view, device, self.units[task.unit]["shard_numel"] * self.ranks * 2),),
                                  write_views=(source,), required_devices=((source, device),),
                                  completed_bindings=((view, view),), released_views=(source,))
                full[key] = view
            elif key in full and "/micro" in task.task_id:
                prefix = task.task_id.rsplit("/micro", 1)[0] + "/micro" + task.task_id.rsplit("/micro", 1)[1].split("/", 1)[0]
                release = task.task_id in last_uses and (task.phase == "backward" or (
                    task.phase == "forward" and self.settings["reshard_after_forward"]))
                if release:
                    view = full.pop(key)
                    state = NodeState(write_views=(view,), released_views=(view,))
            states[task.task_id] = state
        return states

    def gradient_buffer_states(self, tasks):
        """Wrap-level full gradients and the FP32 packed collective input."""
        states, gradients, deferred, packed = {}, {}, {}, {}
        for task in tasks:
            if task.phase != "backward" or task.unit not in self.units:
                continue
            key, device = (task.rank, task.unit), f"gpu:{task.rank}"
            count = self.trainable_units[task.unit]["numel"]
            state = None
            produces = task.kernel in ("gemm_tn", "embedding_backward") or task.task_id.endswith("/final_norm/backward")
            if produces and key not in gradients:
                view = task.task_id + ":full_gradient"
                gradients[key] = view
                state = NodeState(memory=((view, device, count * 2),), completed_bindings=((view, view),))
            if task.kernel == "gradient_cast_bf16_fp32":
                view, original = task.task_id + ":accumulated", gradients.pop(key)
                deferred[key] = view
                state = NodeState(memory=((view, device, count * 4),), write_views=(original,),
                                  completed_bindings=((view, view),), released_views=(original,))
            elif task.kernel == "gradient_accumulate_bf16_fp32":
                original = gradients.pop(key)
                state = NodeState(write_views=(original, deferred[key]), released_views=(original,))
            elif task.kernel == "fsdp_reduce_pack":
                view = task.task_id + ":packed"
                packed[key] = view
                original = deferred.pop(key) if key in deferred else gradients.pop(key)
                padded_count = self.trainable_units[task.unit]["shard_numel"] * self.ranks
                state = NodeState(memory=((view, device, padded_count * 4),), write_views=(original,),
                                  completed_bindings=((view, view),), released_views=(original,))
            elif task.kind == "reduce_scatter" or task.kernel == "fsdp_reduce_local":
                view = packed.pop(key)
                state = NodeState(write_views=(view,), released_views=(view,))
            states[task.task_id] = state
        return states

    def view(self, rank, kind, tensor):
        return f"{self.component}:r{rank}:{kind}:{tensor}"

    def parameter_allocations(self):
        """GPU-resident master shards; loading/offloading belongs to the role executor."""
        allocations = []
        for rank in range(self.ranks):
            for unit in self.units.values():
                for tensor in unit["tensors"]:
                    view = self.view(rank, "parameter", tensor["name"])
                    allocations.append({"id": view, "device": f"gpu:{rank}",
                                        "bytes": math.prod(tensor["shard_shape"]) * 4, "views": [view]})
        return tuple(allocations)

    def optimizer_reservation(self, rank, owner):
        """Reserve the first AdamW moments; bind them only when initialization completes."""
        memory, bindings = [], []
        for unit in self.trainable_units.values():
            for tensor in unit["tensors"]:
                for kind in ("exp_avg", "exp_avg_sq"):
                    view = self.view(rank, kind, tensor["name"])
                    allocation = f"{owner}:{view}"
                    memory.append((allocation, f"gpu:{rank}", math.prod(tensor["local_shapes"][rank]) * 4))
                    bindings.append((view, allocation))
        return tuple(memory), tuple(bindings)

    def optimizer_workspace_bytes(self, rank):
        tensors = {tensor["name"]: tensor for unit in self.trainable_units.values() for tensor in unit["tensors"]}
        counts = [math.prod(tensors[name]["local_shapes"][rank]) for name in self.parameter_order if name in tensors]
        if self.settings.get("optimizer_foreach", True):
            # foreach creates all sqrt outputs, then updates them in place.
            return sum(counts) * 4
        # Non-capturable single-tensor AdamW keeps the previous denominator
        # until assigning the current sqrt/div result. Master/gradient/moments
        # update in place; all three simultaneous temporaries are FP32.
        return max(previous + 2 * current for previous, current in zip((0, *counts), counts)) * 4

    def gradient_reservation(self, rank, unit, owner):
        """Bind the first reduced output; later micro-batches accumulate into these views."""
        # foreach_reduce exposes per-parameter DTensors as views of one flat RS output.
        group = self.trainable_units[unit]
        allocation = f"{owner}:gradient:r{rank}:{unit}"
        memory = ((allocation, f"gpu:{rank}", group["shard_numel"] * 4),)
        bindings = tuple((self.view(rank, "gradient", tensor["name"]), allocation) for tensor in group["tensors"])
        return memory, bindings

    def gradient_views(self, rank, unit):
        return tuple(self.view(rank, "gradient", tensor["name"]) for tensor in self.trainable_units[unit]["tensors"])

    def parameter_views(self, rank, unit, *, trainable=False):
        group = self.trainable_units[unit] if trainable else self.units[unit]
        return tuple(self.view(rank, "parameter", tensor["name"]) for tensor in group["tensors"])

    def zero_grad(self, storage, rank):
        for unit in self.units:
            views = [view for view in self.gradient_views(rank, unit) if view in storage.views]
            allocations = {storage.views[view] for view in views}
            for view in views:
                storage.unbind(view)
            for allocation in allocations:
                storage.release(allocation)

    def optimizer_views(self, rank):
        return tuple(self.view(rank, kind, tensor["name"]) for unit in self.trainable_units.values()
                     for tensor in unit["tensors"] for kind in ("exp_avg", "exp_avg_sq"))
