"""Frozen frontend call boundaries and major feature lifetimes."""
import math

from .contracts import NodeState
from .training_state import merge_states


def vision_calls(batch):
    """verl evaluates images and videos separately, with a real dummy call for text-only VL batches."""
    calls = [(kind, [item["grid_thw"] for item in batch.get("media", ()) if item["kind"] == kind])
             for kind in ("image", "video")]
    return [(kind, grids) for kind, grids in calls if grids] or [("dummy", [[1, 4, 4]])]


def vision_input_work(batch, config):
    """Processor pixels cross the host link in FP32, before the GPU BF16 cast."""
    media = batch.get("media", ())
    if not media:
        return None
    elements = sum(math.prod(item["grid_thw"]) for item in media)
    elements *= config["in_channels"] * config["temporal_patch_size"] * config["patch_size"] ** 2
    grid = len(media) * 3 * 8
    return dict(pixel_elements=elements, fp32_bytes=elements * 4, bf16_bytes=elements * 2,
                grid_bytes=grid, transfer_bytes=elements * 4 + grid)


def frozen_vision_states(tasks, *, training, retain_fp32=False):
    """Apply tensor lifetimes from visual operators and their language consumers.

    Frozen visual outputs survive through the language microbatch, including
    checkpoint replay; internal visual tensors end at their actual last use.
    No measured frontend duration or aggregate workspace enters this ledger.
    """
    states, batches = {}, {}
    for task in tasks:
        if "/micro" in task.task_id:
            prefix, micro = task.task_id.rsplit("/micro", 1)
            batches.setdefault((task.rank, prefix, micro.split("/", 1)[0]), []).append(task)

    def add(task, state):
        states[task.task_id] = merge_states(states.get(task.task_id), state)

    for group in batches.values():
        calls = {}
        for task in group:
            details = getattr(task, "vision_metadata", None)
            if details and "call" in details:
                calls.setdefault(details["call"], []).append(task)
        if not calls:
            continue
        transfer = next((task for task in group if task.task_id.endswith("/vision/input/h2d")), None)
        pixel_view = None
        if transfer is not None:
            cast = next(task for task in group if task.task_id.endswith("/vision/input/cast"))
            loss_index = next((i for i, task in enumerate(group) if task.task_id.endswith("/loss")), None)
            end = group[loss_index - 1] if loss_index is not None else group[-1]
            fp32, grid = transfer.task_id + ":fp32_pixels", transfer.task_id + ":grid"
            pixel_view, device = cast.task_id + ":bf16_pixels", f"gpu:{transfer.rank}"
            pixels = cast.shape[0]
            add(transfer, NodeState(memory=((fp32, device, pixels * 4),
                (grid, device, transfer.memory_bytes - pixels * 4)),
                completed_bindings=((fp32, fp32), (grid, grid))))
            add(cast, NodeState(memory=((pixel_view, device, pixels * 2),),
                write_views=(fp32,), required_devices=((fp32, device),),
                completed_bindings=((pixel_view, pixel_view),), released_views=() if retain_fp32 else (fp32,)))
            input_users = []
            for call in calls.values():
                input_names = {tensor.name for tensor in call[0].vision_metadata["graph"]["input_tensors"]
                               if tensor.dtype == "bf16"}
                input_users.extend(task for task in call
                                   if input_names.intersection(task.vision_metadata["operator"].inputs))
            pixel_end = input_users[-1] if retain_fp32 else end
            add(pixel_end, NodeState(write_views=(pixel_view,), released_views=(pixel_view,)))
            retained_inputs = (fp32, grid) if retain_fp32 else (grid,)
            add(end, NodeState(write_views=retained_inputs, released_views=retained_inputs))

        retained = {}
        for call_id, call in calls.items():
            graph = call[0].vision_metadata["graph"]
            inputs = {tensor.name: tensor for tensor in graph["input_tensors"]}
            outputs = {tensor.name for tensor in graph["output_tensors"]}
            existing, last_use = set(inputs), {}
            for index, task in enumerate(call):
                for name in task.vision_metadata["operator"].inputs:
                    last_use[name] = index
            external = ({name: grid if tensor.dtype == "int64" else pixel_view for name, tensor in inputs.items()}
                        if pixel_view is not None else {})
            view = lambda name: external.get(name, call_id + ":" + name)
            device = f"gpu:{call[0].rank}"
            if pixel_view is None:
                add(call[0], NodeState(memory=tuple((view(name), device, tensor.nbytes) for name, tensor in inputs.items()),
                    completed_bindings=tuple((view(name), view(name)) for name in inputs)))
            for index, task in enumerate(call):
                operator = task.vision_metadata["operator"]
                produced = {tensor.name: tensor for tensor in operator.outputs}
                new = {name: tensor for name, tensor in produced.items() if name not in existing}
                released = {name for name in operator.inputs if last_use[name] == index and name not in outputs
                            and name not in produced and not (pixel_view is not None and name in inputs)}
                written = released | (produced.keys() & existing)
                kept = {name for name in new if name in outputs or last_use.get(name, -1) > index}
                reads = tuple(dict.fromkeys(view(name) for name in operator.inputs if name not in written))
                add(task, NodeState(memory=tuple((view(name), device, tensor.nbytes) for name, tensor in new.items()),
                    read_views=reads, write_views=tuple(view(name) for name in sorted(written)),
                    required_devices=tuple((name, device) for name in reads),
                    released_views=tuple(view(name) for name in sorted(released)),
                    completed_bindings=tuple((view(name), view(name)) for name in new if name in kept)))
                existing.difference_update(released)
                existing.update(kept)
            features = {"merger": graph["pooler"],
                        **{f"deepstack{i}": tensor for i, tensor in enumerate(graph["deepstack"])}}
            for name, tensor in features.items():
                retained.setdefault(name, []).append(view(tensor.name))
            remaining = tuple(view(name) for name in sorted(existing)
                              if not (pixel_view is not None and name in inputs))
            if remaining:
                add(group[-1], NodeState(write_views=remaining, released_views=remaining))
        for task in group:
            metadata = getattr(task, "vision_metadata", None)
            reads = tuple(retained.get(metadata.get("consume"), ())) if metadata else ()
            if reads:
                add(task, NodeState(read_views=reads,
                    required_devices=tuple((view, f"gpu:{task.rank}") for view in reads)))
    return states
