"""Independent CPU submission and GPU readiness for resident actor forwards."""
from dataclasses import replace
import json
from pathlib import Path

from .contracts import Operation
from .errors import CoverageMissing


class ForwardHostCosts:
    """Exact host service measurements; GPU shape scaling does not apply."""

    def __init__(self, data, *, source="host service measurements"):
        if (data.get("resource") != "host" or data.get("role") != "old_log_prob"
                or data.get("packed_position_scalar_read") is not True):
            raise ValueError("Forward host costs require the old-logprob packed-position host contract")
        self.source = source
        self.costs = {}
        for entry in data["entries"]:
            key = (entry["kernel"], entry["dtype"], tuple(entry["shape"]),
                   tuple(entry.get("sequence_lengths", ())))
            if (entry.get("scaling", "none") != "none" or not entry.get("source")
                    or type(entry["duration_ns"]) is not int or entry["duration_ns"] < 0):
                raise ValueError("Host costs need exact nonnegative nanoseconds and a measurement source")
            if key in self.costs:
                raise ValueError(f"Duplicate host service cost: {key}")
            self.costs[key] = entry["duration_ns"]

    @classmethod
    def from_path(cls, path):
        path = Path(path)
        return cls(json.loads(path.read_text()), source=str(path))

    def _duration(self, key):
        try:
            return self.costs[key]
        except KeyError as exc:
            raise CoverageMissing(f"No exact forward host service cost for {key}") from exc

    def apply(self, tasks, operations, units):
        """Retain GPU work/state, adding a rank-local CPU submission chain.

        A packed-position Python scalar read waits for the existing RoPE GPU
        prefix. Other CPU submission nodes can run ahead of GPU completion.
        Tiny packed-position GPU kernels remain outside the major-op model.
        """
        result, tails, ropes = [], {}, {}

        def host(task, suffix, duration, after=()):
            identifier = task.task_id + "/" + suffix
            dependencies = tuple(dict.fromkeys(p for p in (tails.get(task.rank), *after) if p))
            result.append(Operation(identifier, "host", task.rank, duration, dependencies))
            tails[task.rank] = identifier
            return identifier

        def control(task, method, unit):
            layout = units[unit]
            key = (method, "uint8", (layout["parameters"], layout["shard_numel"]), ())
            return host(task, method + "/" + unit, self._duration(key))

        for task, operation in zip(tasks, operations):
            if task.kernel == "fsdp_param_cast":
                control(task, "fsdp_pre_submit", task.unit)
            if task.kernel == "flash_attention_varlen":
                host(task, "scalar_ready", 0, after=(ropes[task.rank],))
            if task.kind == "compute":
                submitted = host(task, "host_submit", self._duration(task.cost_key))
                operation = replace(operation, depends_on=(*operation.depends_on, submitted))
            result.append(operation)
            if task.kernel == "rope":
                ropes[task.rank] = task.task_id
            if (task.kernel == "embedding" or task.task_id.endswith("/forward/mlp_residual")
                    or task.task_id.endswith("/lm_head")):
                control(task, "fsdp_post_submit", task.unit)
                if task.unit == "lm_head":
                    # The outer model returns before verl computes logprobs/entropy.
                    control(task, "fsdp_post_submit", "root")
        return tuple(result)
