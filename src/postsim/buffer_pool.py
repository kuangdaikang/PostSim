"""Stage-level preparation costs from existing major tensor budgets.

One retained pool per training rank, with reusable free capacity. The budget
pass has no clock: it projects the declared states in graph emission order.
Native execution still owns overlap and live-tensor capacity checks. This
estimate does not model allocator blocks, streams, fragmentation or scratch.
"""
from copy import deepcopy
from dataclasses import replace
import json

from .contracts import NodeState, Operation
from .errors import CoverageMissing


class BufferCosts:
    def __init__(self, profile, hardware):
        if profile["hardware"] != hardware or profile["allocator"] != "native_expandable_segments":
            raise CoverageMissing("Buffer costs require the measured hardware and expandable allocator")
        self.profile = profile
        self.points = {}
        for phase in ("growth", "release"):
            rows = sorted(profile["points"][phase], key=lambda r: r["bytes"])
            if not rows or any(type(r[k]) is not int or r[k] < 1 for r in rows for k in ("bytes", "duration_ns")):
                raise ValueError("Buffer cost anchors need positive integer bytes and nanoseconds")
            if len({r["bytes"] for r in rows}) != len(rows):
                raise ValueError("Duplicate buffer cost anchors")
            self.points[phase] = [{"bytes": 0, "duration_ns": 0}, *rows]

    @classmethod
    def from_path(cls, path, hardware):
        return cls(json.loads(path.read_text()), hardware)

    def cost(self, phase, size):
        if size == 0:
            return 0
        rows = self.points[phase]
        for left, right in zip(rows, rows[1:]):
            if left["bytes"] <= size <= right["bytes"]:
                fraction = (size - left["bytes"]) / (right["bytes"] - left["bytes"])
                return round(left["duration_ns"] + fraction * (right["duration_ns"] - left["duration_ns"]))
        raise CoverageMissing(f"Buffer {phase} of {size} bytes exceeds measured coverage")


def project_budget(plan, storage):
    """Reuse tensor identity/lifetimes for a serial budget estimate, not timing."""
    projected = deepcopy(storage)
    projected.peak_bytes = {d: projected.used(d) for d in projected.capacities}
    # A serial estimate must not reject a schedule before native admission.
    for op in plan.operations:
        if op.state is not None:
            for _, device, size in op.state.memory:
                projected.capacities[device] += size
    for op in plan.operations:
        s = op.state
        if s is not None:
            admission = projected.admit(op.operation_id, s.memory, s.read_views, s.write_views,
                s.completed_bindings, s.required_devices, s.completed_aliases, s.released_views)
            projected.finish(admission, completed=True)
    projected.capacities = dict(storage.capacities)
    return projected


class StageBufferPool:
    roles = ("old_log_prob", "reference", "update")

    def __init__(self, costs):
        self.costs = costs
        self.reserved = {}
        self.records = []
        self.pending = {}

    def prepare(self, plan, storage):
        role = plan.command.role
        if role not in (*self.roles, "publish"):
            return plan
        ranks = sorted({op.rank for op in plan.operations})
        record = {"execution_id": plan.execution_id, "role": role, "status": "prepared", "ranks": {}}
        operations = list(plan.operations)
        if role in self.roles:
            projected = project_budget(plan, storage)
            preparations = []
            for rank in ranks:
                device = f"gpu:{rank}"
                before = max(self.reserved.get(rank, 0), storage.used(device))
                required = projected.peak_bytes[device]
                growth = max(0, required - before)
                duration = self.costs.cost("growth", growth)
                record["ranks"][rank] = {"reserved_before": before, "budget_bytes": required,
                    "growth_bytes": growth, "duration_ns": duration, "reserved_after": max(before, required)}
                if growth:
                    name = f"{plan.execution_id}/r{rank}/prepare_buffers"
                    preparations.append(Operation(name, "host", rank, duration, state=NodeState()))
                    operations = [replace(op, depends_on=(name,)) if op.rank == rank and not op.depends_on else op
                                  for op in operations]
            operations = preparations + operations
        else:
            for rank in ranks:
                live = storage.used(f"gpu:{rank}")  # Rollout weights/KV are asleep here.
                before = max(self.reserved.get(rank, 0), live)
                released = before - live
                duration = self.costs.cost("release", released)
                record["ranks"][rank] = {"reserved_before": before, "live_bytes": live,
                    "release_bytes": released, "duration_ns": duration, "reserved_after": live}
                targets = [op for op in operations if op.rank == rank and op.operation_id.endswith("/actor_cache_release")]
                if len(targets) != 1:
                    raise CoverageMissing("Buffer pool release requires the colocated publication boundary")
                operations = [replace(op, duration_ns=duration) if op is targets[0] else op for op in operations]
        self.pending[plan.execution_id] = record
        self.records.append(record)
        return replace(plan, operations=tuple(operations), cost_provenance=plan.cost_provenance +
                       "; stage buffer growth/release: " + self.costs.profile["source"])

    def completed(self, plan, time_ns):
        record = self.pending.pop(plan.execution_id, None)
        if record is not None:
            self.reserved.update({rank: row["reserved_after"] for rank, row in record["ranks"].items()})
            record.update(status="completed", completed_ns=time_ns)

    def report(self):
        return {"scope": "Serial major-tensor budget estimates pool growth; one host preparation per rank/stage. "
                         "Native DAG keeps internal dependencies; its overlapping tensor capacity remains authoritative.",
                "limitations": ["No fragmentation or stream-specific pools; preparation is aggregated before the stage.",
                                "Pool estimates do not add duplicate allocations to the live-tensor ledger.",
                                "Publication release replaces the fixed cache cost; small publication buffer preparation omitted."],
                "cost_source": self.costs.profile["source"], "records": self.records}
