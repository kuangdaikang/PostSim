"""Allocation identity, aliases and admission leases; no allocator fidelity claim."""
from dataclasses import dataclass, field

from .errors import CapacityExceeded, StateConflict


@dataclass
class Allocation:
    device: str
    size_bytes: int
    readers: set[str] = field(default_factory=set)
    writer: str | None = None


@dataclass(frozen=True)
class Admission:
    owner: str
    transient: tuple[str, ...]
    read_allocations: tuple[str, ...]
    write_allocations: tuple[str, ...]
    completed_bindings: tuple[tuple[str, str], ...] = ()
    completed_aliases: tuple[tuple[str, str], ...] = ()
    released_views: tuple[str, ...] = ()


class StorageLedger:
    def __init__(self, capacities: dict[str, int]):
        if not capacities or any(type(x) is not int or x < 0 for x in capacities.values()):
            raise ValueError("Capacities must be nonnegative integer bytes")
        self.capacities = dict(capacities)
        self.allocations: dict[str, Allocation] = {}
        self.views: dict[str, str] = {}
        self._used_bytes = {device: 0 for device in capacities}
        self.peak_bytes = {device: 0 for device in capacities}
        self._admissions: dict[str, Admission] = {}

    def used(self, device: str) -> int:
        return self._used_bytes.get(device, 0)

    def allocate(self, allocation_id: str, device: str, size: int) -> None:
        if allocation_id in self.allocations or device not in self.capacities:
            raise StateConflict(f"Duplicate allocation or unknown device: {allocation_id}/{device}")
        if type(size) is not int or size < 0:
            raise ValueError("Allocation bytes must be a nonnegative integer")
        if self.used(device) + size > self.capacities[device]:
            raise CapacityExceeded(f"{device}: requires {size} additional bytes; "
                                   f"{self.used(device)}/{self.capacities[device]} used")
        self.allocations[allocation_id] = Allocation(device, size)
        self._used_bytes[device] += size
        self.peak_bytes[device] = max(self.peak_bytes[device], self.used(device))

    def bind(self, view: str, allocation_id: str) -> None:
        if view in self.views or allocation_id not in self.allocations:
            raise StateConflict(f"Invalid view binding: {view}/{allocation_id}")
        if any(view in dict(a.completed_bindings + a.completed_aliases) or allocation_id in a.transient
               for a in self._admissions.values()):
            raise StateConflict(f"Binding is reserved by an active execution: {view}/{allocation_id}")
        self.views[view] = allocation_id

    def unbind(self, view: str) -> None:
        if view not in self.views:
            raise StateConflict(f"Unknown logical view: {view}")
        a = self.allocations[self.views[view]]
        if a.readers or a.writer:
            raise StateConflict(f"View allocation is still leased: {view}")
        del self.views[view]

    def release(self, allocation_id: str) -> None:
        allocation = self.allocations[allocation_id]
        if allocation.readers or allocation.writer:
            raise StateConflict(f"Allocation still leased: {allocation_id}")
        if allocation_id in self.views.values():
            raise StateConflict(f"Allocation still has logical views: {allocation_id}")
        del self.allocations[allocation_id]
        self._used_bytes[allocation.device] -= allocation.size_bytes

    def admit(self, owner: str, transient: tuple[tuple[str, str, int], ...],
              reads: tuple[str, ...], writes: tuple[str, ...],
              completed_bindings: tuple[tuple[str, str], ...] = (),
              required_devices: tuple[tuple[str, str], ...] = (),
              completed_aliases: tuple[tuple[str, str], ...] = (),
              released_views: tuple[str, ...] = ()) -> Admission:
        if owner in self._admissions:
            raise StateConflict(f"Admission owner is already active: {owner}")
        try:
            read_ids = set(self.views[v] for v in reads)
            write_ids = set(self.views[v] for v in writes)
        except KeyError as exc:
            raise StateConflict(f"Unknown logical view: {exc}") from exc
        for view, device in required_devices:
            if view not in reads + writes or self.allocations[self.views[view]].device != device:
                raise StateConflict(f"Execution requires {view} on {device}")
        binding_views = [view for view, _ in completed_bindings + completed_aliases]
        reserved_views = {view for a in self._admissions.values() for view, _ in a.completed_bindings + a.completed_aliases}
        targets = {allocation_id for allocation_id, _, _ in transient}
        if len(binding_views) != len(set(binding_views)) or reserved_views.intersection(binding_views):
            raise StateConflict("Duplicate or already reserved completion binding")
        for view, target in completed_bindings:
            if target not in targets or (view in self.views and view not in writes):
                raise StateConflict(f"Completion binding needs a reserved target and exclusive source: {view}/{target}")
        alias_targets = []
        for view, source in completed_aliases:
            if view in self.views or source not in reads + writes:
                raise StateConflict(f"Completion alias needs a new view and leased source: {view}/{source}")
            alias_targets.append((view, self.views[source]))
        if (len(released_views) != len(set(released_views))
                or any(view not in writes or view in binding_views for view in released_views)):
            raise StateConflict("Completion release needs an exclusive existing view and cannot rebind that view")
        read_ids -= write_ids
        for allocation_id in read_ids | write_ids:
            a = self.allocations[allocation_id]
            if a.writer or (allocation_id in write_ids and a.readers):
                raise StateConflict(f"Conflicting allocation access: {allocation_id}")
        created = []
        old_peak = {device: self.peak_bytes[device] for _, device, _ in transient if device in self.peak_bytes}
        try:
            for allocation_id, device, size in transient:
                self.allocate(allocation_id, device, size)
                created.append(allocation_id)
        except Exception:
            for allocation_id in created:
                allocation = self.allocations.pop(allocation_id)
                self._used_bytes[allocation.device] -= allocation.size_bytes
            self.peak_bytes.update(old_peak)
            raise
        for allocation_id in read_ids:
            self.allocations[allocation_id].readers.add(owner)
        write_ids.update(created)
        for allocation_id in write_ids:
            self.allocations[allocation_id].writer = owner
        admission = Admission(owner, tuple(created), tuple(sorted(read_ids)), tuple(sorted(write_ids)),
                              completed_bindings, tuple(alias_targets), released_views)
        self._admissions[owner] = admission
        return admission

    def finish(self, admission: Admission, completed: bool = False) -> None:
        if self._admissions.get(admission.owner) != admission:
            raise StateConflict("Admission is not active or has already finished")
        for allocation_id in admission.read_allocations:
            self.allocations[allocation_id].readers.remove(admission.owner)
        for allocation_id in admission.write_allocations:
            if self.allocations[allocation_id].writer != admission.owner:
                raise StateConflict("Write lease owner mismatch")
            self.allocations[allocation_id].writer = None
        old_sources = set()
        retained = set()
        if completed:
            for view in admission.released_views:
                old_sources.add(self.views.pop(view))
            for view, target in admission.completed_bindings + admission.completed_aliases:
                if view in self.views:
                    old_sources.add(self.views[view])
                self.views[view] = target
                retained.add(target)
        for allocation_id in admission.transient:
            if allocation_id not in retained:
                self.release(allocation_id)
        for allocation_id in old_sources:
            if allocation_id not in self.views.values():
                self.release(allocation_id)
        del self._admissions[admission.owner]

    def snapshot(self) -> dict:
        return {"used_bytes": {d: self.used(d) for d in self.capacities},
                "peak_bytes": dict(self.peak_bytes), "views": dict(self.views),
                "allocations": {k: {"device": a.device, "bytes": a.size_bytes,
                                      "readers": sorted(a.readers), "writer": a.writer}
                                for k, a in self.allocations.items()}}


class VersionState:
    def __init__(self):
        self.training_version = self.published_version = 0
        self.critic_version = 0
        self.updates: list[dict] = []
        self.publications: list[dict] = []

    def update(self, parent: int, version: int, sample_ids: tuple[str, ...],
               round_id: int, epoch_id: int, minibatch_id: int, completed_ns: int, *, component="actor") -> None:
        current = self.for_component(component)
        if parent != current or version != parent + 1:
            raise StateConflict("Update must consume the current training version")
        record = {"component": component, "parent": parent, "version": version, "samples": list(sample_ids),
                  "round": round_id, "epoch": epoch_id, "minibatch": minibatch_id,
                  "completed_ns": completed_ns}
        self.updates.append(record)
        if component == "actor":
            self.training_version = version
        else:
            self.critic_version = version

    def for_component(self, component):
        if component == "actor":
            return self.training_version
        if component == "critic":
            return self.critic_version
        raise StateConflict(f"No trainable component: {component}")

    def publish(self, version: int, completed_ns: int) -> None:
        if version != self.training_version:
            raise StateConflict("Cannot publish an obsolete training version")
        self.published_version = version
        self.publications.append({"version": version, "completed_ns": completed_ns})

    def snapshot(self) -> dict:
        return {"training_version": self.training_version,
                "critic_version": self.critic_version,
                "published_version": self.published_version,
                "updates": list(self.updates),
                "publications": list(self.publications)}
