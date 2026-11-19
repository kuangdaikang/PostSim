"""Core contracts contain no vendor imports and no event queue."""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Protocol

if TYPE_CHECKING:
    from .state import StorageLedger


@dataclass(frozen=True)
class MediaInput:
    media_id: str
    kind: str
    grid_thw: tuple[int, int, int]
    token_spans: tuple[tuple[int, int], ...]  # prompt offset, visual-token count


@dataclass(frozen=True)
class Request:
    sample_id: str
    group_id: str
    round_id: int
    prompt_tokens: int
    version: int
    media: tuple[MediaInput, ...] = ()


@dataclass(frozen=True)
class OutcomePlan:
    request: Request
    output_tokens: int
    provenance: str


@dataclass(frozen=True)
class GeneratedSample:
    request: Request
    output_tokens: int
    provenance: str


@dataclass(frozen=True)
class UpdateStep:
    epoch_id: int
    minibatch_id: int
    sample_ids: tuple[str, ...]


@dataclass(frozen=True)
class Command:
    command_id: str
    role: str
    round_id: int
    sample_ids: tuple[str, ...]
    input_version: int
    output_version: int | None = None
    steps: tuple[UpdateStep, ...] = ()
    component: str = "actor"


@dataclass(frozen=True)
class NodeState:
    memory: tuple[tuple[str, str, int], ...] = ()
    read_views: tuple[str, ...] = ()
    write_views: tuple[str, ...] = ()
    completed_bindings: tuple[tuple[str, str], ...] = ()
    required_devices: tuple[tuple[str, str], ...] = ()
    completed_aliases: tuple[tuple[str, str], ...] = ()  # new view, existing source view
    released_views: tuple[str, ...] = ()  # remove only after node completion


@dataclass(frozen=True, slots=True)
class Operation:
    operation_id: str
    kind: str
    rank: int
    duration_ns: int
    depends_on: tuple[str, ...] = ()
    communication_bytes: int = 0
    memory_bytes: int = 0
    communication_group: str = "world"
    state: NodeState | None = None
    optimizer_step: int | None = None  # local rank's completion of an outer command step
    transfer_path: tuple[str, ...] = ()  # physical resources shared by CPU/device copies
    peer_bytes: tuple[tuple[int, ...], ...] = ()  # AllToAll input matrix in communication-group rank order


@dataclass(frozen=True)
class OperationEvent:
    operation_id: str
    rank: int
    phase: str
    time_ns: int


@dataclass(frozen=True)
class ExecutionPlan:
    command: Command
    operations: tuple[Operation, ...]
    memory: tuple[tuple[str, str, int], ...]  # reserved allocation id, device, bytes
    read_views: tuple[str, ...]
    write_views: tuple[str, ...]
    cost_provenance: str
    fragment_id: str = ""
    completed_bindings: tuple[tuple[str, str], ...] = ()  # ready only after native completion
    required_devices: tuple[tuple[str, str], ...] = ()  # logical view, device
    optimizer_step: int | None = None  # index into the outer actor command's steps

    @property
    def execution_id(self) -> str:
        return f"{self.command.command_id}:{self.fragment_id}" if self.fragment_id else self.command.command_id


@dataclass(frozen=True)
class Completion:
    command_id: str
    start_ns: int
    end_ns: int
    per_rank: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Capabilities:
    ranks: tuple[int, ...]
    operation_kinds: tuple[str, ...]
    boundary: str
    concurrent_roles: bool
    external_graph_types: tuple[str, ...] = ()
    node_state_events: bool = False


class ExecutionBackend(Protocol):
    @property
    def now_ns(self) -> int: ...
    @property
    def capabilities(self) -> Capabilities: ...
    def execute(self, plan: ExecutionPlan, *, on_operation: Callable[[OperationEvent], None] | None = None) -> Completion: ...
    def close(self) -> None: ...


class RoleModel(Protocol):
    def prepare(self, command: Command, outcomes: tuple[OutcomePlan, ...],
                samples: dict[str, GeneratedSample]) -> tuple[ExecutionPlan, ...]: ...


class GenerationExecutor(RoleModel, Protocol):
    """A dynamic role may submit several native graphs before completing."""
    def attach_storage(self, storage: "StorageLedger") -> None: ...
    def execute(self, plan: ExecutionPlan, outcomes: tuple[OutcomePlan, ...]) -> Completion: ...
    def report(self) -> dict: ...
