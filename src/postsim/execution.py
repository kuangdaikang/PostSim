"""Apply node storage transitions at times supplied by the execution backend."""
from .contracts import NodeState
from .errors import StateConflict, Unsupported


def execute_plan(backend, storage, plan, on_event=None):
    nodes = {op.operation_id: op for op in plan.operations if op.state is not None or op.optimizer_step is not None}
    if not nodes:
        return backend.execute(plan)
    if not backend.capabilities.node_state_events:
        raise Unsupported("The execution backend does not support node state events")
    active = {}

    def operation_event(event):
        if event.time_ns != backend.now_ns:
            raise StateConflict("Node event must use the backend's current time")
        state = nodes[event.operation_id].state or NodeState()
        owner = f"{plan.execution_id}/{event.operation_id}"
        if event.phase == "start":
            active[event.operation_id] = storage.admit(
                owner, state.memory, state.read_views, state.write_views, state.completed_bindings,
                state.required_devices, state.completed_aliases, state.released_views)
        elif event.phase == "complete":
            storage.finish(active.pop(event.operation_id), completed=True)
        else:
            raise StateConflict(f"Unknown node event phase: {event.phase}")
        if on_event is not None:
            on_event(event, state)

    try:
        return backend.execute(plan, on_operation=operation_event)
    finally:
        for admission in active.values():
            storage.finish(admission, completed=False)
