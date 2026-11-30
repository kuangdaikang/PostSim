"""Clock translation for native backends executing non-overlapping roles.

The active native backend owns time and resources inside its phase. This layer
adds no event queue and makes no claim of cross-backend concurrent contention.
"""
from contextlib import contextmanager
from dataclasses import replace

from ..errors import BackendFailure, Unsupported


class SynchronousBackends:
    def __init__(self, event_backend, *, training_backend=None):
        if event_backend.capabilities.concurrent_roles:
            raise Unsupported("Synchronous clock translation requires isolated role phases")
        self.event_backend = event_backend
        self.training_backend = training_backend
        if training_backend is not None and not set(event_backend.capabilities.ranks) <= set(training_backend.capabilities.ranks):
            raise Unsupported("Serving ranks must belong to the native physical GPU pool")
        self.capabilities = event_backend.capabilities
        if training_backend is not None:
            self.capabilities = replace(self.capabilities, ranks=training_backend.capabilities.ranks,
                operation_kinds=tuple(dict.fromkeys(self.capabilities.operation_kinds
                                                   + training_backend.capabilities.operation_kinds)))
        self.offset_ns = 0
        self.external_start = None
        self.elapsed_ns = 0

    @property
    def now_ns(self):
        if self.external_start is not None:
            return self.external_start + self.elapsed_ns
        return self.event_backend.now_ns + self.offset_ns

    def _completion(self, completion):
        return replace(completion, start_ns=completion.start_ns + self.offset_ns,
                       end_ns=completion.end_ns + self.offset_ns,
                       per_rank=tuple((rank, tick + self.offset_ns) for rank, tick in completion.per_rank))

    def execute(self, plan, *, on_operation=None):
        if self.external_start is not None:
            raise Unsupported("A graph cannot overlap another native backend's phase")
        if self.training_backend is not None and plan.command.role in ("update", "update_critic", "values", "old_log_prob", "reference", "sleep", "publish", "world_predict", "media_input", "reward_state"):
            start, native_start = self.now_ns, self.training_backend.now_ns
            with self.external_phase() as advance:
                def observe_training(event):
                    advance(event.time_ns - native_start)
                    on_operation(replace(event, time_ns=self.now_ns))

                try:
                    completion = self.training_backend.execute(
                        plan, on_operation=observe_training if on_operation is not None else None)
                finally:
                    advance(self.training_backend.now_ns - native_start)
                return replace(completion, start_ns=start, end_ns=self.now_ns,
                               per_rank=tuple((rank, start + tick - native_start)
                                              for rank, tick in completion.per_rank))

        def observe(event):
            on_operation(replace(event, time_ns=event.time_ns + self.offset_ns))

        return self._completion(self.event_backend.execute(
            plan, on_operation=observe if on_operation is not None else None))

    def execute_graph(self, command_id, prefix):
        if self.external_start is not None:
            raise Unsupported("A graph cannot overlap another native backend's phase")
        return self._completion(self.event_backend.execute_graph(command_id, prefix))

    def execute_stream(self, command_id, bootstrap_prefix, on_ready, *, rank_groups):
        if self.external_start is not None:
            raise Unsupported("Generation cannot overlap another native backend's phase")
        def ready(rank, iteration, tick):
            return on_ready(rank, iteration, tick + self.offset_ns)
        return self._completion(self.event_backend.execute_stream(command_id, bootstrap_prefix, ready, rank_groups=rank_groups))

    def transfer(self, messages, on_complete):
        """KV handoffs remain inside the active inference backend's timeline."""
        return self.event_backend.transfer(messages, lambda tick: on_complete(tick + self.offset_ns))

    def prepare_media(self, rank, size, path, cast_ns, on_event):
        if self.training_backend is None:
            raise Unsupported("Media upload needs configured host transfer resources")
        return self.event_backend.prepare_media(rank, size, path, self.training_backend.transfer_resources,
            cast_ns, lambda phase, tick: on_event(phase, tick + self.offset_ns))

    @contextmanager
    def serving_session(self, event_backend):
        """Run another native inference session on the same serial timeline."""
        if self.external_start is not None:
            raise Unsupported("Inference sessions cannot overlap a native phase")
        if not set(event_backend.capabilities.ranks) <= set(self.capabilities.ranks):
            raise Unsupported("Inference ranks must belong to the physical resource pool")
        previous = self.event_backend
        start = self.now_ns
        self.event_backend = event_backend
        self.offset_ns = start - event_backend.now_ns
        try:
            yield
        finally:
            end = self.now_ns
            self.event_backend = previous
            self.offset_ns = end - previous.now_ns

    @contextmanager
    def external_phase(self):
        if self.external_start is not None:
            raise Unsupported("Native role phases cannot overlap")
        self.external_start = self.now_ns
        self.elapsed_ns = 0

        def advance(elapsed_ns):
            if type(elapsed_ns) is not int or elapsed_ns < self.elapsed_ns:
                raise BackendFailure("Native phase time must advance monotonically")
            self.elapsed_ns = elapsed_ns

        try:
            yield advance
        finally:
            self.offset_ns += self.elapsed_ns
            self.external_start = None

    def close(self):
        if self.training_backend is not None:
            self.training_backend.close()
        self.event_backend.close()
