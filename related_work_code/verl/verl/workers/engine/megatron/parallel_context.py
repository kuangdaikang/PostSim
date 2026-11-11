"""Megatron process-group state for sequential, colocated training roles."""

from functools import wraps

from megatron.core import parallel_state as mpu


def _capture():
    return {
        name: value.copy() if isinstance(value, (dict, list)) else value
        for name, value in vars(mpu).items()
        if name.startswith("_") and (name.isupper() or name == "_global_process_group_list")
    }


_EMPTY_STATE = _capture()
_CONTEXTS = {}
_ACTIVE = None


def _restore(state):
    # initialize_model_parallel also introduces state fields lazily.
    for name in _capture().keys() - state.keys():
        delattr(mpu, name)
    vars(mpu).update({name: value.copy() if isinstance(value, (dict, list)) else value
                      for name, value in state.items()})


class ModelParallelContext:
    @classmethod
    def get(cls, key, initialize):
        global _ACTIVE
        if key in _CONTEXTS:
            context = _CONTEXTS[key]
            context.activate()
            return context
        if not _CONTEXTS and mpu.is_initialized():
            raise RuntimeError("Create Megatron engine contexts before external model-parallel initialization")
        previous = _ACTIVE
        if previous is not None:
            previous.state = _capture()
        # Do not destroy existing groups: the other role still owns them.
        _restore(_EMPTY_STATE)
        try:
            initialize()
        except Exception:
            _restore(previous.state if previous is not None else _EMPTY_STATE)
            raise
        context = cls()
        context.state = _capture()
        _CONTEXTS[key] = context
        _ACTIVE = context
        return context

    def activate(self):
        global _ACTIVE
        if _ACTIVE is self:
            return
        if _ACTIVE is not None:
            _ACTIVE.state = _capture()
        _restore(self.state)
        _ACTIVE = self

    def iterate(self, values):
        iterator = iter(values)
        while True:
            self.activate()
            try:
                value = next(iterator)
            except StopIteration:
                return
            yield value


def use_model_parallel_context(function):
    @wraps(function)
    def call(self, *args, **kwargs):
        self._parallel_context.activate()
        return function(self, *args, **kwargs)

    return call
