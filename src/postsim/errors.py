class PostSimError(Exception):
    """A diagnosed model, coverage, protocol or execution failure."""
    code = "error"


class Unsupported(PostSimError):
    code = "unsupported"


class CoverageMissing(PostSimError):
    code = "coverage_missing"


class CapacityExceeded(PostSimError):
    code = "capacity_exceeded"


class StateConflict(PostSimError):
    code = "state_conflict"


class BackendFailure(PostSimError):
    code = "backend_failure"
