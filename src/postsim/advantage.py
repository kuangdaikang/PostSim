"""Shape-only CPU work for verl's synchronous GAE/returns calculation."""
import math


def estimate_gae(batch_size, response_length, *, memory_bandwidth_bytes_per_s, submission_ns):
    """Estimate the padded CPU recurrence, without rewards or value contents.

    Each response position updates delta, next value and the GAE accumulator.
    The unfused reference expressions perform about 35 FP32 element accesses
    per sample/position. Stack, returns and masked whitening add approximately
    25 accesses. This is a memory-traffic proxy, not a CPU instruction model.
    One coarse submission is charged per recurrence step and per final stage;
    it is NOT a separate charge for every scalar expression or tensor access.
    """
    if (type(batch_size) is not int or type(response_length) is not int
            or batch_size < 1 or response_length < 1
            or not math.isfinite(memory_bandwidth_bytes_per_s)
            or memory_bandwidth_bytes_per_s <= 0 or submission_ns < 0):
        raise ValueError("GAE requires positive batch/length/bandwidth and nonnegative submission cost")
    elements = batch_size * response_length
    memory_bytes = elements * (35 + 25) * 4
    submissions = response_length + 3  # recurrence; stack, returns, whitening
    memory_ns = math.ceil(memory_bytes / memory_bandwidth_bytes_per_s * 1e9)
    submit_ns = submissions * submission_ns
    return {"duration_ns": memory_ns + submit_ns,
            "batch_size": batch_size, "response_length": response_length,
            "memory_bytes": memory_bytes, "recurrence_steps": response_length,
            "submission_transactions": submissions,
            "memory_service_ns": memory_ns, "submission_service_ns": submit_ns,
            "source": "verl CPU GAE/returns: padded FP32 traffic proxy plus shared per-step submission preset",
            "limitation": "Analytical estimate; CPU cache/vectorization, mask dtype conversions and software efficiency are not independently calibrated"}
