"""Operator inputs for the BF16 Triton MoE reference implementation.

Parallel layouts supply gathered rows and local expert counts. Cost keys contain
only those operator dimensions, never deployment degrees or model identities.
"""
import heapq


def moe_kernel_config(tokens, local_experts):
    """vLLM 0.24 BF16 get_default_config; tuned device tables are not assumed."""
    block_m = 16 if tokens <= 32 else 32 if tokens <= 96 else 64 if tokens <= 512 else 128
    return {"BLOCK_SIZE_M": block_m, "BLOCK_SIZE_N": 64 if tokens <= 64 else 128,
            "BLOCK_SIZE_K": 128 if tokens <= 64 else 64,
            "GROUP_SIZE_M": 16 if tokens // local_experts > 128 else 1,
            "SPLIT_K": 1, "num_warps": 4 if tokens <= 128 else 8,
            "num_stages": 4 if tokens <= 32 else 3}


def moe_operator_keys(*, gate_tokens, gathered_tokens, hidden, intermediate,
                      global_experts, top_k, expert_counts):
    """Gate, dispatched expert operators, and output-copy keys in call order.

    Inactive local experts retain zero counts in sequence_lengths.
    """
    local_experts = len(expert_counts)
    counts = tuple(expert_counts)
    shape = gathered_tokens, top_k, global_experts, local_experts
    assignment = (("vllm_moe_metadata", "bf16", (1,), ())
                  if local_experts == global_experts and gathered_tokens * top_k * 4 <= global_experts
                  else ("vllm_moe_align", "bf16", shape, ()))
    return (
        (("gemm_nt", "bf16", (gate_tokens, global_experts, hidden), ()),
         ("vllm_moe_topk", "bf16", (gate_tokens, global_experts, top_k), ())),
        (assignment,
         ("vllm_moe_gemm_up", "bf16", (*shape, 2 * intermediate, hidden), counts),
         ("silu_and_mul", "bf16", (gathered_tokens * top_k, intermediate), ()),
         ("vllm_moe_gemm_down", "bf16", (*shape, hidden, intermediate), counts),
         ("vllm_moe_sum", "bf16", (gathered_tokens, top_k, hidden), ())),
        (("tensor_copy", "bf16", (gate_tokens * hidden,), ()),))


def moe_routing_ids(tokens, top_k, global_experts, expert_counts):
    """Build valid top-k stimulus with the requested local count histogram.

    Local experts occupy the first columns; remaining assignments are spread
    evenly over remote experts. No expert can occur twice in a token's row.
    This helper is for isolated operator acquisition, not functional routing.
    """
    counts = list(expert_counts)
    remaining = tokens * top_k - sum(counts)
    remote = global_experts - len(counts)
    if (not 1 <= top_k <= global_experts or remaining < 0
            or any(not 0 <= count <= tokens for count in counts)
            or (remote == 0 and remaining) or remaining > remote * tokens):
        raise ValueError("Local counts cannot form the requested top-k routing")
    if remote:
        base, extra = divmod(remaining, remote)
        counts.extend(base + (index < extra) for index in range(remote))
    heap = [(-count, index) for index, count in enumerate(counts) if count]
    heapq.heapify(heap)
    rows = []
    for _ in range(tokens):
        selected = [heapq.heappop(heap) for _ in range(top_k)]
        rows.append([index for _, index in selected])
        for negative, index in selected:
            if negative < -1:
                heapq.heappush(heap, (negative + 1, index))
    return rows
