"""Major device work for the existing unfused training kernel implementations.

Bytes are a traffic proxy, not an exact cache/allocator simulation. A measured
implementation efficiency accounts for repeated kernel passes and cache reuse.
Backward, GEMM orientations and implementation names remain separate families.
"""
from dataclasses import dataclass
import math

from .moe_costs import moe_kernel_config


@dataclass(frozen=True)
class OperatorWork:
    flops: float
    memory_bytes: float
    compute_path: str
    features: tuple[float, ...] = ()

    def __post_init__(self):
        if (not all(math.isfinite(v) and v >= 0 for v in (self.flops, self.memory_bytes))
                or self.flops + self.memory_bytes <= 0
                or any(not math.isfinite(v) or v <= 0 for v in self.features)):
            raise ValueError("Operator work needs nonnegative finite work and positive features")


def operator_cost_reference(key):
    """A compatible measured precision, without changing kernel implementation."""
    kernel, dtype, shape, lengths = key
    if kernel == "torch/reorder" and dtype == "int64":
        # Contiguous materialization only moves bits. Retain the actual INT64
        # traffic in world_operator_work and reuse the measured copy efficiency.
        return kernel, "fp32", shape, lengths
    if kernel == "adamw" and len(shape) == 5:
        return kernel, "fp32", shape[:2], lengths
    if kernel == "init_optimizer_moments" and len(shape) == 4:
        return kernel, "fp32", (*shape[:2], 2), lengths
    # These implementations accept either floating dtype. Fused attention,
    # fixed-direction casts and implementation-specific MoE kernels do not
    # inherit this rule merely because their arithmetic can be counted.
    if kernel in ("gemm_nt", "gemm_nn", "gemm_tn", "gemm_nt_bias",
                  "grouped_gemm_nt", "grouped_gemm_nn", "grouped_gemm_tn",
                  "embedding", "embedding_backward", "rms_norm", "rms_norm_backward",
                  "rotary_embedding", "rope", "rope_backward", "add", "multiply",
                  "multiply_backward", "silu", "silu_backward", "temperature_scale",
                  "gradient_zero", "tensor_copy", "grad_norm", "grad_clip", "last_token_pool"):
        return kernel, "fp32" if dtype == "bf16" else "bf16", shape, lengths
    if kernel in ("entropy_from_logits", "vocab_parallel_cross_entropy",
                  "vocab_parallel_cross_entropy_backward"):
        # Native CE promotes to FP32 internally for either input dtype; the
        # entropy implementation accepts both. Reuse the existing precision
        # scaling rule rather than requiring a new implementation profile.
        return kernel, "fp32" if dtype == "bf16" else "bf16", shape, lengths
    return key


def operator_work(key):
    kernel, dtype, shape, lengths = key
    zero_counts = kernel in ("moe_chunk_sort", "vllm_moe_gemm_up", "vllm_moe_gemm_down")
    if (dtype not in ("bf16", "fp32") or not shape or any(n <= 0 for n in shape)
            or any(n < 0 if zero_counts else n <= 0 for n in lengths)):
        raise KeyError(f"Unsupported device work: {key}")
    size = 2 if dtype == "bf16" else 4
    features = tuple(shape)
    scalar = "fp32"

    def work(flops, memory_bytes, path=scalar, feature=features):
        return OperatorWork(flops, memory_bytes, path, feature)

    if kernel in ("gemm_nt", "gemm_nn", "gemm_tn", "gemm_nt_bias"):
        m, n, k = shape
        bias = kernel == "gemm_nt_bias"
        return work(2 * m * n * k + (m * n if bias else 0),
                    size * (m * k + k * n + m * n + (n if bias else 0)),
                    "bf16_tensor" if dtype == "bf16" else scalar)
    if kernel in ("grouped_gemm_nt", "grouped_gemm_nn", "grouped_gemm_tn"):
        if len(shape) != 3 or len(lengths) != shape[0]:
            raise KeyError(f"Grouped GEMM needs (active_experts, N, K) and one token count per expert: {key}")
        experts, n, k = shape
        tokens = sum(lengths)
        # NT/NN use variable output rows; TN reduces over those token rows.
        # One grouped launch covers the actual nonempty experts, without
        # padding each expert to the largest token count or reading idle weights.
        return work(2 * tokens * n * k, size * (tokens * (n + k) + experts * n * k),
                    "bf16_tensor" if dtype == "bf16" else scalar,
                    (experts, n, k, tokens, max(lengths)))
    if kernel in ("flash_attention_varlen", "flash_attention_varlen_backward"):
        if dtype != "bf16":
            raise KeyError("The selected FlashAttention implementation supports BF16, not FP32")
        tokens, heads, kv_heads, dim = shape
        if not lengths or sum(lengths) != tokens or heads % kv_heads:
            raise KeyError(f"Attention needs valid packed causal lengths and GQA heads: {key}")
        pairs = sum(n * (n + 1) // 2 for n in lengths)
        backward = kernel.endswith("_backward")
        # QK/PV in forward; recompute QK and four gradient products in backward.
        flops = (10 if backward else 4) * pairs * heads * dim
        elements = tokens * dim * ((5 * heads + 4 * kv_heads) if backward else (2 * heads + 2 * kv_heads))
        return work(flops, size * elements + tokens * heads * (8 if backward else 4),
                    "bf16_tensor_mma_sync",
                    (tokens, heads, kv_heads, dim, pairs, max(lengths), len(lengths)))
    if kernel in ("embedding", "embedding_backward"):
        tokens, vocab, hidden = shape
        backward = kernel.endswith("_backward")
        # Dense embedding backward also zeros the full weight-gradient tensor.
        return work(tokens * hidden if backward else 0,
                    size * ((vocab * hidden + 3 * tokens * hidden) if backward else 2 * tokens * hidden) + 8 * tokens)
    if kernel in ("rms_norm", "rms_norm_backward"):
        rows, width = shape
        backward = kernel.endswith("_backward")
        return work((12 if backward else 5) * rows * width,
                    size * ((4 if backward else 2) * rows * width + width) + 4 * rows)
    if kernel == "rotary_embedding":
        tokens, dim = shape
        return work(3 * tokens * dim, (4 + 2 * size) * tokens * dim)
    if kernel in ("rope", "rope_backward"):
        tokens, heads, kv_heads, dim = shape
        elements = tokens * (heads + kv_heads) * dim
        return work(3 * elements, size * (2 * elements + 2 * tokens * dim))
    if kernel in ("add", "multiply", "multiply_backward", "silu", "silu_backward", "temperature_scale"):
        count = math.prod(shape)
        arithmetic, traffic = {
            "add": (1, 3), "multiply": (1, 3), "multiply_backward": (2, 5),
            "silu": (5, 2), "silu_backward": (9, 3), "temperature_scale": (1, 2),
        }[kernel]
        return work(arithmetic * count, traffic * size * count)
    if kernel in ("flash_cross_entropy", "flash_cross_entropy_backward", "log_softmax_gather",
                  "log_softmax_gather_backward", "entropy_from_logits"):
        rows, vocab = shape
        passes = {"flash_cross_entropy": 1, "flash_cross_entropy_backward": 2,
                  "log_softmax_gather": 2, "log_softmax_gather_backward": 3,
                  "entropy_from_logits": 4}[kernel]
        return work((5 if "backward" not in kernel else 3) * rows * vocab,
                    passes * size * rows * vocab + 12 * rows)
    if kernel in ("grpo_policy_loss", "grpo_policy_loss_backward", "grpo_kl_loss", "grpo_kl_loss_backward"):
        count = shape[0]
        kl, backward = "kl" in kernel, kernel.endswith("_backward")
        return work(count * (18 + 6 * kl + 12 * backward), count * size * (4 + 2 * kl + 4 * backward))
    if kernel in ("value_loss", "value_loss_backward"):
        if dtype != "fp32" or len(shape) != 2:
            raise KeyError("Value loss uses the FP32 mixed-input family and (batch, response_length)")
        count = math.prod(shape)
        backward = kernel.endswith("_backward")
        # Native token-mean clipped loss: BF16 predictions/old values, FP32
        # returns, boolean mask. The proxy includes promotion/gradient casts;
        # forward also computes the clipping-fraction metric. Efficiencies come
        # from this implementation's own measurements, not GRPO-loss anchors.
        return work(count * (30 if backward else 20), count * (160 if backward else 128))
    if kernel == "value_bias_backward":
        count, = shape
        return work(max(0, count - 1), size * (count + 1))
    if kernel in ("gradient_zero", "tensor_copy"):
        return work(0, size * shape[0] * (1 if kernel == "gradient_zero" else 2))
    if kernel == "last_token_pool":
        sequences, hidden = shape
        return work(0, 2 * size * sequences * hidden + 8 * sequences)
    if kernel in ("moe_route", "moe_route_backward"):
        tokens, experts, topk = shape
        # Routing scores are supplied here; the training gate GEMM is separate.
        return work(tokens * experts * (8 + math.log2(experts)) + tokens * topk * 4,
                    tokens * (experts * 4 * 4 + topk * 12))
    if kernel in ("moe_permute", "moe_unpermute"):
        tokens, experts, topk, hidden = shape
        assignments = tokens * topk
        return work(assignments * hidden if kernel == "moe_unpermute" else 0,
                    size * assignments * hidden * (3 if kernel == "moe_unpermute" else 2)
                    + tokens * experts + 8 * assignments)
    if kernel == "moe_chunk_sort":
        assignments, hidden, chunks = shape
        if len(lengths) != chunks or sum(lengths) != assignments:
            raise KeyError("Chunk sorting needs the actual token count of every chunk")
        # The chosen fused sort carries one FP32 probability column as well.
        return work(0, 2 * assignments * (size * hidden + 4) + 8 * chunks)
    if kernel == "vllm_moe_metadata":
        # Naive expert assignment only launches a one-element INT32 fill.
        return work(0, 4)
    if kernel == "vllm_moe_topk":
        tokens, experts, topk = shape
        return work(tokens * experts * (5 + math.log2(experts)),
                    size * tokens * experts + 12 * tokens * topk)
    if kernel == "vllm_moe_align":
        tokens, topk, experts, local_experts = shape
        block = moe_kernel_config(tokens, local_experts)["BLOCK_SIZE_M"]
        padded = tokens * topk + experts * (block - 1)
        if tokens * topk < experts:
            padded = min(tokens * topk * block, padded)
        blocks = math.ceil(padded / block)
        # Native counting/sorting/padding primitive; EP additionally remaps
        # block expert IDs. Token data itself is gathered inside the GEMMs.
        return work(tokens * topk + experts,
                    4 * (3 * tokens * topk + padded + blocks + 2 * experts
                         + (2 * blocks if local_experts < experts else 0)))
    if kernel in ("vllm_moe_gemm_up", "vllm_moe_gemm_down"):
        tokens, topk, experts, local_experts, output, reduction = shape
        if len(lengths) != local_experts or any(n > tokens for n in lengths):
            raise KeyError("Triton experts need one valid count per local expert")
        assignments = sum(lengths)
        if assignments > tokens * topk:
            raise KeyError("Local expert assignments exceed the gathered top-k input")
        config = moe_kernel_config(tokens, local_experts)
        block = config["BLOCK_SIZE_M"]
        naive = local_experts == experts and tokens * topk * 4 <= experts
        padded = tokens * topk * block if naive else sum(math.ceil(n / block) * block for n in lengths)
        active = sum(n > 0 for n in lengths)
        remote = tokens * topk - assignments
        weighted = kernel.endswith("down")
        # Local blocks execute padded dot products. Remote blocks write zeros
        # to the complete assignment output and still inspect block metadata.
        output_tiles = math.ceil(output / config["BLOCK_SIZE_N"]) * config["BLOCK_SIZE_N"]
        reduction_tiles = math.ceil(reduction / config["BLOCK_SIZE_K"]) * config["BLOCK_SIZE_K"]
        flops = 2 * padded * output_tiles * reduction_tiles + (assignments * output if weighted else 0)
        traffic = size * (active * output * reduction + assignments * reduction
                          + tokens * topk * output) + 8 * tokens * topk
        if weighted:
            traffic += 4 * assignments
        return work(flops, traffic, "bf16_tensor",
                    (*shape, assignments + 1, active + 1, padded + 1, max(lengths) + 1, remote + 1))
    if kernel == "silu_and_mul":
        rows, intermediate = shape
        return work(5 * rows * intermediate, 3 * size * rows * intermediate)
    if kernel == "vllm_moe_sum":
        tokens, topk, hidden = shape
        return work(tokens * max(topk - 1, 0) * hidden, size * tokens * hidden * (topk + 1))
    if kernel in ("vocab_parallel_cross_entropy", "vocab_parallel_cross_entropy_backward"):
        tokens, vocab = shape
        backward = kernel.endswith("_backward")
        # TP reductions are explicit collective tasks, not hidden device cost.
        return work((3 if backward else 5) * tokens * vocab,
                    (12 if backward else 16) * tokens * vocab + 16 * tokens)
    if kernel in ("fsdp_param_cast", "gpu_cast_fp32_bf16", "gradient_cast_bf16_fp32", "gradient_accumulate_bf16_fp32",
                  "gradient_accumulate", "weight_bucket_pack_fp32", "vllm_ipc_load_fp32_bf16"):
        count = shape[0]
        traffic = {"fsdp_param_cast": 6, "gpu_cast_fp32_bf16": 6, "gradient_cast_bf16_fp32": 6,
                   "gradient_accumulate_bf16_fp32": 10, "gradient_accumulate": 12,
                   "weight_bucket_pack_fp32": 8, "vllm_ipc_load_fp32_bf16": 6}[kernel]
        return work(count if "accumulate" in kernel else 0, traffic * count)
    if kernel == "fsdp_reduce_pack":
        count, _, _ = shape
        # The key counts padded collective output elements. Reads can be
        # smaller for uneven scalar-head shards; this is a traffic proxy.
        return work(0, count * (size + 4))
    if kernel in ("fsdp_gather_pack", "fsdp_gather_copy_out"):
        return work(0, 2 * size * shape[0])
    if kernel in ("grad_norm", "grad_clip", "init_optimizer_moments", "adamw"):
        count, parameters = shape[:2]
        if kernel in ("init_optimizer_moments", "adamw") and dtype != "fp32":
            raise KeyError("Optimizer keys keep FP32 arithmetic; storage dtypes are explicit shape fields")
        if kernel == "adamw":
            # The master parameter and arithmetic remain FP32. Optional tail
            # fields describe gradient, first-moment and second-moment bytes.
            gradient, first, second = shape[2:] if len(shape) == 5 else (4, 4, 4)
            arithmetic, traffic = 16, 8 + gradient + 2 * (first + second)
        elif kernel == "init_optimizer_moments":
            first, second = shape[2:] if len(shape) == 4 else (4, 4)
            arithmetic, traffic = 0, first + second
        else:
            arithmetic = 2 if kernel == "grad_norm" else 1
            traffic = size * (1 if kernel == "grad_norm" else 2)
        return work(arithmetic * count, traffic * count + 4 * parameters,
                    feature=(count, parameters))
    # In particular, CPU->GPU+cast aggregates are not device-compute costs.
    raise KeyError(f"No device-work rule for {kernel}")
