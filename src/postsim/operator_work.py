"""Major device work for the existing unfused training kernel implementations.

Bytes are a traffic proxy, not an exact cache/allocator simulation. A measured
implementation efficiency accounts for repeated kernel passes and cache reuse.
Backward, GEMM orientations and implementation names remain separate families.
"""
from dataclasses import dataclass
import math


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


def operator_work(key):
    kernel, dtype, shape, lengths = key
    if dtype not in ("bf16", "fp32") or not shape or any(n <= 0 for n in (*shape, *lengths)):
        raise KeyError(f"Unsupported device work: {key}")
    size = 2 if dtype == "bf16" else 4
    features = tuple(shape)
    scalar = "fp32"

    def work(flops, memory_bytes, path=scalar, feature=features):
        return OperatorWork(flops, memory_bytes, path, feature)

    if kernel in ("gemm_nt", "gemm_nn", "gemm_tn"):
        m, n, k = shape
        return work(2 * m * n * k, size * (m * k + k * n + m * n),
                    "bf16_tensor" if dtype == "bf16" else scalar)
    if kernel in ("flash_attention_varlen", "flash_attention_varlen_backward"):
        tokens, heads, kv_heads, dim = shape
        if not lengths or sum(lengths) != tokens or heads % kv_heads:
            raise KeyError(f"Attention needs valid packed causal lengths and GQA heads: {key}")
        pairs = sum(n * (n + 1) // 2 for n in lengths)
        backward = kernel.endswith("_backward")
        # QK/PV in forward; recompute QK and four gradient products in backward.
        flops = (10 if backward else 4) * pairs * heads * dim
        elements = tokens * dim * ((5 * heads + 4 * kv_heads) if backward else (2 * heads + 2 * kv_heads))
        return work(flops, size * elements + tokens * heads * (8 if backward else 4),
                    "bf16_tensor" if dtype == "bf16" else scalar,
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
    if kernel in ("fsdp_param_cast", "gpu_cast_fp32_bf16", "gradient_cast_bf16_fp32", "gradient_accumulate_bf16_fp32",
                  "gradient_accumulate", "weight_bucket_pack_fp32", "vllm_ipc_load_fp32_bf16"):
        count = shape[0]
        traffic = {"fsdp_param_cast": 6, "gpu_cast_fp32_bf16": 6, "gradient_cast_bf16_fp32": 6,
                   "gradient_accumulate_bf16_fp32": 10, "gradient_accumulate": 12,
                   "weight_bucket_pack_fp32": 8, "vllm_ipc_load_fp32_bf16": 6}[kernel]
        return work(count if "accumulate" in kernel else 0, traffic * count)
    if kernel == "fsdp_reduce_pack":
        count, _, _ = shape
        return work(0, count * (size + 4))
    if kernel in ("grad_norm", "grad_clip", "init_optimizer_moments", "adamw"):
        count, parameters = shape[:2]
        arithmetic, traffic = {"grad_norm": (2, 4), "grad_clip": (1, 8),
                               "init_optimizer_moments": (0, 8), "adamw": (16, 28)}[kernel]
        return work(arithmetic * count, traffic * count + 4 * parameters)
    # In particular, CPU->GPU+cast aggregates are not device-compute costs.
    raise KeyError(f"No device-work rule for {kernel}")
