"""Measure missing selected Qwen3/FSDP2 kernels on one explicitly selected GPU."""
import argparse
import json
from pathlib import Path
import statistics

from postsim.costs import OperatorCostTable
from postsim.training import FSDP2OperatorWorkload
from postsim.publication import publication_cost_keys
from . import _operator_kernels


KERNELS = ("gemm_nt", "gemm_nn", "gemm_tn", "flash_attention_varlen", "flash_attention_varlen_backward",
           *_operator_kernels.KERNELS)

# These rows vary in token count while the remaining dimensions stay fixed.
# Interpolation retains the measured fixed cost (e.g. dense embedding gradients).
TOKEN_KERNELS = {"gemm_nt", "gemm_nn", "gemm_tn", "embedding", "embedding_backward",
                 "rms_norm", "rms_norm_backward", "rotary_embedding", "rope", "rope_backward",
                 "add", "silu", "silu_backward", "multiply", "multiply_backward", "temperature_scale",
                 "flash_cross_entropy", "flash_cross_entropy_backward", "entropy_from_logits",
                 "log_softmax_gather", "log_softmax_gather_backward", "grpo_policy_loss",
                 "grpo_policy_loss_backward", "grpo_kl_loss", "grpo_kl_loss_backward"}


def _kernel(torch, key, max_bytes, source=None):
    kernel, dtype, shape, lengths = key
    tensor_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    item_bytes = torch.tensor([], dtype=tensor_dtype).element_size()
    if kernel.startswith("gemm_"):
        m, n, k = shape
        size = (m * k + n * k + m * n) * item_bytes
        if size > max_bytes:
            raise ValueError(f"GEMM needs {size} bytes, above --max-bytes")
        # Preserve the weight/input layouts used by forward, dgrad and wgrad.
        left_shape = (k, m) if kernel == "gemm_tn" else (m, k)
        right_shape = (n, k) if kernel == "gemm_nt" else (k, n)
        left = torch.randn(left_shape, device="cuda", dtype=tensor_dtype)
        right = torch.randn(right_shape, device="cuda", dtype=tensor_dtype)
        output = torch.empty((m, n), device="cuda", dtype=tensor_dtype)
        if kernel == "gemm_tn":
            left = left.t()
        if kernel == "gemm_nt":
            right = right.t()
        return lambda: torch.mm(left, right, out=output)

    if not kernel.startswith("flash_attention"):
        return _operator_kernels.kernel(torch, key, source, max_bytes)

    from flash_attn import flash_attn_varlen_func

    tokens, heads, kv_heads, head_dim = shape
    if sum(lengths) != tokens:
        raise ValueError("FlashAttention needs the packed sequence lengths")
    # Inputs, outputs and backward buffers. The selected short probes stay small.
    size = tokens * (heads + 2 * kv_heads) * head_dim * item_bytes * 6
    if size > max_bytes:
        raise ValueError(f"Attention needs approximately {size} bytes, above --max-bytes")
    backward = kernel.endswith("_backward")
    q, k, v = (torch.randn((tokens, count, head_dim), device="cuda", dtype=tensor_dtype,
                           requires_grad=backward) for count in (heads, kv_heads, kv_heads))
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    cu = torch.tensor(offsets, dtype=torch.int32, device="cuda")
    forward = lambda: flash_attn_varlen_func(q, k, v, cu, cu, max(lengths), max(lengths),
                                            dropout_p=0.0, causal=True)
    if not backward:
        return forward
    output = forward()
    gradient = torch.randn_like(output)
    return lambda: torch.autograd.grad(output, (q, k, v), gradient, retain_graph=True)


def measure_kernel(torch, key, max_bytes, source, repeats):
    """Measure device work only, with the same graph/event method for both grids."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    # Autograd backward returns to the forward's stream. Build its retained
    # graph here so backward-only capture cannot touch the default stream.
    with torch.cuda.stream(stream):
        call = _kernel(torch, key, max_bytes, source)
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(16):
            call()
    graph.replay()
    torch.cuda.synchronize()
    times = []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1_000_000 / 16)
    duration_ns = max(1, round(statistics.median(times)))
    del call, graph
    torch.cuda.empty_cache()
    return duration_ns


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="fsdp2-source workload.json")
    parser.add_argument("--output", type=Path, required=True, help="New cost table, never overwrite measurements")
    parser.add_argument("--table", type=Path, help="Existing table; measure shapes without an exact row")
    parser.add_argument("--kernels", nargs="+", choices=KERNELS, default=list(KERNELS))
    parser.add_argument("--max-bytes", type=int, default=4 * 1024**3)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args(argv)
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("Select exactly one GPU with CUDA_VISIBLE_DEVICES")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.repeats < 1 or args.max_bytes < 1:
        raise ValueError("Measurement limits must be positive")
    hardware = torch.cuda.get_device_name(0)
    if torch.cuda.mem_get_info()[0] < args.max_bytes:
        raise ValueError("Selected GPU has insufficient free memory for --max-bytes")
    table = OperatorCostTable.from_path(args.table, hardware=hardware) if args.table else OperatorCostTable(hardware, [])
    work = FSDP2OperatorWorkload(json.loads(args.source.read_text()))
    tasks = [task for index in range(len(work.source["steps"])) for task in work.tasks(index)]
    for forward in work.source.get("forwards", []):
        tasks.extend(work.forward_tasks(forward["round_id"], forward["role"]))
    keys = dict.fromkeys(task.cost_key for task in tasks if task.kind == "compute" and task.kernel in args.kernels)
    extra_keys = publication_cost_keys(work.source)
    keys.update(dict.fromkeys(key for key in extra_keys if key[0] in args.kernels))
    entries = list(table.entries.values())
    for key in keys:
        if key in table.entries:
            continue
        duration_ns = measure_kernel(torch, key, args.max_bytes, work.source, args.repeats)
        entry = dict(kernel=key[0], dtype=key[1], shape=key[2], sequence_lengths=key[3],
                     duration_ns=duration_ns,
                     source=f"CUDA graph 16 calls; CUDA events median of {args.repeats}; {args.source}",
                     scaling=("attention" if key[0].startswith("flash_attention") else
                              "tokens" if key[0] in TOKEN_KERNELS else "none"),
                     scale_range=[0.5, 2.0])
        entries.append(entry)
        print(json.dumps(entry), flush=True)
    software = (f"torch={torch.__version__}; CUDA={torch.version.cuda}; CUDA graph kernel timing; "
                "GEMM torch.mm; eager/autograd primitives, FSDP chunk_cat, foreach AdamW; aggregate copy/cast")
    if any(key[0].startswith("flash_attention") for key in keys):
        import flash_attn
        software += f"; FlashAttention={flash_attn.__version__} causal varlen"
    result = OperatorCostTable(hardware, entries, software=software)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.write(args.output)
    report = result.coverage(tasks, extra_keys=extra_keys)
    print(json.dumps({"hardware": hardware, "entries": len(entries), "covered": len(report["covered"]),
                      "missing": len(report["missing"])}, indent=2))


if __name__ == "__main__":
    main()
