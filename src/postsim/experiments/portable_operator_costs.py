"""Bounded H200 baseline grid; no model weights or target GPU are required.

This complements trace-derived tables: total elements and tensor count vary
independently. It measures the actual foreach/per-parameter implementations,
not a fitted role wall-clock. --dry-run imports no GPU framework.
"""
import argparse
import json
from pathlib import Path

from postsim.costs import OperatorCostTable
from postsim.operator_work import operator_work
from .operator_costs import measure_kernel


MULTI_TENSOR = ("grad_norm", "grad_clip", "init_optimizer_moments", "adamw",
                "fsdp_param_cast", "gpu_cast_fp32_bf16", "gradient_accumulate")
KERNELS = (*MULTI_TENSOR, "flash_attention_varlen", "flash_attention_varlen_backward", "gemm_tn",
           "rotary_embedding", "temperature_scale", "grpo_kl_loss", "grpo_kl_loss_backward",
           "rms_norm_backward", "fsdp_reduce_pack")


def baseline_grid(kernels=KERNELS):
    # A sparse cross, not a Cartesian sweep. The largest AdamW case is about
    # 10 GiB of tensors/workspace; varying P isolates multi-tensor effects.
    layouts = [(2**power, 128) for power in (20, 24, 27, 29)]
    layouts += [(2**24, parameters) for parameters in (1, 16, 512)]
    keys = [(kernel, "fp32", (count, parameters, 2) if kernel == "init_optimizer_moments"
             else (count, parameters), ()) for kernel in kernels if kernel in MULTI_TENSOR
            for count, parameters in layouts]
    # Small root units have different launch/throughput balance. These are new
    # (N,P) descriptors, not attempts to refit the retired flat-count keys.
    keys += [(kernel, "fp32", (count, 1), ())
             for kernel in kernels if kernel in ("fsdp_param_cast", "gpu_cast_fp32_bf16", "gradient_accumulate")
             for count in (2048, 8192, 65536)]
    for kernel in kernels:
        if kernel in ("flash_attention_varlen", "flash_attention_varlen_backward"):
            shapes = [(n, 32, 8, 128) for n in (16, 24, 32, 64, 128, 512, 1024)]
            shapes += [(128, 32, 8, 64), (128, 16, 8, 128), (128, 32, 4, 128)]
            keys += [(kernel, "bf16", shape, (shape[0],)) for shape in shapes]
        elif kernel == "gemm_tn":
            shapes = [(1024, 4096, k) for k in (16, 32, 64, 128, 512)]
            shapes += [(512, 4096, 64), (2048, 4096, 64), (1024, 2048, 64)]
            keys += [(kernel, "bf16", shape, ()) for shape in shapes]
        elif kernel == "rotary_embedding":
            shapes = [(n, 128) for n in (16, 64, 128, 512, 2048)] + [(128, 64), (128, 256)]
            keys += [(kernel, "bf16", shape, ()) for shape in shapes]
        elif kernel == "temperature_scale":
            shapes = [(n, 151936) for n in (8, 16, 32, 64, 256)] + [(32, 32768), (32, 128256)]
            keys += [(kernel, "bf16", shape, ()) for shape in shapes]
        elif kernel in ("grpo_kl_loss", "grpo_kl_loss_backward"):
            keys += [(kernel, "fp32", (n,), ()) for n in (1, 8, 16, 64, 256, 4096)]
        elif kernel == "rms_norm_backward":
            shapes = [(n, 128) for n in (64, 128, 256, 1024, 4096)] + [(128, 4096), (128, 8192)]
            keys += [(kernel, "bf16", shape, ()) for shape in shapes]
        elif kernel == "fsdp_reduce_pack":
            shapes = [(4096, 1, 2), (8192, 1, 2), (2**20, 11, 2), (2**24, 11, 2),
                      (2**27, 11, 2), (2**20, 1, 2), (2**20, 128, 2)]
            keys += [(kernel, "bf16", shape, ()) for shape in shapes]
    return keys


def partition_source(count, parameters, alignment=1):
    if count % alignment:
        raise ValueError("FSDP source count must be aligned to its rank partition")
    width, remainder = divmod(count // alignment, parameters)
    if width < 1:
        raise ValueError("The baseline needs at least one element per tensor")
    tensors = [{"shape": [alignment * (width + (i < remainder))],
                "shard_shape": [alignment * (width + (i < remainder))]}
               for i in range(parameters)]
    return {"model": {"units": [{"numel": count, "shard_numel": count,
                                  "parameters": parameters, "tensors": tensors}]}}


def estimated_bytes(key):
    kernel, dtype, shape, _ = key
    item = 2 if dtype == "bf16" else 4
    if kernel in MULTI_TENSOR:
        return shape[0] * (20 if kernel == "adamw" else 8)
    if kernel == "fsdp_reduce_pack":
        return shape[0] * (item + 4)
    if kernel.startswith("flash_attention"):
        tokens, heads, kv_heads, dim = shape
        return tokens * (heads + 2 * kv_heads) * dim * item * 6
    if kernel == "gemm_tn":
        m, n, k = shape
        return (m * n + n * k + m * k) * item
    if kernel == "rotary_embedding":
        return shape[0] * shape[1] * 16
    if kernel == "temperature_scale":
        return shape[0] * shape[1] * item * 8
    if kernel == "rms_norm_backward":
        return shape[0] * shape[1] * 24
    return shape[0] * 4 * 32  # GRPO loss temporaries.


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--table", type=Path, default=Path(__file__).resolve().parents[3] /
                        "profiles/compute/h200_nvl/operators.json",
                        help="Baseline to extend; defaults to the current GPU-only database")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--kernels", nargs="+", choices=KERNELS, default=list(KERNELS))
    parser.add_argument("--max-bytes", type=int, default=12 * 1024**3)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.max_bytes < 1:
        raise ValueError("Measurement limits must be positive")
    keys = baseline_grid(args.kernels)
    original = json.loads(args.table.read_text())
    table = OperatorCostTable(original["hardware"], original["entries"], software=original.get("software", ""))
    keys = [key for key in keys if key not in table.entries]
    plan = [{"kernel": key[0], "dtype": key[1], "shape": key[2],
             "sequence_lengths": key[3], "estimated_tensor_workspace_bytes": estimated_bytes(key)}
            for key in keys]
    if args.dry_run:
        print(json.dumps({"measurements": len(keys), "gpu_count": 1, "baseline": str(args.table),
                          "max_tensor_workspace_bytes": max((row["estimated_tensor_workspace_bytes"] for row in plan), default=0),
                          "cases": plan}, indent=2))
        return
    if not args.output:
        parser.error("--output is required for measurement")
    if args.output.exists():
        raise FileExistsError(args.output)
    if max((row["estimated_tensor_workspace_bytes"] for row in plan), default=0) > args.max_bytes:
        raise ValueError("Baseline grid exceeds --max-bytes; choose a sufficient explicit limit")
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("Select exactly one coordinated GPU with CUDA_VISIBLE_DEVICES")
    if torch.cuda.mem_get_info()[0] < args.max_bytes + 2 * 1024**3:
        raise ValueError("Selected GPU lacks the tensor budget plus 2 GiB runtime headroom")
    hardware = torch.cuda.get_device_name(0)
    if table.hardware != hardware:
        raise ValueError("The selected GPU differs from the immutable baseline hardware")
    entries = list(table.entries.values())
    software = (f"torch={torch.__version__}; CUDA={torch.version.cuda}; CUDA graph device timing; "
                "torch.mm, eager/autograd, foreach AdamW/FSDP and per-parameter cast; "
                "synthetic one-dimensional parameter partitions for multi-tensor probes")
    if any(key[0].startswith("flash_attention") for key in keys):
        import flash_attn
        software += f"; FlashAttention={flash_attn.__version__} causal varlen"
    for key in keys:
        if key in table.entries:
            continue
        source = (partition_source(*key[2][:2], alignment=key[2][2] if key[0] == "fsdp_reduce_pack" else 1)
                  if key[0] in (*MULTI_TENSOR, "fsdp_reduce_pack") else None)
        duration = measure_kernel(torch, key, args.max_bytes, source, args.repeats)
        work = operator_work(key)
        entry = dict(kernel=key[0], dtype=key[1], shape=key[2], sequence_lengths=key[3],
                     duration_ns=duration, scaling="none", implementation_software=software,
                     source=f"portable baseline grid; CUDA graph 16 calls; event median of {args.repeats}; synthetic partitions",
                     work={"flops": work.flops, "memory_bytes": work.memory_bytes, "compute_path": work.compute_path})
        entries.append(entry)
        print(json.dumps(entry), flush=True)
        # Persist completed measurements so an interruption loses no completed
        # rows; an incomplete grid remains explicit through normal coverage.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        OperatorCostTable(hardware, entries, software=table.software or software).write(args.output)


if __name__ == "__main__":
    main()
