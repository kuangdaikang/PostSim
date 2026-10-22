"""Measure the native verl transfer helpers on the observed two-rank moment layout."""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
from types import SimpleNamespace

from .verl_residency import gpu_snapshot, require_idle


def local_shapes(model_path):
    """Read checkpoint headers only; reproduce rank-0 dim-0 shards for two ranks."""
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    shapes = {}
    for filename in sorted(set(index["weight_map"].values())):
        with (model_path / filename).open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(length))
        for name, tensor in header.items():
            if name != "__metadata__":
                shape = tensor["shape"]
                if not shape or shape[0] % 2:
                    raise ValueError(f"The observed equal two-rank layout needs verification: {name}/{shape}")
                shapes[name] = (shape[0] // 2, *shape[1:])
    return shapes


def measure_transfers(shapes, moment_bytes):
    import torch
    from verl.utils.fsdp_utils import load_fsdp_optimizer, offload_fsdp_optimizer

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes - moment_bytes < 32 * 1024**3:
        raise RuntimeError("Insufficient GPU headroom for the 31 GiB local diagnostic and other tasks")
    optimizer = SimpleNamespace(param_groups=[{"params": list(shapes)}], state={})
    for name, shape in shapes.items():
        optimizer.state[name] = {"step": torch.tensor(1.0),
                                 "exp_avg": torch.full(shape, 1.0, device="cuda", dtype=torch.float32),
                                 "exp_avg_sq": torch.full(shape, 2.0, device="cuda", dtype=torch.float32)}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    transfers = []
    for iteration in range(3):
        for direction in ("d2h", "h2d"):
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            begin_ns = time.monotonic_ns()
            if direction == "d2h":
                offload_fsdp_optimizer(optimizer)
            else:
                load_fsdp_optimizer(optimizer, torch.device("cuda:0"))
            returned_ns = time.monotonic_ns()
            end.record()
            torch.cuda.synchronize()
            completed_ns = time.monotonic_ns()
            moments = [value for state in optimizer.state.values()
                       for key, value in state.items() if key in ("exp_avg", "exp_avg_sq")]
            device = "cpu" if direction == "d2h" else "cuda"
            assert all(value.device.type == device for value in moments)
            assert float(moments[0].flatten()[0]) == 1.0
            assert float(moments[-1].flatten()[0]) == 2.0
            transfers.append({"iteration": iteration, "direction": direction,
                              "host_return_s": (returned_ns - begin_ns) / 1e9,
                              "completion_wall_s": (completed_ns - begin_ns) / 1e9,
                              "wait_after_return_s": (completed_ns - returned_ns) / 1e9,
                              "stream_span_ms": start.elapsed_time(end),
                              "moment_bytes": sum(value.numel() * value.element_size() for value in moments),
                              "pinned_moment_bytes": sum(value.numel() * value.element_size()
                                                         for value in moments if value.is_pinned()),
                              "cuda_allocated_bytes": torch.cuda.memory_allocated(),
                              "cuda_reserved_bytes": torch.cuda.memory_reserved()})
            print(json.dumps(transfers[-1]), flush=True)
    return {"transfers": transfers, "torch_version": torch.__version__,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--observed-report", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    parser.add_argument("--run", action="store_true", help="Check occupancy before GPU work; otherwise prepare without importing Torch")
    parser.add_argument("--allow-shared", action="store_true", help="Use the previously authorized card sharing; retain interference limits")
    args = parser.parse_args(argv)
    shapes = local_shapes(args.model.resolve())
    report = json.loads(args.observed_report.read_text())
    moment_bytes = sum(math.prod(shape) * 8 for shape in shapes.values())
    if moment_bytes != report["optimizer_fp32_moment_local_bytes_per_gpu"] or len(shapes) != 399:
        raise ValueError("Checkpoint layout does not match the observed optimizer state")
    devices = gpu_snapshot()
    if args.gpu not in devices:
        raise ValueError(f"Unknown physical GPU: {args.gpu}")
    if args.run and not args.allow_shared:
        require_idle([args.gpu], devices)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = {"status": "prepared", "scope": "Single-GPU native local-tensor migration diagnostic, not a GRPO execution",
              "physical_gpu": args.gpu, "device_before": devices[args.gpu], "gpu_used": False,
              "parameter_tensors": len(shapes), "moment_tensors": 2 * len(shapes),
              "moment_bytes": moment_bytes, "observed_report": str(args.observed_report.resolve()),
              "repository": str(args.repository.resolve()),
              "shared": bool(devices[args.gpu]["pids"]),
              "limits": ["Local tensors reproduce measured shape/count/bytes, not DTensor dispatch, collectives or actual moment values.",
                         "Host and CUDA stream spans include allocation/submission gaps; they are not pure DMA times.",
                         "Single GPU with synchronized boundaries; no two-GPU CPU-memory contention or end-to-end speed claim.",
                         "This process initializes the pinned pool independently; its first transfer is not guaranteed to match the full trainer's allocator history."]}
    (output / "layout.json").write_text(json.dumps(shapes, indent=2) + "\n")
    path = output / "report.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    if args.run:
        os.environ.update(CUDA_VISIBLE_DEVICES=devices[args.gpu]["uuid"], CUDA_DEVICE_ORDER="PCI_BUS_ID",
                          OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        sys.path.insert(0, str(args.repository.resolve()))
        result.update(status="running", gpu_used=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
        try:
            result.update(measure_transfers(shapes, moment_bytes), status="completed")
        except Exception as exc:
            result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            result["device_after"] = gpu_snapshot()[args.gpu]
            path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "physical_gpu", "gpu_used", "moment_bytes")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
