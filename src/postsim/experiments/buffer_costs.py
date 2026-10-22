"""Measure coarse PyTorch expandable-pool growth/release on one selected GPU."""
import argparse
import json
from pathlib import Path
import statistics
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-gib", type=int, default=48)
    parser.add_argument("--growth-gib", type=int, nargs="+", default=[1, 4, 16, 32, 48, 64])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists() or args.base_gib < 1 or min(args.growth_gib) < 1 or args.repeats < 2:
        parser.error("Use a new output, positive budgets and at least two repeats")
    import torch
    if torch.cuda.device_count() != 1:
        parser.error("Select exactly one GPU using CUDA_VISIBLE_DEVICES")
    torch.cuda.set_device(0)
    gib = 1024**3
    free, _ = torch.cuda.mem_get_info()
    if (args.base_gib + max(args.growth_gib) + 4) * gib > free:
        parser.error("Insufficient free memory for the bounded buffer probe")
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    base = torch.empty(args.base_gib * gib, dtype=torch.uint8, device="cuda")
    # Warm up allocation and cleanup; no kernels or model training are run.
    warm = torch.empty(gib, dtype=torch.uint8, device="cuda")
    del warm
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    rows = []
    for size in args.growth_gib:
        samples = []
        for _ in range(args.repeats):
            before = torch.cuda.memory_reserved()
            start = time.perf_counter_ns()
            buffers = [torch.empty(gib, dtype=torch.uint8, device="cuda") for _ in range(size)]
            growth_ns = time.perf_counter_ns() - start
            after = torch.cuda.memory_reserved()
            del buffers
            torch.cuda.memory._set_allocator_settings("expandable_segments:False")
            release_start = time.perf_counter_ns()
            torch.cuda.empty_cache()
            release_ns = time.perf_counter_ns() - release_start
            released = after - torch.cuda.memory_reserved()
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")
            samples.append({"growth_bytes": after - before, "growth_ns": growth_ns,
                            "release_bytes": released, "release_ns": release_ns})
        rows.append({"requested_bytes": size * gib, "samples": samples})
    profile = {
        "hardware": torch.cuda.get_device_name(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "allocator": "native_expandable_segments",
        "base_bytes": args.base_gib * gib, "chunk_bytes": gib,
        "source": "postsim.experiments.buffer_costs; direct wall timing of empty allocation and empty_cache, no kernels",
        "points": {phase: [{"bytes": int(statistics.median(s[phase + "_bytes"] for s in row["samples"])),
                             "duration_ns": int(statistics.median(s[phase + "_ns"] for s in row["samples"]))}
                            for row in rows] for phase in ("growth", "release")},
        "measurements": rows,
        "limitations": ["Aggregate pool size/chunk approximation; no per-allocation or fragmentation model.",
                        "Local runtime/driver timing can vary; no GPU-throughput scaling or cross-hardware claim.",
                        "No active kernels during measurement; dependency waits are modeled separately."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2) + "\n")
    print(json.dumps(profile["points"]))
    del base
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
