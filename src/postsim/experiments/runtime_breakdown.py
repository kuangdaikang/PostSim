"""Summarize major native stage windows and GPU activity, without fitting costs."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path


def union_us(intervals):
    total, end = 0, float("-inf")
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def trace_stages(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        events = [e for e in json.load(stream)["traceEvents"] if e.get("ph") == "X" and "dur" in e]
    stages = {"actor_compute_log_prob", "ref_compute_log_prob", "actor_update", "postsim_publication"}
    result = []
    for stage in (e for e in events if e.get("cat") == "user_annotation" and e["name"] in stages):
        start, end = stage["ts"], stage["ts"] + stage["dur"]
        inside = [e for e in events if e["ts"] < end and e["ts"] + e["dur"] > start]
        def intervals(selected):
            return [(max(start, e["ts"]), min(end, e["ts"] + e["dur"])) for e in selected]
        gpu = [e for e in inside if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
        comm = [e for e in gpu if "nccl" in e["name"].lower()]
        compute = [e for e in gpu if e.get("cat") == "kernel" and "nccl" not in e["name"].lower()]
        by_name = defaultdict(float)
        for event in gpu:
            by_name[event["name"]] += event["dur"] / 1e6
        gpu_us = union_us(intervals(gpu))
        runtime = [e for e in inside if e.get("cat") in ("cuda_runtime", "cuda_driver")]
        allocations = [e for e in inside if e.get("cat") == "cpu_op" and e["name"].startswith("aten::empty")]
        by_api = defaultdict(float)
        for event in runtime:
            by_api[event["name"]] += min(end, event["ts"] + event["dur"]) - max(start, event["ts"])
        result.append({"trace": path.name, "phase": stage["name"], "wall_s": stage["dur"] / 1e6,
                       "gpu_active_s": gpu_us / 1e6,
                       "no_gpu_activity_s": (stage["dur"] - gpu_us) / 1e6,
                       "compute_active_s": union_us(intervals(compute)) / 1e6,
                       "nccl_active_s": union_us(intervals(comm)) / 1e6,
                       "copy_active_s": union_us(intervals([e for e in gpu if e.get("cat") != "kernel"])) / 1e6,
                       "allocation_call_union_s": union_us(intervals(allocations)) / 1e6,
                       "largest_allocation_calls_s": [e["dur"] / 1e6 for e in
                                                      sorted(allocations, key=lambda e: -e["dur"])[:5]],
                       "gpu_events": len(gpu),
                       "top_gpu_sum_s": dict(sorted(by_name.items(), key=lambda x: -x[1])[:12]),
                       "runtime_api_sum_s": {k: v / 1e6 for k, v in sorted(by_api.items(), key=lambda x: -x[1])[:15]}})
    return result


def summarize(directory):
    records = [json.loads(line) for path in sorted((directory / "observations").glob("*.jsonl"))
               for line in path.read_text().splitlines()]
    selected = {"rollout_sleep_barrier", "publish_barrier", "worker_sleep", "worker_wake_up",
                "rollout_sleep", "rollout_wake", "resume_rollout", "transfer_weights", "ipc_init", "ipc_cleanup",
                "weight_sync", "actor_update", "old_log_prob", "reference_log_prob"}
    return {"scope": "Warm-step diagnostic; profiler changes timing, GPU-inactive time is not automatically a model cost",
            "stages": [row for path in sorted((directory / "traces").glob("*.json*")) for row in trace_stages(path)],
            "transitions": [r for r in records if r["event"] == "allocator_transition"],
            "runtime_calls": [r for r in records if r["event"] == "runtime_call"],
            "replay_samples": [r for r in records if r["event"] == "replay_sample"],
            "spans": [r for r in records if r["event"] == "end" and r["phase"] in selected],
            "notes": ["GPU activity is interval union within each stage; overlapping streams are not summed.",
                      "GPU activity belongs to the process captured by each trace. Publication actor traces exclude the separate vLLM receiver; inactive intervals are not whole-device idle time.",
                      "Compute, NCCL and copy intervals may overlap; their separate durations are not additive.",
                      "NCCL GPU kernels can include peer waiting. Inactive time includes runtime and profiler overhead.",
                      "Replay polling overlaps generation; cumulative poll waits are not additive overhead or subtractable GPU time.",
                      "Allocator subcalls are diagnostic aggregates, not an allocator simulation."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.directory)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"stages": len(result["stages"]), "transitions": len(result["transitions"])}))


if __name__ == "__main__":
    main()
