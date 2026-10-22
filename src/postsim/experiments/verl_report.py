"""Summarize a completed residency check without treating spans as full-step times."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re


METRICS = (
    "actor/grad_norm", "actor/pg_loss", "actor/kl_loss", "critic/score/mean",
    "response_length/mean", "response_length/min", "response_length/max", "response_length/clip_ratio",
    "response/aborted_ratio",
    "timing_s/gen", "timing_s/old_log_prob", "timing_s/ref", "timing_s/update_actor",
    "timing_s/update_weights", "timing_s/step", "perf/total_num_tokens",
    "actor/perf/max_memory_allocated_gb", "actor/perf/max_memory_reserved_gb",
)


def summarize(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["status"] != "completed":
        raise ValueError("Summarize only a completed run")
    overrides = dict(item.lstrip("+").split("=", 1) for item in manifest["overrides"])
    expected_steps = int(overrides["trainer.total_training_steps"])
    response_cap = int(overrides["data.max_response_length"])
    expected_rows = int(overrides["data.train_batch_size"]) * int(overrides["actor_rollout_ref.rollout.n"])
    records = [json.loads(line) for file in sorted((directory / "observations").glob("*.jsonl"))
               for line in file.read_text().splitlines()]
    beginnings = {(r["pid"], r["span_id"]): r for r in records if r["event"] == "begin"}
    starts = {(r["pid"], r["span_id"]) for r in records if r["event"] == "begin"}
    ends = [r for r in records if r["event"] == "end"]
    failures = [r for r in ends if r["status"] != "completed"]
    counts = Counter(r["phase"] for r in ends)
    trainer_pids = {r["pid"] for r in ends if r["phase"] == "actor_update"}
    log = re.sub(r"\x1b\[[0-9;]*m", "", (directory / "runtime.log").read_text())
    rollout_pids = {int(pid) for pid in re.findall(r"\(Worker(?:_TP\d+)? pid=(\d+)\)", log)}
    logs = [("runtime.log", log)]
    trainer_stdout = directory / "trainer_stdout.log"
    if trainer_stdout.exists():
        logs.append((trainer_stdout.name, re.sub(r"\x1b\[[0-9;]*m", "", trainer_stdout.read_text())))
    by_step, driver_steps = {}, set()
    for source, contents in logs:
        for line in contents.splitlines():
            match = re.search(r"step:(\d+) - ", line)
            if not match:
                continue
            step = int(match[1])
            if source == "runtime.log":
                driver_steps.add(step)
            if step in by_step:
                continue
            metrics = {}
            for key in METRICS:
                value = re.search(re.escape(key) + r":([-+\d.eE]+)(?: - |$)", line)
                if value:
                    metrics[key] = float(value[1])
            # V1 pads to the batch maximum; its clip_ratio is not directly a configured-cap hit rate.
            cap_hit_ratio = (0.0 if metrics["response_length/max"] < response_cap else
                             metrics["response_length/clip_ratio"])
            by_step[step] = {"step": step, "metrics": metrics, "metric_source": source,
                             "configured_response_cap_hit_ratio": cap_hit_ratio}
    steps = [by_step[step] for step in sorted(by_step)]
    rollouts = []
    for file in sorted((directory / "rollouts").glob("*.jsonl")):
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        groups = Counter(row["uid"].rsplit("_", 2)[0] for row in rows)
        rewards_by_group = {}
        for row in rows:
            rewards_by_group.setdefault(row["uid"].rsplit("_", 2)[0], set()).add(row["score"])
        rollouts.append({"file": file.name, "rows": len(rows), "groups": len(groups),
                         "group_sizes": dict(Counter(groups.values())),
                         "mixed_reward_groups": sum(len(scores) > 1 for scores in rewards_by_group.values()),
                         "non_thinking_prompt_rows": sum(row["input"].endswith("<think>\n\n</think>\n\n") for row in rows),
                         "reward_counts": dict(Counter(str(row["score"]) for row in rows))})
    forwards = [r for r in ends if r["phase"] == "physical_forward"]
    snapshots = []
    for record in sorted(ends, key=lambda r: r["monotonic_ns"]):
        if record["phase"] not in ("rollout_sleep_barrier", "publish_barrier"):
            continue
        devices = []
        for device in record["memory"]["nvml_devices"]:
            processes = [{**p, "role": "training" if p["pid"] in trainer_pids else
                          "rollout" if p["pid"] in rollout_pids else "unclassified"}
                         for p in device["processes"]]
            devices.append({"uuid": device["uuid"], "used_bytes": device["used_bytes"],
                            "total_bytes": device["total_bytes"], "processes": processes})
        snapshots.append({"phase": record["phase"], "step": record["metadata"]["global_step"],
                          "elapsed_s": record["elapsed_ns"] / 1e9,
                          "devices": devices})
    all_checkpoints = {r["metadata"]["attn_implementation"] for r in forwards}
    checks = {
        "all_observed_calls_completed": not failures and starts == {(r["pid"], r["span_id"]) for r in ends},
        "native_step_metrics_complete": [s["step"] for s in steps] == list(range(1, expected_steps + 1)),
        "rollout_counts_match": len(rollouts) == expected_steps and all(r["rows"] == expected_rows for r in rollouts),
        "sync_barriers_complete": all(counts[p] == expected_steps for p in
                                      ("sample_and_update", "rollout_sleep_barrier", "publish_barrier")),
        "actor_and_reference_calls_complete": all(counts[p] == expected_steps * len(manifest["gpus"])
                                                  for p in ("actor_update", "reference_log_prob")),
        "observed_forwards_use_flash_attention_2": all_checkpoints == {"flash_attention_2"},
    }
    state_events = [{"pid": r["pid"], "span_id": r["span_id"], "monotonic_ns": r["monotonic_ns"],
                     "phase": r["phase"], "metadata": r["metadata"],
                     "parent_span_id": r["parent_span_id"], "elapsed_ns": r["elapsed_ns"],
                     "before": beginnings[(r["pid"], r["span_id"])]["engine_state"],
                     "after": r["engine_state"]}
                    for r in sorted(ends, key=lambda r: r["monotonic_ns"]) if "engine_state" in r]
    if state_events:
        checks["optimizer_steps_match_training_batches"] = counts["optimizer_step"] == counts["optimizer_batch"]
    if manifest.get("probe_mode") == "timing":
        del checks["actor_and_reference_calls_complete"]
        del checks["observed_forwards_use_flash_attention_2"]
        checks["exact_workload_captures_complete"] = sum(r["event"] == "workload_round" for r in records) == expected_steps
    teardown_warnings = [line for line in log.splitlines() if "DataLoader worker" in line and "killed by signal" in line]
    return {
        "scope": "Short real runtime check; not steady performance, learning quality or simulator accuracy",
        "manifest": str(directory / "manifest.json"), "checks": checks,
        "driver_console_metrics_complete": sorted(driver_steps) == list(range(1, expected_steps + 1)),
        "configured_response_cap": response_cap,
        "nonzero_gradient_steps": [s["step"] for s in steps if s["metrics"].get("actor/grad_norm", 0) > 0],
        "completed_phase_counts": dict(counts), "steps": steps, "rollouts": rollouts,
        "physical_forward_counts": dict(Counter("reference" if r["metadata"]["engine_forward_only"] else
                                                "actor_log_prob" if r["metadata"]["forward_only"] else "actor_train"
                                                for r in forwards)),
        "physical_microbatch_sizes": dict(Counter(r["metadata"]["batch_shape"][0] for r in forwards)),
        "state_snapshots": snapshots,
        "engine_state_events": state_events,
        "runtime_warnings": teardown_warnings,
        "native_actor_memory_metric_scope": (
            "Native actor PyTorch process high-water marks in GiB, retaining upstream metric reduction. "
            "Not isolated phase peaks or combined training/rollout device usage."),
        "notes": [
            "Timing mode observes only controller boundaries and exact workload dumping; it does not check GPU calls, kernels, memory or optimizer events.",
            "Preserved trainer_stdout.log supplements steps missing from the driver console; metric_source records the chosen file without duplicating steps.",
            "Full-step time comes from upstream timing_s/step, which includes publication; do not sum parallel/nested spans.",
            "Post-sleep rollout process memory includes graphs, workspaces and CUDA contexts; it is not graph memory alone.",
            "Observe mode does not reset peaks; PyTorch high-water values are process-wide, not isolated phase peaks.",
            "Physical-forward spans count forward calls and shapes; backward occurs outside those spans, inside the upstream training batch.",
            "Positive gradient norms establish nonzero update work, not improved learning quality.",
            "Pinned V1 clip_ratio compares lengths to batch padding width; cap-hit ratio here compares to the configured single-turn cap. Hitting the cap alone does not distinguish truncation from EOS at that length.",
            "Engine state sizes are local tensor payloads, not allocator reservations. Transfer spans are host-call intervals; non-blocking copy completion is not implied by the end record.",
            "Runtime warnings remain recorded even when all observed steps and calls completed; a zero driver exit code does not prove clean worker teardown.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.directory.resolve())
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"checks": report["checks"], "nonzero_gradient_steps": report["nonzero_gradient_steps"],
                      "output": str(args.output)}, indent=2))
    return 0 if all(report["checks"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
