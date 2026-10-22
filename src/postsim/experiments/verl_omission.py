"""Post-hoc omission ablations of completed native synchronous GRPO runs (CPU only)."""
import argparse
import json
from pathlib import Path

from postsim.experiments.verl_report import summarize


def timing_ablation(report, records):
    phases = ("sample_and_update", "rollout_sleep_barrier", "publish_barrier")
    events = [r for r in records if r.get("phase") in phases]
    if len({r["pid"] for r in events}) != 1:
        raise ValueError("Expected one synchronous controller; worker spans must not be summed")
    starts = {(r["phase"], r["metadata"]["global_step"]): r for r in events if r["event"] == "begin"}
    ends = {(r["phase"], r["metadata"]["global_step"]): r for r in events if r["event"] == "end"}
    if len(starts) + len(ends) != len(events) or starts.keys() != ends.keys():
        raise ValueError("Controller spans are missing or duplicated")
    rows = []
    for step in report["steps"]:
        number, metrics = step["step"], step["metrics"]
        sample, sleep, publish = [ends[(phase, number)] for phase in phases]
        sample_start, sleep_start, publish_start = [starts[(phase, number)] for phase in phases]
        if not (sample_start["monotonic_ns"] <= sleep_start["monotonic_ns"]
                <= sleep["monotonic_ns"] <= sample["monotonic_ns"]
                <= publish_start["monotonic_ns"] <= publish["monotonic_ns"]
                and sleep["parent_span_id"] == sample["span_id"]
                and sample["parent_span_id"] is None and publish["parent_span_id"] is None):
            raise ValueError("Expected sleep inside sampling/update, followed by blocking publication")
        if any(r["status"] != "completed" for r in (sample, sleep, publish)):
            raise ValueError("An omitted phase did not complete")
        total = metrics["timing_s/step"]
        publication = metrics["timing_s/update_weights"]
        sleep_s = sleep["elapsed_ns"] / 1e9
        if not 0 <= publication + sleep_s <= total:
            raise ValueError("Omission durations exceed the complete step")
        rows.append({
            "step": number, "measured_step_s": total,
            "publication_s": publication, "sleep_s": sleep_s,
            "omit_publication_estimate_s": total - publication,
            "omit_publication_error_pct": 100 * publication / total,
            "omit_sleep_and_publication_estimate_s": total - publication - sleep_s,
            "omit_sleep_and_publication_error_pct": 100 * (publication + sleep_s) / total,
            "publication_probe_s": publish["elapsed_ns"] / 1e9,
            "other_time_preserved_s": total - publication - sleep_s,
        })
    later = rows[1:]
    if not later:
        raise ValueError("Need a completed step after the first startup step")
    total = sum(r["measured_step_s"] for r in later)
    publication = sum(r["publication_s"] for r in later)
    sleep_s = sum(r["sleep_s"] for r in later)
    return {"steps": rows, "post_first_step": {
        "steps": [r["step"] for r in later], "measured_s": total,
        "omitted_publication_s": publication, "omitted_sleep_s": sleep_s,
        "omit_publication_error_pct": 100 * publication / total,
        "omit_sleep_and_publication_error_pct": 100 * (publication + sleep_s) / total,
    }}


def memory_ablation(report, records):
    roles = {p["pid"]: p["role"] for s in report["state_snapshots"] for d in s["devices"]
             for p in d["processes"]}
    peaks = {"training": 0, "rollout": 0}
    overhead = 0
    for record in records:
        for device in record.get("memory", {}).get("nvml_devices", []):
            amounts = {role: 0 for role in peaks}
            for process in device["processes"]:
                role = roles[process["pid"]]
                if role not in amounts:
                    raise ValueError("Foreign GPU processes prevent this memory ablation")
                amounts[role] += process["used_bytes"]
            for role in peaks:
                peaks[role] = max(peaks[role], amounts[role])
            # NVML's device and process queries are not atomic; keep their largest
            # positive discrepancy rather than attributing it to model tensors.
            overhead = max(overhead, device["used_bytes"] - sum(amounts.values()))
    boundaries = [{"step": s["step"], "uuid": d["uuid"], "device_used_bytes": d["used_bytes"],
                   "training_process_bytes": sum(p["used_bytes"] for p in d["processes"]
                                                 if p["role"] == "training"),
                   "rollout_process_bytes": sum(p["used_bytes"] for p in d["processes"]
                                                if p["role"] == "rollout")}
                  for s in report["state_snapshots"] if s["phase"] == "publish_barrier"
                  for d in s["devices"]]
    independent = max(peaks.values()) + overhead
    joint = max(b["device_used_bytes"] for b in boundaries)
    budget = 88 * 2**30
    return {
        "scope": "Sampled memory ablation at unchanged allocation/KV-pool policy; not a new OOM run",
        "observed_role_peaks_bytes": peaks, "max_positive_device_query_discrepancy_bytes": overhead,
        "independent_sampled_peak_plus_overhead_bytes": independent,
        "post_publication_coexistence_lower_bound_bytes": joint,
        "post_publication_boundaries": boundaries,
        "illustrative_fixed_budget_bytes": budget,
        "independent_sampled_estimate_accepts_budget": independent <= budget,
        "observed_boundary_exceeds_budget": joint > budget,
        "limits": [
            "Role peaks are sampled NVML observations, not proven continuous isolated-phase maxima.",
            "The 88 GiB budget illustrates admission for this allocation policy; it is not an 88 GiB GPU experiment.",
            "Changing GPU capacity or gpu_memory_utilization can resize KV; those configurations require a new run.",
            "A sampled boundary above budget proves that this observed execution needs more; samples below it do not prove feasibility.",
        ],
    }


def analyze(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    config = dict(item.lstrip("+").split("=", 1) for item in manifest["overrides"])
    if config["trainer.v1.trainer_mode"] != "sync" or any(d["pids"] for d in manifest["gpu_preflight"].values()):
        raise ValueError("Expected the completed synchronous experiment on initially idle devices")
    report = summarize(directory)
    if not all(report["checks"].values()):
        raise ValueError("Native run checks failed")
    records = [json.loads(line) for file in sorted((directory / "observations").glob("*.jsonl"))
               for line in file.read_text().splitlines()]
    return {"source_directory": str(directory), "native_checks": report["checks"],
            "optimizer_offload": config["actor_rollout_ref.actor.fsdp_config.optimizer_offload"],
            "timing": timing_ablation(report, records), "memory": memory_ablation(report, records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "scope": "Measured-time oracle ablation of omitted transitions, not prospective simulator accuracy",
        "method": "Keep the same run's other measured time and remove only explicit serialized sleep/publication; never sum nested worker spans.",
        "cases": [analyze(p.resolve()) for p in args.directories],
        "limits": [
            "First step is retained but excluded from the post-first-step aggregate; only two later steps per policy are available.",
            "timing_s/gen already includes sleep; the omission subtracts it once. Optimizer transfer is retained within update_actor.",
            "No speed comparison between policies: generated responses differ and timings include observation/shared-host effects.",
            "This is a mechanism pilot, not evidence that ReaL/RLSim omit these phases or that PostSim is accurate.",
            "No statistical significance, steady-state speed or new hardware OOM claim; no new GPU work was launched.",
        ],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for case in result["cases"]:
        print(json.dumps({"case": Path(case["source_directory"]).name,
                          **case["timing"]["post_first_step"]}))


if __name__ == "__main__":
    main()
