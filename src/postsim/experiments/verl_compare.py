"""Compare a matched simulation with one observed native GRPO run."""
import argparse
import json
from pathlib import Path


def compare(directory, simulation):
    analysis = directory / "analysis"
    native = json.loads((analysis / "native_report.json").read_text())
    inputs = json.loads((analysis / "summary.json").read_text())
    predicted = json.loads((simulation / "summary.json").read_text())
    if predicted["status"] != "completed":
        raise ValueError("Compare only a completed simulation")
    config = json.loads((simulation / "config.json").read_text())
    if (Path(config["role_models"]["source"]).resolve() != (analysis / "source/workload.json").resolve()
            or Path(config["workload"]).resolve() != (analysis / "workload.json").resolve()
            or predicted["completed_rounds"] != len(inputs["controller_windows"])):
        raise ValueError("Simulation must use this run's complete workload and batching source")
    phases = {"generate": "gen", "old_log_prob": "old_log_prob", "reference": "ref",
              "update": "update_actor", "publish": "update_weights"}
    measured = {s["step"]: s["metrics"] for s in native["steps"]}
    sleep_times = {s["step"]: s["elapsed_s"] for s in native.get("state_snapshots", [])
                   if s["phase"] == "rollout_sleep_barrier" and "elapsed_s" in s}
    by_round = {}
    for line in (simulation / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event["event"] == "completed":
            command, done = event["command"], event["completion"]
            by_round.setdefault(command["round_id"], {})[command["role"]] = (
                done["end_ns"] - done["start_ns"]) / 1e9
    rounds = []
    for window in inputs["controller_windows"]:
        step = window["step"]
        simulated = by_round[step - 1]
        total = sum(simulated.values())
        truth = window["publish_to_publish_s"] or window["controller_window_s"]
        stage_times = []
        for role, metric in phases.items():
            value = measured.get(step, {}).get("timing_s/" + metric)
            # Upstream gen includes sleep; compare their combined simulated cost.
            estimate = simulated[role] + (simulated["sleep"] if role == "generate" else 0)
            stage_times.append({"role": role, "simulation_s": estimate, "native_s": value,
                                "relative_error": None if value is None else (estimate - value) / value})
            if role == "generate":
                sleep = sleep_times.get(step)
                stage_times[-1].update(
                    native_sleep_s=sleep, simulated_sleep_s=simulated["sleep"],
                    native_gen_excluding_sleep_s=(value - sleep if value is not None and sleep is not None else None),
                    simulated_gen_excluding_sleep_s=simulated["generate"])
        native_stage_sum = (sum(s["native_s"] for s in stage_times)
                            if all(s["native_s"] is not None for s in stage_times) else None)
        rounds.append({"step": step, "simulation_s": total,
                       "controller_window_s": window["controller_window_s"],
                       "publish_to_publish_s": window["publish_to_publish_s"],
                       "native_stage_sum_s": native_stage_sum,
                       "controller_residual_s": (window["controller_window_s"] - native_stage_sum
                                                 if native_stage_sum is not None else None),
                       "interstep_gap_s": (window["publish_to_publish_s"] - window["controller_window_s"]
                                           if window["publish_to_publish_s"] is not None else None),
                       "comparison_window_s": truth,
                       "relative_error": (total - truth) / truth, "stages": stage_times})
    warm = rounds[1:]
    total_truth = sum(r["comparison_window_s"] for r in warm)
    total_prediction = sum(r["simulation_s"] for r in warm)
    aggregate_stages = []
    for index, role in enumerate(phases):
        stages = [r["stages"][index] for r in warm]
        estimate = sum(s["simulation_s"] for s in stages)
        truth = (sum(s["native_s"] for s in stages)
                 if all(s["native_s"] is not None for s in stages) else None)
        aggregate_stages.append({"role": role, "simulation_s": estimate, "native_s": truth,
                                 "error_s": None if truth is None else estimate - truth,
                                 "relative_error": None if truth is None else (estimate - truth) / truth})
        if role == "generate":
            for key in ("native_sleep_s", "simulated_sleep_s", "native_gen_excluding_sleep_s",
                        "simulated_gen_excluding_sleep_s"):
                aggregate_stages[-1][key] = (sum(s[key] for s in stages)
                                             if all(s[key] is not None for s in stages) else None)
    return {"scope": "Diagnostic comparison using each run's own observed workload; not an independent accuracy claim",
            "native_directory": str(directory), "simulation_directory": str(simulation),
            "batching_matches": inputs["batching_matches"], "costs": inputs["costs"],
            "native_checks": inputs["native_checks"], "rounds": rounds,
            "after_first_step": {"native_s": total_truth, "simulation_s": total_prediction,
                                 "relative_error": (total_prediction - total_truth) / total_truth},
            "after_first_step_stages": aggregate_stages,
            "simulated_major_memory_peak_bytes": predicted["storage"]["peak_bytes"],
            "notes": ["After the first step, compare continuous publication-to-publication windows, retaining interstep control/logging gaps. Cold initialization and observer/host dispatch are not simulated.",
                      "The extra exact-workload capture fetch is outside the native step timer but inside the continuous publication interval; its cost is retained, not subtracted.",
                      "Controller residual is the controller window minus the five reported stage times. It is not a measured missing-model cost; interstep gap is reported separately and missing phase metrics leave sums and residuals null.",
                      "Stage timing scopes differ: gen includes native sleep and concurrent scoring; publication includes control/IPC and KV wakeup. Missing console metrics stay null.",
                      "Generation subfields separate the directly observed nested sleep barrier for diagnosis only; the aggregate gen stage and complete continuous interval are unchanged.",
                      "First-step results are retained but excluded from the two-step diagnostic aggregate; two steps are not a steady-state estimate.",
                      "Timing mode adds no phase memory observations. Upstream actor process high-water marks are retained separately in the native report; neither they nor the simulated major-memory peak alone validate shared-device memory accuracy.",
                      "Recorded dispatch supplies the batching input; timing mode does not observe physical microbatches. Generation request arrival timing, allocator and runtime overhead remain limited; any communication calibration and its supported scope are recorded with the case configuration."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--simulation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.directory.resolve(), args.simulation.resolve())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["after_first_step"]))


if __name__ == "__main__":
    main()
