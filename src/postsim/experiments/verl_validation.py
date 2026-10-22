"""Export one native run's exact workload and check the CPU batching contract."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from postsim.backends.fsdp2 import VerlFSDP2Source
from postsim.costs import OperatorCostTable
from postsim.publication import publication_cost_keys
from postsim.training import FSDP2OperatorWorkload
from postsim.workload import Workload
from postsim.experiments.verl_report import summarize


def observed_batches(records):
    beginnings = {(r["pid"], r["span_id"]): r for r in records if r["event"] == "begin"}
    roles = {"old_log_prob": "old_log_prob", "reference_log_prob": "reference", "actor_update": "update"}
    outer = {}
    for role_phase, role in roles.items():
        pids = {r["pid"] for r in beginnings.values() if r["phase"] == role_phase}
        for pid in pids:
            calls = sorted((r for r in beginnings.values() if r["pid"] == pid and r["phase"] == role_phase),
                           key=lambda r: r["monotonic_ns"])
            outer.update({(pid, r["span_id"]): (round_id, role) for round_id, r in enumerate(calls)})
    batches = defaultdict(list)
    for record in sorted(beginnings.values(), key=lambda r: r["monotonic_ns"]):
        if record["phase"] != "physical_forward":
            continue
        parent = record["parent_span_id"]
        while (record["pid"], parent) not in outer:
            parent = beginnings[(record["pid"], parent)]["parent_span_id"]
        round_id, role = outer[(record["pid"], parent)]
        meta = record["metadata"]
        batches[round_id, role, meta["rank"]].append(tuple(meta["sequence_lengths"]))
    return batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cost-table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from omegaconf import OmegaConf

    directory, output = args.directory.resolve(), args.output.resolve()
    manifest = json.loads((directory / "manifest.json").read_text())
    report = summarize(directory)
    # Ray can drop the final console metric during shutdown. Completion is
    # checked independently from direct spans, updates and dumped workloads.
    required = {k: v for k, v in report["checks"].items() if k != "native_step_metrics_complete"}
    if not all(required.values()):
        raise ValueError("Native execution checks failed")
    records = [json.loads(line) for file in sorted((directory / "observations").glob("*.jsonl"))
               for line in file.read_text().splitlines()]
    captures = sorted((r for r in records if r["event"] == "workload_round"), key=lambda r: r["round_id"])
    config = OmegaConf.load(directory / "resolved_config.yaml")
    actor = config.actor_rollout_ref.actor
    if actor.shuffle or actor.ppo_epochs != 1:
        raise ValueError("This validation exporter requires the selected unshuffled single-epoch actor")
    if [r["round_id"] for r in captures] != list(range(config.trainer.total_training_steps)):
        raise ValueError("Missing exact workload captures")
    mini = actor.ppo_mini_batch_size * config.actor_rollout_ref.rollout.n
    rounds = []
    for capture in captures:
        samples = capture["samples"]
        ids = [s["sample_id"] for s in samples]
        if len(ids) % mini:
            raise ValueError("Validation would require runtime padding")
        rounds.append({"samples": samples,
                       "training": {"epochs": [[ids[i:i + mini] for i in range(0, len(ids), mini)]]}})
    workload = Workload(rounds)
    output.mkdir(parents=True, exist_ok=False)
    (output / "workload.json").write_text(json.dumps({"rounds": rounds}, indent=2) + "\n")
    # The dump keys already contain V1's balanced DP dispatch order. Keep that
    # order as an explicit input rather than balancing a second time.
    config.trainer.balance_batch = False
    config_path = output / "batching_config.yaml"
    OmegaConf.save(config, config_path)
    source_config = Path(manifest["source_config"])
    repository = (source_config.parent / json.loads(source_config.read_text())["repository"]).resolve()
    source = VerlFSDP2Source(repository, Path(sys.executable)).generate(
        workload, config_path, Path(config.actor_rollout_ref.model.path), len(manifest["gpus"]), output / "source")
    source["controller"]["input_order"] = "recorded_same_run_post_balance_dispatch"
    (output / "source/workload.json").write_text(json.dumps(source, indent=2) + "\n")
    observed = None if manifest.get("probe_mode") == "timing" else observed_batches(records)
    comparisons = []
    expected = defaultdict(list)
    for item in source["steps"]:
        for rank in item["ranks"]:
            expected[item["round_id"], "update", rank["rank"]].extend(
                tuple(b["sequence_lengths"]) for b in rank["micro_batches"])
    for item in source["forwards"]:
        for rank in item["ranks"]:
            expected[item["round_id"], item["role"], rank["rank"]].extend(
                tuple(b["sequence_lengths"]) for b in rank["micro_batches"])
    for key in sorted(expected.keys() | observed.keys()) if observed is not None else ():
        comparisons.append({"round_id": key[0], "role": key[1], "rank": key[2],
                            "expected": expected[key], "observed": observed[key],
                            "matches": expected[key] == observed[key]})
    work = FSDP2OperatorWorkload(source)
    tasks = [t for i in range(len(source["steps"])) for t in work.tasks(i)]
    for forward in source["forwards"]:
        tasks.extend(work.forward_tasks(forward["round_id"], forward["role"]))
    table = OperatorCostTable.from_path(args.cost_table, hardware="NVIDIA H200 NVL")
    coverage = table.coverage(tasks, extra_keys=publication_cost_keys(source))
    (output / "cost_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    starts = {(r["pid"], r["span_id"]): r for r in records if r["event"] == "begin"}
    controller = {}
    for r in records:
        if r["event"] == "end" and r["phase"] in ("sample_and_update", "publish_barrier"):
            controller[r["metadata"]["global_step"], r["phase"]] = r
    windows = []
    for step in range(1, config.trainer.total_training_steps + 1):
        sample, publish = (controller[step, phase] for phase in ("sample_and_update", "publish_barrier"))
        start = starts[sample["pid"], sample["span_id"]]["monotonic_ns"]
        windows.append({"step": step, "start_ns": start, "end_ns": publish["monotonic_ns"],
                        "controller_window_s": (publish["monotonic_ns"] - start) / 1e9,
                        "publish_to_publish_s": ((publish["monotonic_ns"] - windows[-1]["end_ns"]) / 1e9
                                                 if windows else None)})
    result = {"scope": "Same-run measured lengths and explicit dispatch order; verifies inner batching, not predictive accuracy",
              "native_directory": str(directory), "native_checks": report["checks"],
              "batching_matches": all(c["matches"] for c in comparisons) if observed is not None else None,
              "batching": comparisons,
              "controller_windows": windows,
              "costs": {"exact": sum(not c["scaled"] for c in coverage["covered"]),
                        "scaled": sum(c["scaled"] for c in coverage["covered"]), "missing": len(coverage["missing"])},
              "notes": ["Each configuration records its own workload; no cross-run samples are reused.",
                        "Controller window runs from step entry to publication completion; it differs from the upstream step timer and includes observer overhead. Missing console metrics remain flagged.",
                        "After the first step, publication-to-publication intervals also retain interstep control/logging gaps; use this continuous window for full-loop comparisons.",
                        "Generation request arrival order/timing is not captured by this export."]}
    if observed is None:
        result["scope"] = "Timing-mode own-run workload and CPU batching source; no hot-path batch observations"
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "native_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"batching_matches": result["batching_matches"], "costs": result["costs"]}))
    return 0 if result["batching_matches"] is not False and not coverage["missing"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
