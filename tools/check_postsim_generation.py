#!/usr/bin/env python3
"""CPU comparison against the pinned native serving entry point."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parent / "related_work_code/llmservingsim"
EXAMPLE = ROOT / "examples/serving_sync_fixture.json"
PYTHON = ROOT.parent / ".venvs/llmservingsim/bin/python"


def run(command, cwd, log, expected=0):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT / "src"))
    with log.open("w") as stream:
        result = subprocess.run(["nice", "-n", "10", *map(str, command)], cwd=cwd, env=env,
                                stdout=stream, stderr=subprocess.STDOUT, timeout=30)
    if result.returncode != expected:
        raise AssertionError(f"Return code {result.returncode}, expected {expected}; see {log}")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def compare(output):
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads(EXAMPLE.read_text())
    inputs = json.loads((EXAMPLE.parent / config["workload"]).read_text())
    source = output / "workload.json"
    write_json(source, inputs)
    config["backend"]["repository"] = str(REPOSITORY)
    config["workload"] = str(source)
    workload = output / "requests.jsonl"
    workload.write_text("".join(json.dumps({
        "input_toks": r["prompt_tokens"], "output_toks": r["output_tokens"],
        "arrival_time_ns": 0}) + "\n" for r in inputs["rounds"][0]["samples"]))
    cases = []
    first = None
    for budget in (32, 16):
        directory = output / f"budget{budget}"
        directory.mkdir()
        case_config = copy.deepcopy(config)
        case_config["generation"]["max_num_batched_tokens"] = budget
        path = directory / "config.json"
        write_json(path, case_config)
        run([PYTHON, "-m", "postsim", "run", "--config", path, "--output", directory / "postsim"],
            ROOT, directory / "postsim.log")
        baseline_command = [PYTHON, "-m", "serving", "--cluster-config",
                            case_config["generation"]["cluster_config"], "--block-size", "16",
                            "--no-enable-prefix-caching", "--max-num-seqs", "4",
                            "--max-num-batched-tokens", str(budget), "--num-reqs", "4",
                            "--dataset", os.path.relpath(workload, REPOSITORY),
                            "--inputs-root", directory / "native_inputs", "--run-id", f"postsim_budget{budget}",
                            "--output", directory / "native.csv"]
        run(baseline_command, REPOSITORY, directory / "native.log")
        native_text = (directory / "native.log").read_text()
        match = re.search(r"Total clocks \(ns\)\s*:\s*(\d+)", native_text)
        if not match:
            raise AssertionError(f"Missing native clock; see {directory / 'native.log'}")
        native_ns = int(match.group(1))
        summary = json.loads((directory / "postsim/summary.json").read_text())
        events = [json.loads(line) for line in (directory / "postsim/events.jsonl").read_text().splitlines()]
        completions = [e for e in events if e["event"] == "completed"]
        assert completions[0]["completion"]["end_ns"] == native_ns
        assert summary["total_ns"] == native_ns + 6000
        assert [e["command"]["role"] for e in completions] == ["generate", "score", "update", "publish"]
        assert [e["time_ns"] - native_ns for e in completions[1:]] == [1000, 5000, 6000]
        assert [e["versions"]["published_version"] for e in completions] == [0, 0, 0, 2]
        assert [u["completed_ns"] - native_ns for u in summary["versions"]["updates"]] == [3000, 5000]
        assert "reward" not in json.dumps(completions[0])
        assert [r["reward"] for r in completions[1]["scored"]] == [0, 1, 1, 0]
        assert summary["generation"]["prompt_tokens"] == 128
        assert summary["generation"]["generated_tokens"] == 14
        assert summary["generation"]["memory"]["final_kv_used_blocks"] == 0
        memory = summary["generation"]["memory"]
        assert memory["joint_training_budget_connected"]
        assert summary["storage"]["allocations"]["rollout_weights"]["bytes"] == memory["weight_bytes"]
        admitted = next(e for e in events if e["event"] == "admitted" and e["command"]["role"] == "generate")
        pool = admitted["storage"]["allocations"]["kv_pool:round0.generate"]
        assert pool["bytes"] == memory["kv_capacity_blocks"] * memory["bytes_per_block"]
        initial_bytes = sum(a["bytes"] for a in config["storage"]["allocations"])
        assert admitted["storage"]["used_bytes"]["gpu:0"] == initial_bytes + pool["bytes"]
        assert "kv_pool:round0.generate" not in completions[0]["storage"]["allocations"]
        with (directory / "native.csv").open() as stream:
            rows = {int(r["request id"]): r for r in csv.DictReader(stream)}
        by_id = {r["request"]["sample_id"]: r for r in summary["generation"]["requests"]}
        requests = []
        for i, record in enumerate(inputs["rounds"][0]["samples"]):
            actual = by_id[record["sample_id"]]
            native = rows[i]
            for field, native_field in (("input_tokens", "input"), ("end_ns", "end_time"),
                                        ("latency_ns", "latency"), ("ttft_ns", "TTFT"), ("tpot_ns", "TPOT")):
                assert actual[field] == int(native[native_field]), (field, actual, native)
            assert actual["output_tokens"] == int(native["output"])
            requests.append({"sample_id": actual["request"]["sample_id"], "end_ns": actual["end_ns"],
                             "ttft_ns": actual["ttft_ns"], "tpot_ns": actual["tpot_ns"]})
        cases.append({"token_budget": budget, "exact_match": True, "generation_ns": native_ns,
                      "total_ns": summary["total_ns"], "batch_count": len(summary["generation"]["batches"]),
                      "requests": requests, "native_command": list(map(str, baseline_command)),
                      "memory": summary["generation"]["memory"]})
        if first is None:
            first = summary

    # The next round supplies different prompts, outcomes and update count;
    # no input contains an execution version or a parameter identity.
    second_round = copy.deepcopy(inputs["rounds"][0])
    for i, sample in enumerate(second_round["samples"]):
        sample.update(sample_id=("C1", "C2", "D1", "D2")[i],
                      group_id="C" if i < 2 else "D",
                      prompt_tokens=sample["prompt_tokens"] + 8,
                      output_tokens=sample["output_tokens"] + 1,
                      reward=1 - sample["reward"])
    second_round["training"]["epochs"] = [[[s["sample_id"] for s in reversed(second_round["samples"])]]]
    second_inputs = output / "second_requests.jsonl"
    second_inputs.write_text("".join(json.dumps({"input_toks": s["prompt_tokens"],
        "output_toks": s["output_tokens"], "arrival_time_ns": 0}) + "\n" for s in second_round["samples"]))
    second_command = list(cases[0]["native_command"])
    for flag, value in {"--dataset": os.path.relpath(second_inputs, REPOSITORY),
                        "--inputs-root": output / "second_native_inputs", "--run-id": "postsim_second",
                        "--output": output / "second_native.csv"}.items():
        second_command[second_command.index(flag) + 1] = str(value)
    run(second_command, REPOSITORY, output / "second_native.log")
    second_match = re.search(r"Total clocks \(ns\)\s*:\s*(\d+)", (output / "second_native.log").read_text())
    assert second_match is not None
    second_native_ns = int(second_match.group(1))
    write_json(output / "two_round_workload.json", {"rounds": [inputs["rounds"][0], second_round]})
    two_rounds = copy.deepcopy(config)
    two_rounds["workload"] = str(output / "two_round_workload.json")
    write_json(output / "two_rounds.json", two_rounds)
    run([PYTHON, "-m", "postsim", "run", "--config", output / "two_rounds.json",
         "--output", output / "two_rounds"], ROOT, output / "two_rounds.log")
    repeated = json.loads((output / "two_rounds/summary.json").read_text())
    assert repeated["completed_rounds"] == 2 and repeated["versions"]["published_version"] == 3
    bootstrap_ns = first["generation"]["session_bootstrap"]["end_ns"]
    assert repeated["total_ns"] == first["total_ns"] + second_native_ns + 4000 - bootstrap_ns
    assert repeated["generation"]["generated_tokens"] == 32
    assert repeated["generation"]["prompt_tokens"] == 288
    second_requests = [r for r in repeated["generation"]["requests"] if r["command_id"] == "round1.generate"]
    with (output / "second_native.csv").open() as stream:
        second_rows = {int(row["request id"]): row for row in csv.DictReader(stream)}
    expected_by_id = {s["sample_id"]: second_rows[i] for i, s in enumerate(second_round["samples"])}
    for request in second_requests:
        expected = expected_by_id[request["request"]["sample_id"]]
        assert request["request"]["version"] == 2
        assert request["request"]["round_id"] == 1
        assert request["input_tokens"] == int(expected["input"])
        assert request["output_tokens"] == int(expected["output"])
        assert request["end_ns"] - first["total_ns"] == int(expected["end_time"]) - bootstrap_ns
    reports = re.findall(r"sys\[0\] iteration (\d+) finished, (\d+) cycles,",
                         (output / "two_rounds/backend/backend.log").read_text())
    assert [int(i) for i, _ in reports] == list(range(len(reports)))
    assert len(reports) == len(repeated["generation"]["batches"]) + 8
    assert [p["version"] for p in repeated["versions"]["publications"]] == [2, 3]
    # Individually the vendor budget fits, but the shared reservation must also
    # respect other roles' state. Reject before issuing any generation graph.
    capacity_config = copy.deepcopy(config)
    capacity_config["storage"]["allocations"].append({
        "id": "additional_training_state", "device": "gpu:0", "bytes": 11 * 1024**3, "views": []})
    write_json(output / "capacity_conflict.json", capacity_config)
    run([PYTHON, "-m", "postsim", "run", "--config", output / "capacity_conflict.json",
         "--output", output / "capacity_conflict"], ROOT, output / "capacity_conflict.log", expected=2)
    rejected = json.loads((output / "capacity_conflict/summary.json").read_text())
    assert rejected["status"] == "capacity_exceeded" and rejected["total_ns"] == 0
    assert not rejected["generation"]["batches"]
    assert rejected["generation"]["memory"]["kv_capacity_blocks"] == first["generation"]["memory"]["kv_capacity_blocks"]
    assert not any(k.startswith("kv_pool:") for k in rejected["storage"]["allocations"])

    result = {"scope": "CPU generation equivalence, shared fixed-pool admission and persistent native clock; not real GRPO or H200 accuracy",
              "cases": cases, "two_rounds": {"passed": True, "total_ns": repeated["total_ns"],
              "native_graphs_in_one_session": len(reports), "published_versions": [2, 3],
              "outcome_source": "Independent per-round fixed inputs; changed second-round prompts, outcomes and minibatches"},
              "shared_capacity": {"passed": True, "capacity_conflict_status": rejected["status"],
                                  "generation_graphs_before_rejection": 0,
                                  "fixed_pool_bytes": first["generation"]["memory"]["kv_pool_bytes"],
                                  "scope": "Synthetic training state with vendor generation weights/pool; no measured capacity benefit"},
              "artifacts": str(output),
              "gpu_used": False, "limitations": config["limitations"]}
    write_json(output / "validation.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    args = parser.parse_args()
    result = compare(args.output.resolve())
    print(json.dumps({"status": "passed", "cases": [
        {k: c[k] for k in ("token_budget", "generation_ns", "batch_count", "exact_match")}
        for c in result["cases"]], "two_rounds": result["two_rounds"], "artifacts": result["artifacts"]}, indent=2))
