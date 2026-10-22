#!/usr/bin/env python3
"""Check state boundaries and native memory nodes; all sizes/costs are synthetic."""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from postsim.backends.astra import NativeAstraBackend
from postsim.contracts import ExecutionPlan, Operation
from postsim.models import FixtureRoleModels
from postsim.workload import Workload
from postsim.runner import Simulator


class OptimizerFragmentsFixture(FixtureRoleModels):
    """Offload surrounds the actor call, which may contain many optimizer steps."""
    state_bytes = 8192

    def prepare(self, command, outcomes, samples):
        if command.role != "update":
            return super().prepare(command, outcomes, samples)
        prefix = command.command_id
        first = command.input_version == 0
        gpu_state, cpu_state = f"{prefix}:gpu_state", f"{prefix}:cpu_state"
        workspace = ((f"{prefix}:workspace", "gpu:0", self.workspace["update"]),)
        fragments = []
        if not first:
            fragments.append(ExecutionPlan(
                command, (Operation(f"{prefix}:load", "memory_load", 0, 0, memory_bytes=self.state_bytes),),
                ((gpu_state, "gpu:0", self.state_bytes),), (), ("optimizer",), "synthetic_fixture",
                fragment_id="restore", completed_bindings=(("optimizer", gpu_state),),
                required_devices=(("optimizer", "cpu:0"),)))
        for i, _ in enumerate(command.steps):
            step_prefix = f"{prefix}:step{i}"
            creates_state = first and i == 0
            fragments.append(ExecutionPlan(
                command, (Operation(f"{step_prefix}:forward", "compute", 0, 500),
                          Operation(f"{step_prefix}:backward", "compute", 0, 500, (f"{step_prefix}:forward",))),
                workspace, ("training_weights",), (), "synthetic_fixture",
                fragment_id=f"step{i}:forward_backward", required_devices=(("training_weights", "gpu:0"),)))
            fragments.append(ExecutionPlan(
                command, (Operation(f"{step_prefix}:optimizer", "compute", 0, 1000),),
                workspace + (((gpu_state, "gpu:0", self.state_bytes),) if creates_state else ()), (),
                ("training_weights",) if creates_state else ("training_weights", "optimizer"), "synthetic_fixture",
                fragment_id=f"step{i}:optimizer_step", optimizer_step=i,
                completed_bindings=(("optimizer", gpu_state),) if creates_state else (),
                required_devices=(("training_weights", "gpu:0"),) if creates_state else
                                 (("training_weights", "gpu:0"), ("optimizer", "gpu:0"))))
        fragments.append(ExecutionPlan(
            command, (Operation(f"{prefix}:store", "memory_store", 0, 0, memory_bytes=self.state_bytes),),
            ((cpu_state, "cpu:0", self.state_bytes),), (), ("optimizer",), "synthetic_fixture",
            fragment_id="offload", completed_bindings=(("optimizer", cpu_state),),
            required_devices=(("optimizer", "gpu:0"),)))
        return tuple(fragments)


def check(output):
    output.mkdir(parents=True, exist_ok=False)
    examples = ROOT / "examples"
    config = json.loads((examples / "sync_fixture.json").read_text())
    data = json.loads((examples / "sync_workload.json").read_text())
    data["rounds"].append(copy.deepcopy(data["rounds"][0]))
    data["rounds"][0]["training"]["epochs"].append([["B2", "B1"], ["A2", "A1"]])
    config["storage"]["capacities"]["cpu:0"] = OptimizerFragmentsFixture.state_bytes
    config["storage"]["allocations"] = [a for a in config["storage"]["allocations"] if a["id"] != "optimizer"]
    config["scope"] = "Synthetic optimizer lifecycle across actor calls, epochs and minibatches on native ASTRA"
    source = output / "workload.json"
    source.write_text(json.dumps(data, indent=2) + "\n")
    config["workload"] = str(source)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    backend = NativeAstraBackend(ROOT.parent / "related_work_code/llmservingsim", output / "backend")
    try:
        simulator = Simulator(config, backend, Workload.from_path(source),
                              OptimizerFragmentsFixture(config["role_models"]))
        summary = simulator.run(output)
    finally:
        backend.close()
    assert summary["status"] == "completed", summary["diagnosis"]
    assert summary["completed_rounds"] == 2 and summary["versions"]["published_version"] == 6
    assert summary["total_ns"] == 26096
    admitted = {e["execution_id"]: e for e in simulator.events if e["event"] == "admitted"}
    finished = [e for e in simulator.events if e["event"] == "fragment_completed"]
    assert len(finished) == 21
    transfers = []
    for event in finished:
        stage = event["execution_id"].split(":")[-1]
        view = event["storage"]["views"].get("optimizer")
        if stage == "forward_backward":
            if event["command"]["round_id"] == 0 and ":step0:" in event["execution_id"]:
                assert view is None
            else:
                assert event["storage"]["allocations"][view]["device"] == "gpu:0"
        if stage == "optimizer_step":
            assert event["storage"]["allocations"][view]["device"] == "gpu:0"
        if stage in ("restore", "offload"):
            before = admitted[event["execution_id"]]["storage"]
            source_id = before["views"]["optimizer"]
            target_device = "gpu:0" if stage == "restore" else "cpu:0"
            assert before["allocations"][source_id]["device"] != target_device
            assert sum(a["bytes"] for a in before["allocations"].values()
                       if a["device"] == "cpu:0") == OptimizerFragmentsFixture.state_bytes
            assert event["storage"]["allocations"][view]["device"] == target_device
            assert source_id not in event["storage"]["allocations"]
            duration = event["completion"]["end_ns"] - event["completion"]["start_ns"]
            assert duration == 32  # 8192 bytes / the explicit 256 GB/s fixture memory model.
            transfers.append({"execution_id": event["execution_id"], "native_duration_ns": duration})
    assert len(transfers) == 3  # Two actor exits, one restore; never per minibatch.
    updates = summary["versions"]["updates"]
    assert [u["epoch"] for u in updates] == [0, 0, 1, 1, 0, 0]
    assert [u["version"] for u in updates] == list(range(1, 7))
    assert [p["version"] for p in summary["versions"]["publications"]] == [4, 6]
    actor_calls = [e for e in simulator.events if e["event"] == "completed" and e["command"]["role"] == "update"]
    assert len(actor_calls) == 2
    assert summary["storage"]["used_bytes"] == {"gpu:0": 32768, "cpu:0": 8192}
    assert all(not a["readers"] and a["writer"] is None for a in summary["storage"]["allocations"].values())
    result = {"status": "passed", "scope": config["scope"], "gpu_used": False,
              "native_graphs_in_one_session": len(finished), "total_ns": summary["total_ns"],
              "completed_rounds": 2, "optimizer_steps": len(updates), "actor_calls": len(actor_calls),
              "published_versions": [4, 6], "transfers": transfers,
              "conclusion": "Six optimizer steps commit within two actor calls; state is created once, remains on GPU across minibatches/epochs, and transfers occur only at actor entry/exit. Versions 4 and 6 are published.",
              "limitations": "One virtual rank, whole-allocation serial boundaries, per-round fixed workload and synthetic costs; no H200 transfer calibration, complete SimAI schedule or joint serving KV budget.",
              "artifacts": str(output)}
    (output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    args = parser.parse_args()
    print(json.dumps(check(args.output.resolve()), indent=2))
