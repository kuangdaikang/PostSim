from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from postsim.contracts import Capabilities, Completion, ExecutionPlan, GeneratedSample, Operation
from postsim.errors import BackendFailure, CapacityExceeded, CoverageMissing, StateConflict
from postsim.models import FixtureRoleModels
from postsim.workload import Workload
from postsim.runner import Simulator
from postsim.state import StorageLedger, VersionState
from postsim.workflow import SyncGRPO

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class FixedReports:
    """Precomputed native-shaped reports, not a timing model or event kernel."""
    capabilities = Capabilities((0,), ("compute",), "whole_graph", False)

    def __init__(self, ends=(5000, 6000, 8000, 10000, 11000)):
        self.ends = iter(ends)
        self.now_ns = 0
        self.closed = False

    def execute(self, plan):
        start = self.now_ns
        self.now_ns = next(self.ends)
        return Completion(plan.execution_id, start, self.now_ns, ((0, self.now_ns),))

    def close(self):
        self.closed = True


class CoreTests(unittest.TestCase):
    def config(self):
        return json.loads((EXAMPLES / "sync_fixture.json").read_text())

    def workload(self):
        return Workload.from_path(EXAMPLES / "sync_workload.json")

    def run_fixture(self, config):
        backend = FixedReports()
        with tempfile.TemporaryDirectory() as directory:
            simulator = Simulator(config, backend, self.workload(), FixtureRoleModels(config["role_models"]))
            summary = simulator.run(Path(directory))
            return summary, simulator.events, backend

    def test_sync_semantics_and_visibility(self):
        summary, events, backend = self.run_fixture(self.config())
        self.assertEqual(summary["status"], "completed")
        self.assertTrue(backend.closed)
        self.assertEqual(summary["total_ns"], 11000)
        self.assertEqual(summary["versions"]["training_version"], 2)
        self.assertEqual(summary["versions"]["published_version"], 2)
        completed = [e for e in events if e["event"] == "completed"]
        self.assertEqual([e["time_ns"] for e in completed], [5000, 6000, 10000, 11000])
        self.assertEqual([u["completed_ns"] for u in summary["versions"]["updates"]], [8000, 10000])
        self.assertNotIn("reward", json.dumps(completed[0]))
        self.assertEqual([s["reward"] for s in completed[1]["scored"]], [0, 1, 1, 0])
        self.assertEqual([s["request"]["version"] for s in completed[0]["generated"]], [0] * 4)
        self.assertEqual([e["versions"]["published_version"] for e in completed], [0, 0, 0, 2])
        self.assertEqual(summary["storage"]["peak_bytes"], {"gpu:0": 57344})
        self.assertEqual(summary["storage"]["used_bytes"], {"gpu:0": 40960})
        self.assertTrue(all(not a["readers"] and a["writer"] is None
                            for a in summary["storage"]["allocations"].values()))

    def test_round_inputs_and_multiple_epochs_are_independent_of_versions(self):
        config = self.config()
        data = json.loads((EXAMPLES / "sync_workload.json").read_text())
        data["rounds"][0]["training"]["epochs"].append([["B2", "B1"], ["A2", "A1"]])
        data["rounds"].append({"samples": [
            {"sample_id": "C1", "group_id": "C", "prompt_tokens": 12, "output_tokens": 1, "reward": 0},
            {"sample_id": "C2", "group_id": "C", "prompt_tokens": 12, "output_tokens": 6, "reward": 1}],
            "training": {"epochs": [[["C2", "C1"]]]}})
        workload = Workload(data["rounds"])
        backend = FixedReports((5000, 6000, 8000, 10000, 12000, 14000, 15000,
                                21000, 22000, 24000, 25000))
        with tempfile.TemporaryDirectory() as directory:
            simulator = Simulator(config, backend, workload, FixtureRoleModels(config["role_models"]))
            summary = simulator.run(Path(directory))
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["completed_rounds"], 2)
        self.assertEqual(summary["versions"]["published_version"], 5)
        updates = summary["versions"]["updates"]
        self.assertEqual([u["epoch"] for u in updates], [0, 0, 1, 1, 0])
        self.assertEqual(updates[2]["samples"], ["B2", "B1"])
        self.assertEqual(updates[-1]["samples"], ["C2", "C1"])
        completed = [e for e in simulator.events if e["event"] == "completed"]
        self.assertEqual(sum(e["command"]["role"] == "update" for e in completed), 2)
        generated = [e["generated"] for e in completed if "generated" in e]
        self.assertEqual([s["request"]["version"] for s in generated[1]], [4, 4])
        self.assertEqual([s["output_tokens"] for s in generated[1]], [1, 6])
        self.assertEqual([s["request"]["prompt_tokens"] for s in generated[1]], [12, 12])
        self.assertEqual(summary["total_ns"], 25000)
        self.assertTrue(backend.closed)

    def test_fixed_outcomes_do_not_require_a_parameter_version(self):
        workload = self.workload()
        request = SyncGRPO(workload).requests(VersionState())[0]
        outcome = workload.resolve(replace(request, version=9))
        self.assertEqual((outcome.output_tokens, outcome.reward, outcome.request.version), (2, 0, 9))
        with self.assertRaises(CoverageMissing):
            workload.resolve(replace(request, round_id=1))

    def test_allocation_alias_conflicts_and_safe_release(self):
        ledger = StorageLedger({"gpu:0": 100})
        ledger.allocate("weight", "gpu:0", 40)
        ledger.bind("train", "weight")
        ledger.bind("rollout", "weight")
        self.assertEqual(ledger.used("gpu:0"), 40)
        read = ledger.admit("generate", (), ("rollout",), ())
        with self.assertRaises(StateConflict):
            ledger.admit("update", (), (), ("train",))
        with self.assertRaises(StateConflict):
            ledger.release("weight")
        ledger.finish(read)
        write = ledger.admit("update", (), (), ("train",))
        with self.assertRaises(StateConflict):
            ledger.admit("generate", (), ("rollout",), ())
        ledger.finish(write)
        with self.assertRaises(StateConflict):
            ledger.finish(write)
        ledger.unbind("train")
        with self.assertRaises(StateConflict):
            ledger.release("weight")  # rollout alias still keeps it alive.
        ledger.unbind("rollout")
        ledger.release("weight")
        self.assertEqual(ledger.used("gpu:0"), 0)

    def test_failed_admission_has_no_leak_or_peak_change(self):
        ledger = StorageLedger({"gpu:0": 100})
        ledger.allocate("weight", "gpu:0", 40)
        ledger.bind("train", "weight")
        before = ledger.snapshot()
        with self.assertRaises(CapacityExceeded):
            ledger.admit("op", (("temporary1", "gpu:0", 30), ("temporary2", "gpu:0", 40)),
                         (), ("train",))
        self.assertEqual(before, ledger.snapshot())

    def test_completion_creates_state_and_migration_respects_aliases(self):
        ledger = StorageLedger({"gpu:0": 100, "cpu:0": 100})
        create = ledger.admit("step", (("moments", "gpu:0", 40),), (), (),
                              (("optimizer", "moments"),))
        self.assertNotIn("optimizer", ledger.views)
        with self.assertRaises(StateConflict):
            ledger.release("moments")
        ledger.finish(create, completed=True)
        ledger.bind("checkpoint", "moments")
        move = ledger.admit("offload", (("cpu_moments", "cpu:0", 40),), (), ("optimizer",),
                            (("optimizer", "cpu_moments"),), (("optimizer", "gpu:0"),))
        self.assertEqual(ledger.views["optimizer"], "moments")
        self.assertEqual((ledger.used("gpu:0"), ledger.used("cpu:0")), (40, 40))
        ledger.finish(move, completed=True)
        self.assertEqual(ledger.views["optimizer"], "cpu_moments")
        self.assertEqual(ledger.views["checkpoint"], "moments")
        with self.assertRaises(StateConflict):
            ledger.admit("update", (), (), ("optimizer",), required_devices=(("optimizer", "gpu:0"),))
        ledger.unbind("checkpoint")
        ledger.release("moments")
        restore = ledger.admit("restore", (("restored", "gpu:0", 40),), (), ("optimizer",),
                               (("optimizer", "restored"),), (("optimizer", "cpu:0"),))
        ledger.finish(restore, completed=True)
        self.assertEqual((ledger.used("gpu:0"), ledger.used("cpu:0")), (40, 0))
        self.assertEqual(set(ledger.allocations), {"restored"})

    def test_failed_backend_discards_destination_and_keeps_source(self):
        class FailedCopy(FixedReports):
            def execute(self, plan):
                raise BackendFailure("Native copy completion was not received")

        class MigrationModel:
            def prepare(self, command, outcomes, samples):
                return (ExecutionPlan(command, (Operation("copy", "memory_store", 0, 0, memory_bytes=8192),),
                                      (("destination", "cpu:0", 8192),), (), ("optimizer",), "synthetic_fixture",
                                      fragment_id="offload", completed_bindings=(("optimizer", "destination"),),
                                      required_devices=(("optimizer", "gpu:0"),)),)

        config = self.config()
        config["storage"]["capacities"]["cpu:0"] = 8192
        backend = FailedCopy()
        with tempfile.TemporaryDirectory() as directory:
            simulator = Simulator(config, backend, self.workload(), MigrationModel())
            summary = simulator.run(Path(directory))
        self.assertEqual(summary["status"], "backend_failure")
        self.assertTrue(backend.closed)
        self.assertEqual(summary["storage"]["views"]["optimizer"], "optimizer")
        self.assertNotIn("destination", summary["storage"]["allocations"])
        self.assertEqual(summary["storage"]["used_bytes"], {"gpu:0": 40960, "cpu:0": 0})
        self.assertIsNone(summary["storage"]["allocations"]["optimizer"]["writer"])
        self.assertEqual(summary["completed_rounds"], 0)

    def test_early_training_cannot_consume_unscored_data(self):
        workload = self.workload()
        workflow = SyncGRPO(workload)
        versions = VersionState()
        command = workflow.next_command(versions)
        plans = tuple(workload.resolve(r) for r in workflow.requests(versions))
        workflow.completed(command, tuple(GeneratedSample(p.request, p.output_tokens, p.provenance) for p in plans))
        self.assertEqual(workflow.phase, "score")
        workflow.phase = "update"  # Corrupted state must still fail input-readiness checks.
        with self.assertRaises(StateConflict):
            workflow.next_command(versions)

    def test_update_sequence_and_publication_are_distinct(self):
        versions = VersionState()
        versions.update(0, 1, ("A1", "A2"), 0, 0, 0, 10)
        self.assertEqual(versions.published_version, 0)
        with self.assertRaises(StateConflict):
            versions.update(0, 2, ("B1", "B2"), 0, 0, 1, 20)
        with self.assertRaises(StateConflict):
            versions.publish(0, 10)
        versions.publish(1, 10)
        self.assertEqual(versions.published_version, 1)

    def test_capacity_failure_does_not_run_backend(self):
        config = self.config()
        config["storage"]["capacities"]["gpu:0"] = 40960
        summary, events, backend = self.run_fixture(config)
        self.assertEqual(summary["status"], "capacity_exceeded")
        self.assertEqual(backend.now_ns, 0)
        self.assertEqual(summary["storage"]["used_bytes"], {"gpu:0": 40960})

    def test_invalid_logical_consumption_is_rejected(self):
        data = json.loads((EXAMPLES / "sync_workload.json").read_text())
        data["rounds"][0]["training"]["epochs"][0] = [["unknown", "A1"], ["B1", "B2"]]
        with self.assertRaises(ValueError):
            Workload(data["rounds"])

    def test_completed_steps_survive_a_failed_actor_offload(self):
        class FailedExit(FixedReports):
            def execute(self, plan):
                if plan.fragment_id == "offload":
                    raise BackendFailure("Transfer failed after both optimizer steps")
                return super().execute(plan)

        class ExitModel(FixtureRoleModels):
            def prepare(self, command, outcomes, samples):
                plans = super().prepare(command, outcomes, samples)
                if command.role != "update":
                    return plans
                return plans + (ExecutionPlan(
                    command, (Operation("copy", "memory_store", 0, 0, memory_bytes=8192),),
                    (("cpu_optimizer", "cpu:0", 8192),), (), ("optimizer",), "synthetic_fixture",
                    fragment_id="offload", completed_bindings=(("optimizer", "cpu_optimizer"),)),)

        config = self.config()
        config["storage"]["capacities"]["cpu:0"] = 8192
        with tempfile.TemporaryDirectory() as directory:
            simulator = Simulator(config, FailedExit(), self.workload(), ExitModel(config["role_models"]))
            summary = simulator.run(Path(directory))
        self.assertEqual(summary["status"], "backend_failure")
        self.assertEqual(summary["versions"]["training_version"], 2)
        self.assertEqual(summary["versions"]["published_version"], 0)
        self.assertEqual([u["completed_ns"] for u in summary["versions"]["updates"]], [8000, 10000])
        self.assertEqual(summary["storage"]["views"]["optimizer"], "optimizer")
        self.assertNotIn("cpu_optimizer", summary["storage"]["allocations"])


if __name__ == "__main__":
    unittest.main()
