from copy import deepcopy
import unittest

from postsim.contracts import Command, GeneratedSample, Request, ScoredSample
from postsim.errors import CoverageMissing, StateConflict
from postsim.policy import FSDP2ForwardModel
from postsim.state import StorageLedger, VersionState
from postsim.training import FSDP2OperatorWorkload
from postsim.workflow import SyncGRPO
from postsim.workload import Workload
from test_training import small_source


def add_forwards(source):
    source["forwards"] = []
    for step in source["steps"]:
        for role in ("old_log_prob", "reference"):
            ranks = deepcopy(step["ranks"])
            if role == "reference":
                for entry in ranks:
                    batches = entry["micro_batches"]
                    entry["micro_batches"] = [{"sample_ids": entry["sample_ids"],
                        "tokens": sum(b["tokens"] for b in batches),
                        "response_tokens": sum(b["response_tokens"] for b in batches),
                        "sequence_lengths": [n for b in batches for n in b["sequence_lengths"]]}]
            source["forwards"].append({"round_id": step["round_id"], "role": role, "ranks": ranks})
    return source


class PolicyTests(unittest.TestCase):
    def test_analytic_reference_copy_cast_dependencies_and_storage_lifetime(self):
        for ranks in (1, 2):
            with self.subTest(ranks=ranks):
                source = small_source()
                source["ranks"] = ranks
                source["steps"][0]["ranks"] = source["steps"][0]["ranks"][:ranks]
                for unit in source["model"]["units"]:
                    unit["shard_numel"] = unit["numel"] // ranks
                    for tensor in unit["tensors"]:
                        tensor["shard_shape"] = (tensor["shape"][0] // ranks, *tensor["shape"][1:])
                source["settings"].update(analytic_transfers=True, portable_costs=True)
                source["transfer_paths"] = {str(r): ["host", f"pcie:{r}"] for r in range(ranks)}
                work = FSDP2OperatorWorkload(add_forwards(source))
                tasks = work.forward_tasks(0, "reference")
                copies = [t for t in tasks if t.kind == "transfer"]
                self.assertEqual(len(copies), ranks * len(source["model"]["units"]))
                self.assertFalse(any(t.kernel == "host_to_device_fp32_bf16" for t in tasks))
                self.assertEqual(sum(t.memory_bytes for t in copies),
                                 sum(u["numel"] * 4 for u in source["model"]["units"]))
                costs = {t.cost_key: 100 for t in tasks if t.kind == "compute"}
                model = FSDP2ForwardModel(work, costs, "synthetic GPU costs; analytic transfers", role="reference")
                samples = {sample: GeneratedSample(Request(sample, "g", 0, 4, 0), batch["tokens"] - 4, "test")
                           for rank in source["steps"][0]["ranks"] for batch in rank["micro_batches"]
                           for sample in batch["sample_ids"]}
                plan = model.prepare(Command("ref", "reference", 0, tuple(samples), 0), (), samples)[0]
                operations = {op.operation_id: op for op in plan.operations}
                for copy in copies:
                    op = operations[copy.task_id]
                    cast = operations[copy.task_id.removesuffix("h2d") + "cast"]
                    self.assertEqual(op.kind, "transfer")
                    self.assertEqual(op.duration_ns, 0)
                    self.assertEqual(op.transfer_path, ("host", f"pcie:{copy.rank}"))
                    self.assertEqual(op.state.memory[0][2], op.memory_bytes)
                    self.assertIn(op.operation_id, cast.depends_on)
                    if ranks > 1:
                        gather = operations[copy.task_id.removesuffix("/h2d")]
                        self.assertIn(cast.operation_id, gather.depends_on)
                storage = StorageLedger({"cpu:0": 1000000, **{f"gpu:{r}": 1000000 for r in range(ranks)}})
                for allocation in model.parameter_allocations():
                    storage.allocate(allocation["id"], allocation["device"], allocation["bytes"])
                    for view in allocation["views"]:
                        storage.bind(view, allocation["id"])
                for op in plan.operations:
                    state = op.state
                    if state is None:
                        continue
                    admission = storage.admit(op.operation_id, state.memory, state.read_views, state.write_views,
                        state.completed_bindings, state.required_devices, state.completed_aliases, state.released_views)
                    self.assertTrue(all(view not in storage.views for view, _ in state.completed_bindings))
                    storage.finish(admission, completed=True)
                    self.assertTrue(all(view in storage.views for view, _ in state.completed_bindings))
                    self.assertTrue(all(view not in storage.views for view in state.released_views))
                self.assertTrue(all(storage.used(f"gpu:{r}") == 0 for r in range(ranks)))
                self.assertEqual(storage.used("cpu:0"), sum(a["bytes"] for a in model.parameter_allocations()))
                del source["transfer_paths"]["0"]
                with self.assertRaisesRegex(CoverageMissing, "transfer path"):
                    work.forward_tasks(0, "reference")

    def test_forward_work_has_separate_batches_entropy_and_reference_loading(self):
        work = FSDP2OperatorWorkload(add_forwards(small_source()))
        old, ref = work.forward_tasks(0, "old_log_prob"), work.forward_tasks(0, "reference")
        self.assertFalse(any(t.phase in ("backward", "optimizer", "recompute") for t in (*old, *ref)))
        self.assertEqual(sum(t.kernel == "entropy_from_logits" for t in old), 4)
        self.assertFalse(any(t.kernel == "entropy_from_logits" for t in ref))
        self.assertEqual(sum(t.kernel == "host_to_device_fp32_bf16" for t in ref), 8)
        self.assertEqual(sum(t.kernel == "embedding" for t in old), 4)
        self.assertEqual(sum(t.kernel == "embedding" for t in ref), 2)
        model = FSDP2ForwardModel(work, {}, "test", role="reference")
        self.assertEqual(sum(a["bytes"] for a in model.parameter_allocations()), 1692 * 2 * 4)
        self.assertEqual({a["device"] for a in model.parameter_allocations()}, {"cpu:0"})

    def test_workflow_requires_forwards_and_keeps_reference_frozen(self):
        samples = [{"sample_id": str(i), "group_id": "g", "prompt_tokens": 4,
                    "output_tokens": 4, "reward": i} for i in range(2)]
        entry = {"samples": samples, "training": {"epochs": [[["0", "1"]]]}}
        workload = Workload([entry, entry])
        workflow, versions = SyncGRPO(workload, policy_forwards=True), VersionState()
        phases = []
        while not workflow.finished:
            command = workflow.next_command(versions)
            phases.append(command.role)
            generated, scored = (), ()
            if command.role == "generate":
                generated = tuple(GeneratedSample(r, 4, "test") for r in workflow.requests(versions))
            elif command.role == "score":
                scored = tuple(ScoredSample(s, i) for i, s in enumerate(workflow.generated.values()))
            elif command.role == "reference":
                self.assertEqual(command.input_version, 0)
            elif command.role == "update":
                versions.update(command.input_version, command.output_version, command.sample_ids,
                                command.round_id, 0, 0, 1)
            elif command.role == "publish":
                versions.publish(command.input_version, 1)
            workflow.completed(command, generated, scored)
            if command.role == "score":
                workflow.phase = "update"
                with self.assertRaisesRegex(StateConflict, "forwards"):
                    workflow.next_command(versions)
                workflow.phase = "old_log_prob"
        self.assertEqual(phases, ["generate", "score", "old_log_prob", "reference", "advantage", "update", "publish"] * 2)


if __name__ == "__main__":
    unittest.main()
