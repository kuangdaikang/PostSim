"""Preparation must gate its consumers, not an entire role or GPU timeline."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from postsim.backends.simai import SimAISimulation
from postsim.backends.simai_dag import SimAIDagBackend
from postsim.contracts import Command, ExecutionPlan, GeneratedSample, NodeState, Request, UpdateStep
from postsim.grpo import CPU_VMM_PRESETS_NS
from postsim.preparation import add_fsdp_preparation
from postsim.training import FSDP2OperatorWorkload, FSDP2TrainingModel, TrainingTask
from test_policy import add_forwards
from test_simai_simulation import BINARY, inputs
from test_training import small_source


def ancestors(operations, identifier):
    found, pending = set(), list(operations[identifier].depends_on)
    while pending:
        parent = pending.pop()
        if parent not in found:
            found.add(parent)
            pending.extend(operations[parent].depends_on)
    return found


class PreparationTests(unittest.TestCase):
    def test_training_uses_local_dependencies_and_keeps_minibatch_boundaries(self):
        source = small_source()
        second = deepcopy(source["steps"][0])
        second["minibatch_id"] = 1
        source["steps"].append(second)
        work = FSDP2OperatorWorkload(source)
        costs = {t.cost_key: 100 for i in range(2) for t in work.tasks(i) if t.kind == "compute"}
        model = FSDP2TrainingModel(work, costs, "synthetic", preparation_delays_ns=CPU_VMM_PRESETS_NS["preparation"])
        samples = {sample: GeneratedSample(Request(sample, "g", 0, 4, 0), batch["tokens"] - 4, "synthetic")
                   for rank in source["steps"][0]["ranks"] for batch in rank["micro_batches"]
                   for sample in batch["sample_ids"]}
        command = Command("actor", "update", 0, tuple(samples), 0, 2,
                          tuple(UpdateStep(0, i, tuple(samples)) for i in range(2)))
        plan, = model.prepare(command, (), samples)
        operations = {op.operation_id: op for op in plan.operations}
        self.assertFalse(any(name.endswith("/prepare_buffers") for name in operations))
        self.assertEqual(sum(name.endswith("/optimizer_state_prepare") for name in operations), 2)
        self.assertEqual(sum(name.endswith("/optimizer_workspace_prepare") for name in operations), 4)
        for rank in range(2):
            prefix = f"round0/epoch0/minibatch0/r{rank}/"
            pack = prefix + "micro0/layer0/backward/pack"
            prep = pack + "/gradient_pack_prepare"
            self.assertIn(prep, operations[pack].depends_on)
            # CPU preparation does not wait for the gradient GPU kernel to finish.
            gradient = prefix + "micro0/layer0/backward/input_residual_grad_sum"
            self.assertNotIn(gradient, ancestors(operations, prep))
            # It still follows the CPU reaching this microbatch's forward/backward.
            self.assertIn(prefix + "micro0/layer0/forward/attention/position_ready", ancestors(operations, prep))
            optimizer = prefix + "optimizer/adamw/optimizer_workspace_prepare"
            self.assertIn(prefix + "optimizer/norm_reduce", ancestors(operations, optimizer))
            self.assertNotIn(optimizer, ancestors(operations, prefix + "optimizer/norm"))
            for name in ("micro0/root/gather/cast", "micro0/embedding"):
                self.assertNotIn(prep, ancestors(operations, prefix + name))
            next_prep = f"round0/epoch0/minibatch1/r{rank}/micro0/root/gather/cast/parameter_prepare"
            self.assertIn(prefix + "optimizer/adamw", ancestors(operations, next_prep))
            self.assertTrue(all(f"/r{rank}/" in parent for parent in ancestors(operations, next_prep)))

    def test_reference_preparation_precedes_each_copy_without_global_gpu_wait(self):
        source = add_forwards(small_source())
        source["settings"]["analytic_transfers"] = True
        source["transfer_paths"] = {str(rank): ["host", f"pcie{rank}"] for rank in range(2)}
        work = FSDP2OperatorWorkload(source)
        tasks = work.forward_tasks(0, "reference")
        costs = {t.cost_key: 100 for t in tasks if t.kind == "compute"}
        original = work.bind_costs(tasks, costs)
        operations = {op.operation_id: op for op in add_fsdp_preparation(
            tasks, original, CPU_VMM_PRESETS_NS["preparation"])}
        for task, before in zip(tasks, original):
            self.assertTrue(set(before.depends_on) <= set(operations[task.task_id].depends_on))
            if task.kind == "transfer":
                prep = operations[task.task_id + "/reference_copy_prepare"]
                self.assertIn(prep.operation_id, operations[task.task_id].depends_on)
                self.assertEqual(prep.duration_ns, 800_000)
                self.assertNotIn(task.task_id, ancestors(operations, prep.operation_id))
        prefix = "round0/reference/r0/micro0/"
        layer_prep = prefix + "layer0/gather/h2d/reference_copy_prepare"
        self.assertNotIn(prefix + "embedding", ancestors(operations, layer_prep))
        self.assertNotIn(layer_prep, ancestors(operations, prefix + "embedding"))

    @unittest.skipUnless(BINARY.is_file(), "Requires native SimAI/ns-3 DAG frontend")
    def test_native_preparation_overlaps_submitted_gpu_and_communication(self):
        tasks = []
        for rank in range(2):
            prefix = f"r{rank}/"
            tasks.extend((
                TrainingTask(prefix + "rope", rank, "compute", "rope", (), "bf16", (), "forward", "layer"),
                TrainingTask(prefix + "attention", rank, "compute", "flash_attention_varlen", (), "bf16",
                             (prefix + "rope",), "forward", "layer"),
                TrainingTask(prefix + "communication", rank, "all_reduce", "all_reduce", (), "fp32",
                             (prefix + "rope",), "backward", "layer", communication_bytes=8),
                TrainingTask(prefix + "pack", rank, "compute", "fsdp_reduce_pack", (), "bf16",
                             (prefix + "attention",), "backward", "layer")))
        costs = {(kernel, "bf16", (), ()): duration for kernel, duration in
                 (("rope", 20_000), ("flash_attention_varlen", 100_000), ("fsdp_reduce_pack", 1_000))}
        original = tuple(replace(op, state=NodeState()) for op in FSDP2OperatorWorkload.bind_costs(tasks, costs))
        operations = add_fsdp_preparation(tasks, original, {"gradient_pack_prepare": 30_000})
        plan = ExecutionPlan(Command("local_prep", "update", 0, (), 0), operations, (), (), (), "synthetic")
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            inputs(directory, ranks=2)
            backend = SimAIDagBackend(SimAISimulation(BINARY), directory / "topology.txt",
                                     directory / "network.conf", directory / "backend")
            events = []
            completion = backend.execute(plan, on_operation=events.append)
        times = {(event.operation_id, event.phase): event.time_ns for event in events}
        for rank in range(2):
            prefix = f"r{rank}/"
            self.assertEqual(times[prefix + "rope", "start"], 0)
            self.assertEqual(times[prefix + "pack/gradient_pack_prepare", "start"], 20_000)
            self.assertEqual(times[prefix + "attention", "start"], 20_000)
            self.assertLess(times[prefix + "communication", "start"],
                            times[prefix + "pack/gradient_pack_prepare", "complete"])
            self.assertEqual(times[prefix + "pack/gradient_pack_prepare", "complete"], 50_000)
            self.assertEqual(times[prefix + "pack", "start"], 120_000)
        # The 30 us host preparation is hidden by 100 us GPU work, not added to it.
        self.assertEqual(completion.end_ns, 121_000)


if __name__ == "__main__":
    unittest.main()
