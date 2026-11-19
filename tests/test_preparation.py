"""Preparation must gate its consumers, not an entire role or GPU timeline."""
from copy import deepcopy
import unittest

from postsim.contracts import Command, GeneratedSample, Request, UpdateStep
from fixtures import CONTROL_PRESETS_NS
from postsim.policy import FSDP2ForwardModel
from postsim.training import FSDP2OperatorWorkload, FSDP2TrainingModel
from fixtures import add_forwards, small_source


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
        model = FSDP2TrainingModel(work, costs, "synthetic", preparation_delays_ns=CONTROL_PRESETS_NS["preparation"],
                                   role_io_delays_ns=CONTROL_PRESETS_NS["role_io"])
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
            prefix = f"actor/round0/epoch0/minibatch0/r{rank}/"
            pack = prefix + "micro0/layer0/backward/pack"
            prep = pack + "/gradient_pack_prepare"
            self.assertIn(prep, operations[pack].depends_on)
            # CPU preparation does not wait for the gradient GPU kernel to finish.
            gradient = prefix + "micro0/layer0/backward/input_residual_grad_sum"
            self.assertNotIn(gradient, ancestors(operations, prep))
            # It still follows the CPU reaching this microbatch's forward/backward.
            self.assertIn(prefix + "micro0/layer0/forward/attention/position_ready", ancestors(operations, prep))
            result = prefix + "micro0/loss/result_ready"
            self.assertEqual(operations[result].duration_ns, 0)
            self.assertIn(prefix + "micro0/loss", operations[result].depends_on)
            self.assertIn(result, ancestors(operations, prep))
            self.assertIn(result, ancestors(operations, prefix + "micro0/loss/backward"))
            self.assertNotIn(result, ancestors(operations, prefix + "micro0/lm_head"))
            first_prep = prefix + "micro0/root/gather/cast/parameter_prepare"
            self.assertIn(prefix + "micro0/loss_tokens", ancestors(operations, first_prep))
            optimizer = prefix + "optimizer/adamw/optimizer_workspace_prepare"
            self.assertIn(prefix + "optimizer/norm_reduce", ancestors(operations, optimizer))
            self.assertIn(prefix + "optimizer/clip", operations[optimizer].depends_on)
            self.assertNotIn(optimizer, ancestors(operations, prefix + "optimizer/norm"))
            for name in ("micro0/root/gather/cast", "micro0/embedding"):
                self.assertNotIn(prep, ancestors(operations, prefix + name))
            next_prep = f"actor/round0/epoch0/minibatch1/r{rank}/micro0/root/gather/cast/parameter_prepare"
            self.assertIn(prefix + "optimizer/adamw", ancestors(operations, next_prep))
            self.assertTrue(all(f"/r{rank}/" in parent for parent in ancestors(operations, next_prep)))
            submits = [op for op in plan.operations if op.rank == rank and op.operation_id.endswith("/operator_submit")]
            self.assertTrue(submits)
            self.assertTrue(all(op.kind == "host" and op.duration_ns == CONTROL_PRESETS_NS['preparation']['operator_submit'] for op in submits))
            autograd = [op for op in plan.operations if op.rank == rank and op.operation_id.endswith("/autograd_submit")]
            self.assertTrue(autograd)
            self.assertTrue(all(op.kind == "host" and op.duration_ns == CONTROL_PRESETS_NS['preparation']['autograd_submit'] for op in autograd))
            self.assertIn(prefix + "micro0/layer0/recompute/q_proj/autograd_submit", operations)
            self.assertNotIn(pack + "/autograd_submit", operations)  # Dedicated preparation already covers pack.
            self.assertNotIn(gradient, ancestors(operations, gradient + "/autograd_submit"))
            inputs = [op for op in plan.operations if op.rank == rank and op.operation_id.endswith("/update_input_prepare")]
            outputs = [op for op in plan.operations if op.rank == rank and op.operation_id.endswith("/update_result_collect")]
            self.assertEqual(len(inputs), 1)  # Per role, not repeated per minibatch.
            self.assertEqual(len(outputs), 1)
            self.assertIn(inputs[0].operation_id, ancestors(operations, first_prep))
            self.assertIn(f"actor/round0/epoch0/minibatch1/r{rank}/optimizer/adamw", ancestors(operations, outputs[0].operation_id))

    def test_forward_return_gates_next_microbatch_on_its_own_rank(self):
        source = add_forwards(small_source())
        # Both forward-only roles use two microbatches here.
        source["forwards"][1]["ranks"] = deepcopy(source["steps"][0]["ranks"])
        work = FSDP2OperatorWorkload(source)
        samples = {sample: GeneratedSample(Request(sample, "g", 0, 4, 0), batch["tokens"] - 4, "synthetic")
                   for rank in source["steps"][0]["ranks"] for batch in rank["micro_batches"]
                   for sample in batch["sample_ids"]}
        for role, result_name in (("old_log_prob", "entropy"), ("reference", "logprob")):
            costs = {t.cost_key: 100 for t in work.forward_tasks(0, role) if t.kind == "compute"}
            model = FSDP2ForwardModel(work, costs, "synthetic", role=role,
                                     preparation_delays_ns=CONTROL_PRESETS_NS["preparation"],
                                     role_io_delays_ns=CONTROL_PRESETS_NS["role_io"])
            plan, = model.prepare(Command(role, role, 0, tuple(samples), 0, 0), (), samples)
            operations = {op.operation_id: op for op in plan.operations}
            for rank in range(2):
                prefix = f"round0/{role}/r{rank}/"
                result = prefix + f"micro0/{result_name}"
                gate = result + "/result_ready"
                self.assertEqual(operations[gate].duration_ns, 0)
                self.assertIn(result, operations[gate].depends_on)
                prep_name = "parameter_prepare" if role == "old_log_prob" else "reference_copy_prepare"
                operation = "cast" if role == "old_log_prob" else "h2d"
                next_prep = prefix + f"micro1/root/gather/{operation}/{prep_name}"
                self.assertIn(gate, ancestors(operations, next_prep))
                self.assertTrue(all(f"/r{rank}/" in p for p in ancestors(operations, next_prep)))
                self.assertNotIn(gate, ancestors(operations, result))
                # A module submission waits for preceding CPU work, not its
                # own GPU completion; unit preparation covers FSDP hooks once.
                submit = prefix + "micro0/layer0/forward/q_proj/operator_submit"
                self.assertEqual(operations[submit].duration_ns, CONTROL_PRESETS_NS['preparation']['operator_submit'])
                self.assertNotIn(prefix + "micro0/layer0/forward/q_proj", ancestors(operations, submit))
                gather = prefix + f"micro0/layer0/gather/{operation}"
                self.assertNotIn(gather + "/operator_submit", operations)


if __name__ == "__main__":
    unittest.main()
