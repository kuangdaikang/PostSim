from copy import deepcopy
import unittest

from fixtures import CONTROL_PRESETS_NS
from postsim.preparation import add_fsdp_preparation
from postsim.contracts import Command, GeneratedSample, Request, UpdateStep
from postsim.training import FSDP2OperatorWorkload, FSDP2TrainingModel
from fixtures import small_source


class OperatorTests(unittest.TestCase):
    def test_adamw_workspace_follows_foreach_configuration(self):
        source = small_source()
        tensors = [tensor for unit in source["model"]["units"] for tensor in unit["tensors"]]
        source["model"]["parameter_order"] = [tensor["name"] for tensor in tensors]
        ids = tuple(sample for rank in source["steps"][0]["ranks"] for sample in rank["sample_ids"])
        samples = {sample: GeneratedSample(Request(sample, sample, 0, 4, 0), batch["tokens"] - 4, "test")
                   for rank in source["steps"][0]["ranks"] for batch in rank["micro_batches"]
                   for sample in batch["sample_ids"]}
        command = Command("update", "update", 0, ids, 0, steps=(UpdateStep(0, 0, ids),))
        for foreach, expected in ((True, 1692 * 4), (False, 256 * 3 * 4)):
            with self.subTest(foreach=foreach):
                source["settings"]["optimizer_foreach"] = foreach
                work = FSDP2OperatorWorkload(source)
                costs = {task.cost_key: 100 for task in work.tasks(0) if task.kind == "compute"}
                model = FSDP2TrainingModel(work, costs, "synthetic")
                plan, = model.prepare(command, {}, samples)
                adam = [operation for operation in plan.operations if operation.operation_id.endswith("optimizer/adamw")]
                self.assertEqual(len(adam), 2)
                self.assertTrue(all(operation.state.memory[0][2] == expected for operation in adam))
                self.assertTrue(all(operation.state.released_views for operation in adam))

    def test_gqa_backward_recompute_and_collective_payloads(self):
        work = FSDP2OperatorWorkload(small_source())
        tasks = {task.task_id.split("/r0/")[-1]: task for task in work.tasks(0) if task.rank == 0}
        self.assertEqual(tasks["micro0/layer0/forward/q_proj"].shape, (8, 16, 16))
        self.assertEqual(tasks["micro0/layer0/forward/k_proj"].shape, (8, 8, 16))
        self.assertEqual(tasks["micro1/layer0/backward/k_proj/dgrad"].shape, (12, 16, 8))
        self.assertEqual(tasks["micro1/layer0/backward/k_proj/wgrad"].shape, (8, 16, 12))
        attention = tasks["micro0/layer0/forward/attention"]
        self.assertEqual(attention.sequence_lengths, (8,))
        self.assertIn("micro0/layer0/recompute/gate_multiply", tasks)
        self.assertNotIn("micro0/layer0/recompute/down_proj", tasks)
        self.assertEqual(tasks["micro0/layer0/gather"].communication_bytes, 1172 * 2)
        self.assertEqual(tasks["micro0/layer0/backward/reduce_scatter"].communication_bytes, 2344 * 4)
        self.assertEqual(tasks["micro0/root/backward_gather"].communication_bytes, 8 * 2)
        self.assertEqual(tasks["optimizer/norm_reduce"].communication_bytes, 14 * 4)
        gather = tasks["micro0/layer0/gather"]
        pack, copy_out = tasks["micro0/layer0/gather/pack"], tasks["micro0/layer0/gather/copy_out"]
        self.assertEqual(pack.shape, (1172, 11))
        self.assertEqual(copy_out.shape, (2344, 11))
        self.assertIn(pack.task_id, gather.depends_on)
        self.assertIn(gather.task_id, copy_out.depends_on)
        self.assertIn(copy_out.task_id, tasks["micro0/layer0/forward/input_norm"].depends_on)
        self.assertEqual(sum(t.kind == "reduce_scatter" for t in tasks.values()), 8)
        self.assertEqual(tasks["optimizer/init_moments"].shape, (1692, 14, 2))

    def test_backward_prefetch_can_overlap_current_unit_without_skipping_readiness(self):
        for checkpoint in (True, False):
            source = small_source()
            source["settings"]["gradient_checkpointing"] = checkpoint
            source["model"]["layers"] = 2
            second = deepcopy(next(u for u in source["model"]["units"] if u["name"] == "model.layers.0"))
            second["name"] = "model.layers.1"
            for tensor in second["tensors"]:
                tensor["name"] = tensor["name"].replace("model.layers.0.", "model.layers.1.")
            source["model"]["units"].append(second)
            tasks = {t.task_id: t for t in FSDP2OperatorWorkload(source).tasks(0) if t.rank == 0}
            prefix = "actor/round0/epoch0/minibatch0/r0/micro0/"

            def ancestors(task_id):
                found, pending = set(), list(tasks[task_id].depends_on)
                while pending:
                    parent = pending.pop()
                    if parent not in found:
                        found.add(parent)
                        pending.extend(tasks[parent].depends_on)
                return found

            for current, following in (("lm_head", "layer1"), ("layer1", "layer0"), ("layer0", "embedding")):
                gather = prefix + current + "/backward_gather"
                next_gather = prefix + following + "/backward_gather"
                current_end = prefix + current + "/backward/" + (
                    "wgrad" if current == "lm_head" else "input_residual_grad_sum")
                self.assertIn(gather + "/copy_out", tasks[next_gather + "/cast"].depends_on)
                self.assertEqual(tasks[next_gather + "/cast"].stream, "all_gather_copy_in")
                self.assertIn(gather, ancestors(current_end))
                self.assertNotIn(next_gather, ancestors(current_end))
                self.assertNotIn(current_end, ancestors(next_gather))
                self.assertIn(current_end, ancestors(next_gather + "/copy_out"))
            # The layer-0 prefetch waits for layer-1 copy-out readiness:
            # its AG and the default stream after head reduction packing/norm.
            self.assertIn(prefix + "final_norm/backward", ancestors(prefix + "layer0/backward_gather/cast"))

    def test_reduce_pack_waits_for_rs_event_but_rs_keeps_prior_accumulation_order(self):
        work = FSDP2OperatorWorkload(small_source())
        rank_tasks = tuple(t for t in work.tasks(0) if t.rank == 0)
        tasks = {t.task_id.split("/r0/")[-1]: t for t in rank_tasks}
        head_rs = tasks["micro1/lm_head/backward/reduce_scatter"]
        head_accumulate = tasks["micro1/lm_head/backward/accumulate"]
        layer_pack = tasks["micro1/layer0/backward/pack"]
        layer_rs = tasks["micro1/layer0/backward/reduce_scatter"]
        self.assertEqual(layer_pack.stream, "default")
        self.assertIn(head_rs.task_id, layer_pack.depends_on)
        self.assertNotIn(head_accumulate.task_id, layer_pack.depends_on)
        self.assertIn(layer_pack.task_id, layer_rs.depends_on)
        self.assertIn(head_accumulate.task_id, layer_rs.depends_on)
        embedding_copy = tasks["micro1/embedding/backward_gather/copy_out"]
        self.assertIn(layer_pack.task_id, embedding_copy.depends_on)
        self.assertIn(embedding_copy.task_id, tasks["micro1/embedding/backward"].depends_on)
        prior_reduce_end = tasks["micro0/root/backward/finalize"].task_id
        next_cast = tasks["micro1/root/gather/cast"].task_id
        self.assertIn(prior_reduce_end, tasks["micro1/root/gather/cast"].depends_on)
        costs = {task.cost_key: 100 for task in rank_tasks if task.kind == "compute"}
        operations = {op.operation_id: op for op in add_fsdp_preparation(
            rank_tasks, work.bind_costs(rank_tasks, costs), CONTROL_PRESETS_NS["preparation"])}
        preparation = next_cast + "/parameter_prepare"
        pending, ancestors = [preparation], set()
        while pending:
            identifier = pending.pop()
            if identifier not in ancestors:
                ancestors.add(identifier)
                pending.extend(operations[identifier].depends_on)
        self.assertNotIn(prior_reduce_end, ancestors)  # Stream wait does not block CPU preparation.


if __name__ == "__main__":
    unittest.main()
