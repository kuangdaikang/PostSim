import importlib.util
from copy import deepcopy
import math
import os
from pathlib import Path
import tempfile
import unittest

from postsim.backends.fsdp2 import VerlFSDP2Source
from postsim.contracts import Command, ExecutionPlan, Operation
from postsim.errors import CoverageMissing
from postsim.models import RoleModels
from postsim.runner import Simulator
from postsim.training import FSDP2OperatorWorkload, FSDP2TrainingModel
from postsim.training_state import FSDP2StorageLayout
from postsim.state import StorageLedger
from postsim.workload import Workload

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parent / "related_work_code/llmservingsim"
BINARY = REPOSITORY / "astra-sim/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware"


def small_source():
    shapes = {"model.embed_tokens": {"weight": (32, 16)}, "lm_head": {"weight": (32, 16)},
              "root": {"model.norm.weight": (16,)},
              "model.layers.0": {"self_attn.q_proj.weight": (16, 16), "self_attn.k_proj.weight": (8, 16),
                                 "self_attn.v_proj.weight": (8, 16), "self_attn.o_proj.weight": (16, 16),
                                 "self_attn.q_norm.weight": (4,), "self_attn.k_norm.weight": (4,),
                                 "mlp.gate_proj.weight": (32, 16), "mlp.up_proj.weight": (32, 16),
                                 "mlp.down_proj.weight": (16, 32), "input_layernorm.weight": (16,),
                                 "post_attention_layernorm.weight": (16,)}}
    units = []
    for name, entries in shapes.items():
        tensors = [{"name": f"{name}.{p}" if name != "root" else p, "shape": shape,
                    "shard_shape": (shape[0] // 2, *shape[1:])} for p, shape in entries.items()]
        count = sum(math.prod(t["shape"]) for t in tensors)
        units.append({"name": name, "parameters": len(tensors), "numel": count, "shard_numel": count // 2,
                      "tensors": tensors})
    ranks = []
    for rank in range(2):
        batches = [{"sample_ids": [f"r{rank}m{micro}"], "tokens": length, "sequence_lengths": [length],
                    "response_tokens": length - 4, "sync_gradients": True} for micro, length in enumerate((8, 12))]
        ranks.append({"rank": rank, "sample_ids": [s for batch in batches for s in batch["sample_ids"]],
                      "micro_batches": batches})
    return {"ranks": 2,
            "model": {"hidden_size": 16, "intermediate_size": 32, "layers": 1, "attention_heads": 4,
                      "kv_heads": 2, "head_dim": 4, "vocab_size": 32, "units": units},
            "settings": {"forward_prefetch": False, "reshard_after_forward": True, "gradient_checkpointing": True,
                         "parameter_offload": False, "optimizer_offload": False,
                         "defer_gradient_sync": False, "temperature": 0.7, "use_kl_loss": True,
                         "logprob_kernel": "flash_cross_entropy"},
            "steps": [{"round_id": 0, "epoch_id": 0, "minibatch_id": 0, "ranks": ranks}]}


class OperatorTests(unittest.TestCase):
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
        self.assertEqual(sum(t.kind == "reduce_scatter" for t in tasks.values()), 8)
        self.assertEqual(tasks["optimizer/init_moments"].shape, (1692, 14, 2))

    def test_root_reshard_matches_backward_gather_and_weight_lifetime(self):
        for reshard in (True, False):
            source = small_source()
            source["settings"]["reshard_after_forward"] = reshard
            tasks = FSDP2OperatorWorkload(source).tasks(0)
            states = FSDP2StorageLayout(source).weight_states(tasks)
            root = {t.task_id.split("/r0/")[-1]: t for t in tasks if t.rank == 0 and t.unit == "root"}
            forward = root["micro0/root/gather"].task_id + ":full"
            last_forward = root["micro0/final_norm"].task_id
            backward_norm = root["micro0/final_norm/backward"].task_id
            self.assertEqual("micro0/root/backward_gather" in root, reshard)
            if reshard:
                backward = root["micro0/root/backward_gather"].task_id + ":full"
                self.assertIn(forward, states[last_forward].released_views)
                self.assertIn(backward, states[backward_norm].released_views)
                self.assertIn(root["micro0/root/backward_gather"].task_id,
                              root["micro0/final_norm/backward"].depends_on)
            else:
                self.assertIsNone(states[last_forward])
                self.assertIn(forward, states[backward_norm].released_views)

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
            prefix = "round0/epoch0/minibatch0/r0/micro0/"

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
                self.assertIn(gather, tasks[next_gather + "/cast"].depends_on)
                self.assertEqual(tasks[next_gather + "/cast"].stream, "all_gather_copy_in")
                self.assertIn(gather, ancestors(current_end))
                self.assertNotIn(next_gather, ancestors(current_end))
                self.assertNotIn(current_end, ancestors(next_gather))
            # The layer-0 prefetch waits for layer-1 copy-out readiness:
            # its AG and the default stream after head reduction packing/norm.
            self.assertIn(prefix + "final_norm/backward", tasks[prefix + "layer0/backward_gather/cast"].depends_on)

    def test_reduce_pack_waits_for_rs_event_but_rs_keeps_prior_accumulation_order(self):
        tasks = {t.task_id.split("/r0/")[-1]: t for t in FSDP2OperatorWorkload(small_source()).tasks(0) if t.rank == 0}
        head_rs = tasks["micro1/lm_head/backward/reduce_scatter"]
        head_accumulate = tasks["micro1/lm_head/backward/accumulate"]
        layer_pack = tasks["micro1/layer0/backward/pack"]
        layer_rs = tasks["micro1/layer0/backward/reduce_scatter"]
        self.assertEqual(layer_pack.stream, "default")
        self.assertIn(head_rs.task_id, layer_pack.depends_on)
        self.assertNotIn(head_accumulate.task_id, layer_pack.depends_on)
        self.assertIn(layer_pack.task_id, layer_rs.depends_on)
        self.assertIn(head_accumulate.task_id, layer_rs.depends_on)
        self.assertIn(layer_pack.task_id, tasks["micro1/embedding/backward"].depends_on)

    def test_deferred_sync_retains_full_gradient_accumulation_work(self):
        source = small_source()
        source["settings"]["defer_gradient_sync"] = True
        for rank in source["steps"][0]["ranks"]:
            rank["micro_batches"][0]["sync_gradients"] = False
        tasks = {task.task_id.split("/r0/")[-1]: task for task in FSDP2OperatorWorkload(source).tasks(0) if task.rank == 0}
        self.assertEqual(sum(t.kind == "reduce_scatter" for t in tasks.values()), 4)
        accumulation = tasks["micro1/layer0/backward/accumulate"]
        self.assertEqual(accumulation.shape, (2344,))
        reduction = tasks["micro1/layer0/backward/reduce_scatter"]
        pack = tasks["micro1/layer0/backward/pack"]
        self.assertIn(accumulation.task_id, pack.depends_on)
        self.assertIn(pack.task_id, reduction.depends_on)

    def test_missing_compute_cost_stops_before_execution(self):
        work = FSDP2OperatorWorkload(small_source())
        with self.assertRaisesRegex(CoverageMissing, "No compute cost"):
            work.operations(0, {})

    @unittest.skipUnless(BINARY.is_file() and importlib.util.find_spec("chakra"), "Requires native ASTRA and Chakra")
    def test_operator_graph_executes_on_two_native_ranks(self):
        from postsim.backends.astra import NativeAstraBackend

        work = FSDP2OperatorWorkload(small_source())
        costs = {task.cost_key: 100 for task in work.tasks(0) if task.kind == "compute"}
        plan = ExecutionPlan(Command("actor", "update", 0, (), 0), work.operations(0, costs), (), (), (),
                             "synthetic_operator_costs")
        with tempfile.TemporaryDirectory() as directory:
            backend = NativeAstraBackend(REPOSITORY, Path(directory) / "backend", ranks=2)
            try:
                completion = backend.execute(plan)
                self.assertEqual({rank for rank, _ in completion.per_rank}, {0, 1})
                self.assertGreater(completion.end_ns, completion.start_ns)
            finally:
                backend.close()


class StorageLayoutTests(unittest.TestCase):
    def test_tensor_shards_and_shared_gradient_storage(self):
        layout = FSDP2StorageLayout(small_source())
        storage = StorageLedger({"gpu:0": 100000, "gpu:1": 100000})
        for allocation in layout.parameter_allocations():
            storage.allocate(allocation["id"], allocation["device"], allocation["bytes"])
            for view in allocation["views"]:
                storage.bind(view, allocation["id"])
        self.assertEqual(storage.used("gpu:0"), 1692 * 4)
        memory, bindings = layout.optimizer_reservation(0, "first_step")
        admission = storage.admit("init_moments", memory, (), (), bindings)
        self.assertFalse(set(layout.optimizer_views(0)).intersection(storage.views))
        storage.finish(admission, completed=True)
        self.assertEqual(storage.used("gpu:0"), 1692 * 12)
        memory, bindings = layout.gradient_reservation(0, "model.layers.0", "backward")
        admission = storage.admit("reduce_scatter", memory, (), (), bindings)
        storage.finish(admission, completed=True)
        views = layout.gradient_views(0, "model.layers.0")
        self.assertEqual(len(views), 11)
        self.assertEqual(len({storage.views[v] for v in views}), 1)
        self.assertEqual(storage.used("gpu:0"), 1692 * 12 + 1172 * 4)
        layout.zero_grad(storage, 0)
        self.assertEqual(storage.used("gpu:0"), 1692 * 12)
        self.assertTrue(set(layout.optimizer_views(0)) <= storage.views.keys())


@unittest.skipUnless(BINARY.is_file() and importlib.util.find_spec("chakra"), "Requires native ASTRA and Chakra")
class TrainingRoleTests(unittest.TestCase):
    def run_training(self, capacity, lengths=(8, 12)):
        from postsim.backends.astra import NativeAstraBackend

        source = small_source()
        for rank in source["steps"][0]["ranks"]:
            for batch, length in zip(rank["micro_batches"], lengths):
                batch.update(tokens=length, sequence_lengths=[length], response_tokens=length - 4)
        second = deepcopy(source["steps"][0])
        second["minibatch_id"] = 1
        source["steps"].append(second)
        work = FSDP2OperatorWorkload(source)
        costs = {task.cost_key: 100 for i in range(2) for task in work.tasks(i) if task.kind == "compute"}
        training = FSDP2TrainingModel(work, costs, "synthetic_operator_costs")
        samples = [{"sample_id": f"r{rank}m{micro}", "group_id": f"g{rank}", "prompt_tokens": 4,
                    "output_tokens": length - 4, "reward": micro}
                   for rank in range(2) for micro, length in enumerate(lengths)]
        ids = [s["sample_id"] for s in samples]
        workload = Workload([{"samples": samples, "training": {"epochs": [[ids, ids]]}}])

        class AuxiliaryRoles:
            def prepare(self, command, outcomes, samples):
                return (ExecutionPlan(command, tuple(Operation(f"{command.command_id}:r{rank}", "compute", rank,
                                                               10 * (rank + 1)) for rank in range(2)),
                                      (), (), (), "synthetic_auxiliary_roles"),)

        auxiliary = AuxiliaryRoles()
        models = RoleModels({"generate": auxiliary, "score": auxiliary, "update": training, "publish": auxiliary})
        config = {"scope": "Native two-rank FSDP2 node-state test with synthetic costs and auxiliary roles",
                  "storage": {"capacities": {"gpu:0": capacity, "gpu:1": 100000},
                              "allocations": training.layout.parameter_allocations()},
                  "limitations": ["Synthetic timings; major tensor envelopes exclude allocator and CUDA library scratch"]}
        with tempfile.TemporaryDirectory() as directory:
            backend = NativeAstraBackend(REPOSITORY, Path(directory) / "backend", ranks=2)
            simulator = Simulator(config, backend, workload, models)
            summary = simulator.run(Path(directory))
        return summary, simulator.events, simulator.storage, training.layout

    def test_two_minibatches_commit_at_nodes_and_clear_only_gradients(self):
        summary, events, storage, layout = self.run_training(100000)
        self.assertEqual(summary["status"], "completed", summary["diagnosis"])
        self.assertEqual(summary["versions"]["published_version"], 2)
        self.assertEqual([e["training_version"] for e in events if e["event"] == "optimizer_completed"], [1, 2])
        update_fragments = [e for e in events if e["event"] == "fragment_completed"
                            and e["command"]["role"] == "update"]
        self.assertEqual(len(update_fragments), 1)
        initializations = [e for e in events if e["event"] == "node_start"
                           and e["operation_id"].endswith("optimizer/init_moments")]
        self.assertEqual(len(initializations), 2)
        for rank in range(2):
            self.assertEqual(storage.used(f"gpu:{rank}"), 1692 * 12)
            self.assertGreater(storage.peak_bytes[f"gpu:{rank}"], 1692 * 16 + 1172 * 4)
            self.assertTrue(set(layout.optimizer_views(rank)) <= storage.views.keys())
            self.assertFalse(any(v in storage.views for unit in layout.units for v in layout.gradient_views(rank, unit)))
            self.assertFalse(any(name.endswith((":hidden", ":logits", ":layer_workspace", ":saved_activations",
                                                ":backward_workspace", ":full", ":bf16", ":packed"))
                                 for name in storage.views))
        self.assertTrue(all(not a.readers and not a.writer for a in storage.allocations.values()))

    def test_second_minibatch_capacity_failure_preserves_first_update(self):
        summary, _, storage, layout = self.run_training(42000)
        self.assertEqual(summary["status"], "capacity_exceeded", summary["diagnosis"])
        self.assertEqual(summary["versions"]["training_version"], 1)
        self.assertEqual(summary["versions"]["published_version"], 0)
        self.assertEqual(len(summary["versions"]["updates"]), 1)
        self.assertTrue(set(layout.optimizer_views(0)) <= storage.views.keys())
        self.assertTrue(all(not a.readers and not a.writer for a in storage.allocations.values()))

    def test_longer_microbatch_hits_major_tensor_budget_before_optimizer(self):
        summary, _, storage, _ = self.run_training(100000, lengths=(256, 256))
        self.assertEqual(summary["status"], "capacity_exceeded", summary["diagnosis"])
        self.assertEqual(summary["versions"]["training_version"], 0)
        self.assertTrue(all(not a.readers and not a.writer for a in storage.allocations.values()))


@unittest.skipUnless(os.getenv("POSTSIM_VERL_PYTHON"), "Set POSTSIM_VERL_PYTHON for actual verl CPU batching")
class VerlSourceTests(unittest.TestCase):
    def test_dynamic_budget_and_dp_count_use_actual_verl(self):
        import yaml

        config_path = ROOT.parent / ".artifacts/experiments/verl_residency/optimizer_resident_prepared/resolved_config.yaml"
        config = yaml.safe_load(config_path.read_text())
        actor = config["actor_rollout_ref"]["actor"]
        actor.update(use_dynamic_bsz=True, ppo_max_token_len_per_gpu=160, ppo_micro_batch_size_per_gpu=None)
        config["actor_rollout_ref"]["rollout"].update(log_prob_use_dynamic_bsz=True,
            log_prob_max_token_len_per_gpu=160, log_prob_micro_batch_size_per_gpu=None)
        config["actor_rollout_ref"]["ref"].update(log_prob_use_dynamic_bsz=True,
            log_prob_max_token_len_per_gpu=320, log_prob_micro_batch_size_per_gpu=None)
        samples = [{"sample_id": str(i), "group_id": str(i // 2), "prompt_tokens": 5,
                    "output_tokens": 95 if i < 6 else 5, "reward": i % 2} for i in range(12)]
        workload = Workload([{"samples": samples, "training": {"epochs": [[[str(i) for i in range(12)]]]}}])
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "config.yaml").write_text(yaml.safe_dump(config))
            source = VerlFSDP2Source(ROOT.parent / "related_work_code/verl", Path(os.environ["POSTSIM_VERL_PYTHON"]))
            result = source.generate(workload, directory / "config.yaml", ROOT.parent / ".artifacts/models/Qwen3-8B",
                                     2, directory / "output")
        self.assertEqual(result["model"]["parameters"], 8190735360)
        self.assertEqual(len(result["model"]["units"]), 39)
        self.assertEqual(len(result["model"]["parameter_order"]), 399)
        self.assertEqual(result["model"]["parameter_order"][-2:], ["model.norm.weight", "lm_head.weight"])
        self.assertEqual(result["publication"], {"backend": "naive", "bucket_bytes": 2 << 30,
                         "free_cache_engine": True, "tensor_parallel_size": 2,
                         "dtype": "bfloat16", "layered_summon": False})
        from postsim.publication import Qwen3TPWeightLayout
        self.assertEqual(Qwen3TPWeightLayout(result, 2).weight_bytes, 8191043584)
        layout = FSDP2StorageLayout(result)
        parameters = [item for item in layout.parameter_allocations() if item["device"] == "gpu:0"]
        self.assertEqual(len(parameters), 399)
        self.assertEqual(sum(item["bytes"] for item in parameters), 16381470720)
        memory, _ = layout.optimizer_reservation(0, "init")
        self.assertEqual(sum(size for _, _, size in memory), 32762941440)
        for rank in result["steps"][0]["ranks"]:
            self.assertEqual(len(rank["micro_batches"]), 6)  # ceil(600/160)=4 cannot pack six indivisible 100s.
            self.assertTrue(all(batch["tokens"] <= 160 for batch in rank["micro_batches"]))
            self.assertEqual(sorted(s for batch in rank["micro_batches"] for s in batch["sample_ids"]),
                             sorted(rank["sample_ids"]))
        self.assertEqual([f["role"] for f in result["forwards"]], ["old_log_prob", "reference"])
        for forward, budget in zip(result["forwards"], (160, 320)):
            counts = [len(rank["micro_batches"]) for rank in forward["ranks"]]
            self.assertEqual(counts[0], counts[1])
            for rank in forward["ranks"]:
                # V1 dispatch uses the helper's original-index order inside
                # each DP partition, without an extra length/zigzag reorder.
                self.assertEqual(rank["sample_ids"], sorted(rank["sample_ids"], key=int))
                self.assertTrue(all(batch["tokens"] <= budget for batch in rank["micro_batches"]))
                self.assertEqual(sum(b["tokens"] for b in rank["micro_batches"]), 330)


if __name__ == "__main__":
    unittest.main()
