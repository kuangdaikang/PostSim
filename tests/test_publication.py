from collections import defaultdict
from copy import deepcopy
import csv
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

from postsim.backends.astra import NativeAstraBackend
from postsim.backends.simai import SimAISimulation
from postsim.backends.simai_dag import SimAIDagBackend
from postsim.backends.synchronous import SynchronousBackends
from postsim.buffer_pool import StageBufferPool
from postsim.contracts import Command, ExecutionPlan, Operation
from postsim.errors import CoverageMissing
from postsim.models import RoleModels
from postsim.policy import FSDP2ForwardModel, GRPOControllerRoles
from postsim.publication import FSDP2PublicationModel, Qwen3TPWeightLayout, RolloutResidency, RolloutSleepModel, TransitionCosts
from postsim.runner import Simulator
from postsim.training import FSDP2OperatorWorkload, FSDP2TrainingModel
from postsim.workload import Workload
from test_policy import add_forwards
from test_simai_simulation import inputs, BINARY, SERVING, ASTRA
from test_training import small_source
from test_buffer_pool import costs as buffer_costs


def publication_source():
    source = small_source()
    tensors = {t["name"]: t for u in source["model"]["units"] for t in u["tensors"]}
    source["model"]["parameter_order"] = ["model.embed_tokens.weight", *[
        name for name in tensors if name.startswith("model.layers.")], "model.norm.weight", "lm_head.weight"]
    source["publication"] = {"backend": "naive", "bucket_bytes": 128,
                             "free_cache_engine": True, "tensor_parallel_size": 2,
                             "dtype": "bfloat16", "layered_summon": False}
    return source


class PublicationLayoutTests(unittest.TestCase):
    def test_partial_transition_profile_is_not_silently_zero_filled(self):
        with self.assertRaisesRegex(CoverageMissing, "actor_cache_release"):
            TransitionCosts({"sleep": 100}, "incomplete measurement")

    def test_tp_replication_padding_matching_and_missing_costs(self):
        source = publication_source()
        layout = Qwen3TPWeightLayout(source, 2)
        # Norms replicate; the 32-token test vocabulary pads to 64 in vLLM.
        self.assertEqual(layout.target_numel["model.norm.weight"], 16)
        self.assertEqual(layout.target_numel["model.layers.0.self_attn.k_proj.weight"], 64)
        self.assertEqual(layout.storage_numel["model.embed_tokens.weight"], 512)
        self.assertEqual(layout.weight_bytes, 4464)
        residency = RolloutResidency((0, 1), layout.weight_bytes, 20000)
        with self.assertRaisesRegex(ValueError, "same model"):
            FSDP2PublicationModel(source, {}, "test", residency=RolloutResidency((0, 1), 1, 20000))
        publication = FSDP2PublicationModel(source, {}, "test", residency=residency)
        with self.assertRaises(CoverageMissing):
            publication.prepare(Command("publish", "publish", 0, (), 1), (), {})


@unittest.skipUnless(BINARY.is_file() and ASTRA.is_file() and importlib.util.find_spec("chakra"),
                     "Requires native SimAI and serving ASTRA")
class PublicationNativeTests(unittest.TestCase):
    def test_two_round_grpo_publication_and_kv_capacity_failure(self):
        source = publication_source()
        second = deepcopy(source["steps"][0])
        second["round_id"] = 1
        source["steps"].append(second)
        add_forwards(source)
        work = FSDP2OperatorWorkload(source)
        samples = [{"sample_id": f"r{rank}m{micro}", "group_id": f"g{rank}", "prompt_tokens": 4,
                    "output_tokens": length - 4, "reward": micro}
                   for rank in range(2) for micro, length in enumerate((8, 12))]
        entry = {"samples": samples, "training": {"epochs": [[[s["sample_id"] for s in samples]]]}}
        # All compute times are explicitly synthetic; native communication and state rules are under test.
        costs = defaultdict(lambda: 100)
        transitions = TransitionCosts(dict(sleep=11000, actor_cache_release=17000,
                                           wake_weights=13000, wake_kv=19000), "synthetic host barriers")
        for capacity, status, completed in ((100000, "completed", 2), (57000, "capacity_exceeded", 0)):
            with self.subTest(capacity=capacity), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary)
                inputs(output, ranks=2)
                residency = RolloutResidency((0, 1), Qwen3TPWeightLayout(source, 2).weight_bytes, 40000)
                actor = FSDP2TrainingModel(work, costs, "uniform synthetic compute cost")
                old = FSDP2ForwardModel(work, costs, "uniform synthetic compute cost", role="old_log_prob")
                ref = FSDP2ForwardModel(work, costs, "uniform synthetic compute cost", role="reference")
                publication = FSDP2PublicationModel(source, costs, "uniform synthetic compute cost", residency=residency,
                                                    transition_costs=transitions)
                native = SimAIDagBackend(SimAISimulation(BINARY), output / "topology.txt",
                                        output / "network.conf", output / "training")
                backend = SynchronousBackends(NativeAstraBackend(SERVING, output / "backend", ranks=2),
                                               training_backend=native)

                class GenerationFixture:
                    def prepare(self, command, outcomes, samples):
                        views = (*residency.weight_views, *residency.kv_views)
                        operations = tuple(Operation(f"{command.command_id}:r{r}", "compute", r, 1000) for r in (0, 1))
                        return (ExecutionPlan(command, operations, (), views, (), "synthetic generation time"),)

                config = {"scope": "Native two-rank publication/state validation; synthetic compute/generation costs",
                          "workflow": {"policy_forwards": True, "reference": True, "rollout_sleep": True},
                          "storage": {"capacities": {"gpu:0": capacity, "gpu:1": 100000, "cpu:0": 100000},
                                      "allocations": [*actor.layout.parameter_allocations(), *ref.parameter_allocations(),
                                                      *residency.initial_allocations()]},
                          "limitations": ["Small shapes, synthetic GPU costs and generation; not Qwen3/H200 accuracy"]}
                models = RoleModels({"generate": GenerationFixture(), "sleep": RolloutSleepModel(residency, transitions),
                    "old_log_prob": old, "reference": ref, "update": actor, "publish": publication})
                controller = GRPOControllerRoles(backend)
                simulator = Simulator(config, backend, Workload([entry, entry]), models,
                    role_executors={"score": controller, "advantage": controller},
                    buffer_pool=StageBufferPool(buffer_costs()))
                summary = simulator.run(output)
                self.assertEqual(summary["status"], status, summary["diagnosis"])
                self.assertEqual(summary["completed_rounds"], completed)
                self.assertEqual(summary["versions"]["training_version"], 2 if completed else 1)
                self.assertEqual(summary["versions"]["published_version"], completed)
                self.assertTrue(all(not a.readers and not a.writer for a in simulator.storage.allocations.values()))
                if not completed:
                    self.assertIn("40000 additional bytes", summary["diagnosis"])
                    self.assertEqual(len(summary["versions"]["updates"]), 1)
                    continue
                self.assertEqual(len(native.runs), 10)  # Sleep, two forwards, update and publication per round.
                self.assertEqual(len(summary["buffer_pool"]["records"]), 8)
                self.assertTrue(all(r["status"] == "completed" for r in summary["buffer_pool"]["records"]))
                self.assertEqual(backend.now_ns, native.now_ns + backend.event_backend.now_ns)
                for rank in (0, 1):
                    self.assertEqual(simulator.storage.used(f"gpu:{rank}"), 1692 * 12 + 4464 + 40000)
                self.assertFalse(any(":full" in view or ":bucket" in view for view in simulator.storage.views))
                events = simulator.events
                for round_id in (0, 1):
                    prefix = f"round{round_id}.publish/"
                    loads = [e["time_ns"] for e in events if e["event"] == "node_complete"
                             and e["operation_id"].startswith(prefix) and "/load" in e["operation_id"]]
                    wake = [e["time_ns"] for e in events if e["event"] == "node_start"
                            and e["operation_id"].startswith(prefix) and e["operation_id"].endswith("wake_kv")]
                    self.assertGreaterEqual(min(wake), max(loads))
                with (output / "training/run_0004/ncclFlowModel_detailed_flows.csv").open() as stream:
                    flows = list(csv.DictReader(stream))
                for rank in (0, 1):
                    gathered = sum(int(f["flow_size"]) for f in flows if f["op"] == "2" and int(f["src"]) == rank)
                    self.assertEqual(gathered, sum(math.prod(t["shard_shape"]) * 4 for t in publication.tp.tensors.values()))
                sleep = [e for e in events if e["event"] == "completed" and e["command"]["role"] == "sleep"]
                self.assertTrue(all(e["completion"]["end_ns"] - e["completion"]["start_ns"] == 11000 for e in sleep))
                for event in sleep:
                    prefix = event["command"]["command_id"]
                    nodes = [e for e in events if e["event"] == "node_complete"
                             and e["operation_id"].startswith(prefix + ":")]
                    self.assertTrue(all(e["time_ns"] == event["completion"]["end_ns"] for e in nodes))


if __name__ == "__main__":
    unittest.main()
