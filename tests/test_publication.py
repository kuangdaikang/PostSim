from collections import defaultdict
from copy import deepcopy
import csv
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

from postsim.backends.astra import NativeAstraBackend
from postsim.backends.simai import SimAISimulation
from postsim.backends.simai_dag import SimAIDagBackend
from postsim.backends.synchronous import SynchronousBackends
from postsim.contracts import Command, ExecutionPlan, Operation
from postsim.errors import CoverageMissing
from postsim.models import RoleModels
from postsim.policy import FSDP2ForwardModel, SyncControllerRoles
from postsim.publication import FSDP2PublicationModel, Qwen3TPWeightLayout, RolloutResidency, RolloutSleepModel, TransitionCosts
from postsim.runner import Simulator
from postsim.training import FSDP2OperatorWorkload, FSDP2TrainingModel
from postsim.workload import Workload
from fixtures import ASTRA, BINARY, ROOT, SERVING, add_forwards, inputs, publication_source


class WorkloadInputTests(unittest.TestCase):
    def test_fixed_workload_rejects_functional_results_and_retry_inputs(self):
        entry = {"samples": [dict(sample_id=f"s{i}", group_id="g", prompt_tokens=4, output_tokens=8)
                             for i in range(2)],
                 "training": {"epochs": [[["s0", "s1"]]]}}
        self.assertEqual(len(Workload([entry]).rounds[0].samples), 2)
        for field in ("reward", "attempt"):
            with self.subTest(field=field):
                invalid = deepcopy(entry)
                invalid["samples"][0][field] = 0
                with self.assertRaisesRegex(ValueError, "Invalid sample fields"):
                    Workload([invalid])


class PublicationManagementTests(unittest.TestCase):
    def test_frozen_visual_parameters_keep_full_export_and_native_tp_loading(self):
        source = publication_source()
        source["model"]["vision_config"] = {"num_heads": 4}
        tensors = [
            ("patch_embed.proj.weight", [16, 3, 2, 2, 2], 16*3*2*2*2),
            ("patch_embed.proj.bias", [16], 16),
            ("pos_embed.weight", [64, 16], 64*16),
            ("blocks.0.attn.qkv.weight", [48, 16], 24*16),
            ("blocks.0.attn.qkv.bias", [48], 24),
            ("blocks.0.attn.proj.weight", [16, 16], 16*8),
            ("blocks.0.attn.proj.bias", [16], 16),
            ("blocks.0.norm1.weight", [16], 16),
            ("blocks.0.norm2.bias", [16], 16),
            ("blocks.0.mlp.linear_fc1.weight", [32, 16], 16*16),
            ("blocks.0.mlp.linear_fc1.bias", [32], 16),
            ("blocks.0.mlp.linear_fc2.weight", [16, 32], 16*16),
            ("blocks.0.mlp.linear_fc2.bias", [16], 16),
            ("merger.norm.weight", [16], 16),
            ("merger.linear_fc1.weight", [64, 64], 32*64),
            ("merger.linear_fc2.weight", [8, 64], 8*32),
            ("deepstack_merger_list.0.norm.bias", [64], 64),
            ("deepstack_merger_list.0.linear_fc1.bias", [64], 32),
            ("deepstack_merger_list.0.linear_fc2.bias", [8], 8),
        ]
        original = Qwen3TPWeightLayout(source, 2).weight_bytes
        visual = []
        for name, shape, _ in tensors:
            visual.append(dict(name="model.visual."+name, shape=shape,
                shard_shape=[shape[0]//2, *shape[1:]], trainable=False))
        source["model"]["units"].append({"name":"visual", "tensors":visual})
        source["model"]["parameter_order"].extend(t["name"] for t in visual)
        layout = Qwen3TPWeightLayout(source, 2)
        self.assertEqual(layout.order, tuple(source["model"]["parameter_order"]))
        self.assertEqual(layout.weight_bytes, original + sum(count for _, _, count in tensors)*2)
        for name, _, count in tensors:
            self.assertEqual(layout.target_numel["model.visual."+name], count)

    def test_dp_replica_leaders_publish_without_extra_network_copies(self):
        source = publication_source()
        source["publication"]["tensor_parallel_size"] = 1
        weights = Qwen3TPWeightLayout(source, 1).weight_bytes
        residency = RolloutResidency((0, 1), weights, 40000)
        model = FSDP2PublicationModel(source, defaultdict(lambda: 100), "synthetic", residency=residency)
        plan, = model.prepare(Command("publish", "publish", 0, (), 1), (), {})
        leaders = [node.rank for node in plan.operations if node.operation_id.endswith("/start_receiver_rpc")]
        self.assertEqual(leaders, [0, 1])
        self.assertEqual([item["bytes"] for item in residency.initial_allocations()
                          if "rollout_weights" in item["id"]], [weights, weights])
        for rank in (0, 1):
            gathers = [op for op in plan.operations if op.rank == rank and op.kind == "all_gather"]
            expected = [math.prod(model.tp.tensors[name]["shard_shape"]) * 4 for name in model.tp.order]
            self.assertEqual([op.communication_bytes for op in gathers], expected)

    def test_management_is_local_to_buffer_and_ipc_transactions(self):
        source = publication_source()
        residency = RolloutResidency((0, 1), Qwen3TPWeightLayout(source, 2).weight_bytes, 40000)
        durations = {name: (index + 1) * 1000 for index, name in enumerate(TransitionCosts.phases)}
        model = FSDP2PublicationModel(source, defaultdict(lambda: 100), "synthetic", residency=residency,
                                     transition_costs=TransitionCosts(durations), operator_submit_ns=37)
        plan, = model.prepare(Command("publish", "publish", 0, (), 1), (), {})
        for rank in (0, 1):
            prefix = f"publish/r{rank}/"
            nodes = {node.operation_id.removeprefix(prefix): node for node in plan.operations if node.rank == rank}
            allocate = nodes["allocate_bucket"]
            self.assertEqual((allocate.kind, allocate.duration_ns),
                             ("host", durations["publication_bucket_prepare"]))
            self.assertEqual(allocate.depends_on, (prefix + ("start_receiver_rpc" if rank == 0 else "wake_weights"),))
            loads = [node for name, node in nodes.items() if name.startswith("load")]
            for index, load in enumerate(loads):
                dispatch = nodes[f"ipc_dispatch{index}"]
                self.assertEqual((dispatch.kind, dispatch.duration_ns),
                                 ("host", durations["publication_ipc_dispatch"]))
                receiver = nodes[f"receiver_prepare{index}"]
                self.assertEqual(receiver.depends_on, (dispatch.operation_id,))
                self.assertEqual(load.depends_on, (dispatch.operation_id, receiver.operation_id))
                self.assertTrue(all(parent.startswith(prefix) for parent in dispatch.depends_on))
            cleanup = nodes["release_bucket"]
            self.assertEqual((cleanup.kind, cleanup.duration_ns),
                             ("host", durations["publication_cleanup"]))
            final = nodes["final_empty_dispatch"]
            self.assertEqual(final.depends_on, (loads[-1].operation_id,))
            self.assertEqual(final.duration_ns, durations["publication_ipc_dispatch"])
            self.assertEqual(cleanup.depends_on, (final.operation_id,))
            self.assertEqual(nodes["barrier"].depends_on,
                             (prefix + "set_global_steps_rpc",) if rank == 0 else (cleanup.operation_id,))
            self.assertIn(prefix + "barrier", nodes["wake_kv"].depends_on)
            # Within one bucket CPU submission can advance while the previous
            # GPU copy is unfinished; a direct IPC ACK does block advancement.
            self.assertEqual(nodes["gather_submit6"].depends_on, (prefix + "pack_submit5",))
            self.assertEqual(nodes["gather_submit1"].depends_on, (prefix + "load0",))
            self.assertTrue(any(prefix + "gather7" in node.depends_on for name, node in nodes.items()
                                if name.startswith("ipc_dispatch")))
            parameters = len(model.tp.order)
            packed = sum(math.prod(t["shape"]) * 4 <= model.bucket_bytes for t in model.tp.tensors.values())
            self.assertEqual(sum(node.duration_ns for name, node in nodes.items()
                                 if name.startswith(("gather_submit", "pack_submit", "receiver_prepare"))),
                             (2 * parameters + packed) * 37)
            self.assertEqual(sum(name.endswith("_rpc") for name in nodes), 3 if rank == 0 else 0)
        self.assertTrue(all(duration == 0 for duration in TransitionCosts().durations.values()))
        del durations["publication_cleanup"]
        with self.assertRaises(CoverageMissing):
            TransitionCosts(durations)


@unittest.skipUnless(BINARY.is_file() and ASTRA.is_file() and importlib.util.find_spec("chakra"),
                     "Requires native SimAI and serving ASTRA")
class PublicationNativeTests(unittest.TestCase):
    def test_two_round_grpo_publication_and_kv_capacity_failure(self):
        control = json.loads((ROOT / "profiles/control/presets.json").read_text())["duration_ns"]
        source = publication_source()
        second = deepcopy(source["steps"][0])
        second["round_id"] = 1
        source["steps"].append(second)
        add_forwards(source)
        work = FSDP2OperatorWorkload(source)
        samples = [{"sample_id": f"r{rank}m{micro}", "group_id": f"g{rank}", "prompt_tokens": 4,
                    "output_tokens": length - 4}
                   for rank in range(2) for micro, length in enumerate((8, 12))]
        entry = {"samples": samples, "training": {"epochs": [[[s["sample_id"] for s in samples]]]}}
        # All compute times are explicitly synthetic; native communication and state rules are under test.
        costs = defaultdict(lambda: 100)
        transitions = TransitionCosts(dict(sleep=11000, actor_cache_release=17000,
                                           wake_weights=13000, wake_kv=19000,
                                           publication_bucket_prepare=23000, publication_ipc_dispatch=7000,
                                           publication_cleanup=5000), "synthetic host barriers")
        for capacity, status, completed in ((100000, "completed", 2), (57000, "capacity_exceeded", 0)):
            with self.subTest(capacity=capacity), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary)
                inputs(output, ranks=2)
                residency = RolloutResidency((0, 1), Qwen3TPWeightLayout(source, 2).weight_bytes, 40000,
                                             static_buffer_bytes=256)
                preparation = control["preparation"]
                actor = FSDP2TrainingModel(work, costs, "uniform synthetic compute cost",
                                          preparation_delays_ns=preparation)
                old = FSDP2ForwardModel(work, costs, "uniform synthetic compute cost", role="old_log_prob",
                                       preparation_delays_ns=preparation)
                ref = FSDP2ForwardModel(work, costs, "uniform synthetic compute cost", role="reference",
                                       preparation_delays_ns=preparation)
                publication = FSDP2PublicationModel(source, costs, "uniform synthetic compute cost", residency=residency,
                                                    transition_costs=transitions, operator_submit_ns=350)
                native = SimAIDagBackend(SimAISimulation(BINARY), output / "topology.txt",
                                        output / "network.conf", output / "training")
                backend = SynchronousBackends(NativeAstraBackend(SERVING, output / "backend", ranks=2),
                                               training_backend=native)

                class GenerationFixture:
                    def prepare(self, command, outcomes, samples):
                        views = (*residency.weight_views, *residency.kv_views, *residency.static_views)
                        operations = tuple(Operation(f"{command.command_id}:r{r}", "compute", r, 1000) for r in (0, 1))
                        return (ExecutionPlan(command, operations, (), views, (), "synthetic generation time"),)

                config = {"scope": "Native two-rank publication/state validation; synthetic compute/generation costs",
                          "workflow": {"algorithm": "grpo", "reference": True, "rollout_sleep": True},
                          "storage": {"capacities": {"gpu:0": capacity, "gpu:1": 100000, "cpu:0": 100000},
                                      "allocations": [*actor.layout.parameter_allocations(), *ref.parameter_allocations(),
                                                      *residency.initial_allocations()]},
                          "limitations": ["Small shapes, synthetic GPU costs and generation; not Qwen3/H200 accuracy"]}
                models = RoleModels({"generate": GenerationFixture(), "sleep": RolloutSleepModel(residency, transitions),
                    "old_log_prob": old, "reference": ref, "update": actor, "publish": publication})
                controller = SyncControllerRoles(backend, control["advantage"], score_ns=control["rule_score"], algorithm="grpo",
                    cpu_memory_bandwidth_bytes_per_s=100e9, submission_ns=control["preparation"]["operator_submit"])
                simulator = Simulator(config, backend, Workload([entry, entry]), models,
                    role_executors={"score": controller, "advantage": controller})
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
                self.assertEqual(backend.now_ns, native.now_ns + backend.event_backend.now_ns
                                 + 2 * (control["rule_score"] + control["advantage"]))
                for rank in (0, 1):
                    self.assertEqual(simulator.storage.used(f"gpu:{rank}"), 1692 * 12 + 4464 + 40000 + 256)
                    static = simulator.storage.allocations[simulator.storage.views[f"rollout_static:r{rank}"]]
                    self.assertEqual(static.size_bytes, 256)
                    self.assertTrue(simulator.storage.views[f"rollout_static:r{rank}"].startswith("round1.publish/"))
                self.assertFalse(any(":full" in view or ":bucket" in view for view in simulator.storage.views))
                events = simulator.events
                self.assertNotIn('"reward":', json.dumps(events))
                self.assertNotIn('"attempt":', json.dumps(events))
                scored = [event for event in events if event.get("scored_sample_ids")]
                self.assertEqual(len(scored), 2)
                self.assertTrue(all(event["scored_sample_ids"] == [s["sample_id"] for s in samples]
                                    for event in scored))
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
                for rank in (0, 1):
                    plan, = RolloutSleepModel(residency).prepare(Command("sleep", "sleep", 0, (), 0), (), {})
                    self.assertIn(f"rollout_static:r{rank}", plan.operations[rank].state.released_views)


if __name__ == "__main__":
    unittest.main()
