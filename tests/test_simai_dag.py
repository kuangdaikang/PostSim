from copy import deepcopy
import csv
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from postsim.backends.astra import NativeAstraBackend
from postsim.backends.llmservingsim import LLMServingSimGeneration
from postsim.backends.simai import SimAISimulation
from postsim.backends.simai_dag import SimAIDagBackend
from postsim.backends.synchronous import SynchronousBackends
from postsim.contracts import Command, ExecutionPlan, NodeState, Operation
from postsim.costs import OperatorCostTable
from postsim.errors import Unsupported
from postsim.models import RoleModels
from postsim.policy import FSDP2ForwardModel, GRPOControllerRoles
from postsim.publication import RolloutResidency, RolloutSleepModel
from postsim.runner import Simulator
from postsim.training import FSDP2OperatorWorkload, FSDP2TrainingModel
from postsim.workload import Workload
from test_simai_simulation import inputs, BINARY, SERVING, ASTRA, ROOT
from test_training import small_source
from test_policy import add_forwards


def training_model(source):
    work = FSDP2OperatorWorkload(source)
    costs = {task.cost_key: 100 for i in range(len(source["steps"]))
             for task in work.tasks(i) if task.kind == "compute"}
    return FSDP2TrainingModel(work, costs, "explicit synthetic operator costs; no GPU calibration")


@unittest.skipUnless(BINARY.is_file(), "Build the native SimAI/ns-3 DAG frontend first")
class SimAIDagTests(unittest.TestCase):
    def test_host_delay_above_signed_32bit_nanoseconds(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs(output, ranks=2)
            backend = SimAIDagBackend(SimAISimulation(BINARY), output / "topology.txt",
                                     output / "network.conf", output / "backend")
            operations = []
            delays = (2392049399, 2382352262)
            for rank, delay in enumerate(delays):
                operations.extend((
                    Operation(f"r{rank}/host", "host", rank, delay, state=NodeState()),
                    Operation(f"r{rank}/gpu", "compute", rank, 1000,
                              (f"r{rank}/host",), state=NodeState())))
            plan = ExecutionPlan(Command("long_prepare", "update", 1, (), 1),
                                 tuple(operations), (), (), (), "synthetic duration regression")
            events = []
            completion = backend.execute(plan, on_operation=events.append)
            times = {(e.operation_id, e.phase): e.time_ns for e in events}
            for rank, delay in enumerate(delays):
                self.assertEqual(times[f"r{rank}/host", "complete"], delay)
                self.assertEqual(times[f"r{rank}/gpu", "start"], delay)
                self.assertEqual(times[f"r{rank}/gpu", "complete"], delay + 1000)
            self.assertEqual(completion.end_ns, max(delays) + 1000)

    def test_host_delay_preserves_dependencies_without_occupying_gpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs(output, ranks=2)
            backend = SimAIDagBackend(SimAISimulation(BINARY), output / "topology.txt",
                                     output / "network.conf", output / "backend")
            operations = []
            for rank in range(2):
                prefix = f"r{rank}"
                operations.extend((
                    Operation(prefix + "/host", "host", rank, 100000, state=NodeState()),
                    Operation(prefix + "/gpu", "compute", rank, 20000, state=NodeState()),
                    Operation(prefix + "/join", "all_reduce", rank, 0,
                              (prefix + "/host", prefix + "/gpu"), communication_bytes=8, state=NodeState())))
            events = []
            plan = ExecutionPlan(Command("transition", "publish", 0, (), 1), tuple(operations), (), (), (), "synthetic")
            completion = backend.execute(plan, on_operation=events.append)
            times = {(e.operation_id, e.phase): e.time_ns for e in events}
            for rank in range(2):
                self.assertEqual(times[f"r{rank}/gpu", "start"], times[f"r{rank}/host", "start"])
                self.assertLess(times[f"r{rank}/gpu", "complete"], times[f"r{rank}/host", "complete"])
                self.assertEqual(times[f"r{rank}/join", "start"], times[f"r{rank}/host", "complete"])
            self.assertGreater(completion.end_ns, 100000)

    def test_native_send_latency_table_ns_and_override_us(self):
        for override in (None, "123"):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ):
                os.environ.pop("AS_SEND_LAT", None)
                if override is not None:
                    os.environ["AS_SEND_LAT"] = override
                output = Path(temporary)
                inputs(output, ranks=2)
                workload = output / "tiny.txt"
                workload.write_text("POSTSIM_DAG_V1 2 2\n1 0 all_reduce 0 8 0 0 0\n2 1 all_reduce 0 8 0 0 0\n")
                result = SimAISimulation(BINARY).run(workload, output / "topology.txt", output / "network.conf",
                                                     output / "native")
                first = (output / "native/fct_output_file.txt").read_text().splitlines()[0].split()
                if override is None:
                    self.assertGreaterEqual(int(first[5]), 1000)
                    self.assertLess(int(first[5]), 30000)
                else:
                    self.assertEqual(int(first[5]), 123010)
                self.assertLess(result["native_completion_ns"], 300000)

    def test_native_payloads_dependencies_and_compute_communication_overlap(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs(output, ranks=2)
            backend = SimAIDagBackend(SimAISimulation(BINARY), output / "topology.txt",
                                     output / "network.conf", output / "backend")
            operations = []
            for rank in range(2):
                prefix = f"r{rank}"
                operations.extend((
                    Operation(prefix + "/input", "compute", rank, 1000 * (rank + 1), state=NodeState()),
                    Operation(prefix + "/gather", "all_gather", rank, 0, (prefix + "/input",),
                              communication_bytes=65536, state=NodeState()),
                    Operation(prefix + "/independent", "compute", rank, 20000000, (prefix + "/input",), state=NodeState()),
                    Operation(prefix + "/scatter", "reduce_scatter", rank, 0, (prefix + "/gather",),
                              communication_bytes=131072, state=NodeState()),
                    Operation(prefix + "/norm", "all_reduce", rank, 0, (prefix + "/scatter",),
                              communication_bytes=4, state=NodeState()),
                    Operation(prefix + "/join", "compute", rank, 1000,
                              (prefix + "/norm", prefix + "/independent"), state=NodeState())))
            plan = ExecutionPlan(Command("actor", "update", 0, (), 0), tuple(operations), (), (), (), "synthetic")
            events = []

            def observe(event):
                self.assertEqual(event.time_ns, backend.now_ns)
                events.append(event)

            with patch.dict(os.environ, {"AS_LOG_LEVEL": "0"}):
                completion = backend.execute(plan, on_operation=observe)
            self.assertEqual({rank for rank, _ in completion.per_rank}, {0, 1})
            times = {(e.operation_id, e.phase): e.time_ns for e in events}
            for op in operations:
                for parent in op.depends_on:
                    self.assertGreaterEqual(times[op.operation_id, "start"], times[parent, "complete"])
            for rank in range(2):
                self.assertLess(times[f"r{rank}/gather", "start"], times[f"r{rank}/independent", "complete"])
                self.assertLess(times[f"r{rank}/independent", "start"], times[f"r{rank}/gather", "complete"])
            with (output / "backend/run_0000/ncclFlowModel_detailed_flows.csv").open() as stream:
                flows = list(csv.DictReader(stream))
            for rank in range(2):
                # AG uses local input; native AG/RS both normalize to a 131072-byte full tensor.
                for op, sent_bytes in (("2", 65536), ("1", 65536), ("3", 4)):
                    sent = [f for f in flows if f["op"] == op and int(f["src"]) == rank]
                    self.assertEqual(sum(int(f["flow_size"]) for f in sent), sent_bytes)
                    self.assertTrue(all(f["collective"].startswith("DP_") for f in sent))
            self.assertEqual(backend.runs[0]["rank0_streams_injected"], 3)
            # Every flow, including multi-packet ones, emits one send completion.
            log = (output / "backend/run_0000/communication.log").read_text()
            completed_sends = re.findall(r"\[Packet sent from NIC\] send finish", log)
            fct_rows = (output / "backend/run_0000/fct_output_file.txt").read_text().splitlines()
            self.assertEqual(len(completed_sends), len(fct_rows))
            malformed = replace(plan, operations=tuple(replace(op, communication_bytes=8)
                                if op.operation_id == "r1/norm" else op for op in operations))
            with self.assertRaisesRegex(Unsupported, "matching collectives"):
                backend.execute(malformed, on_operation=observe)
            self.assertEqual(backend.now_ns, completion.end_ns)

    def test_four_rank_scalar_reduction_keeps_nonzero_ring_chunks(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs(output, ranks=4)
            backend = SimAIDagBackend(SimAISimulation(BINARY), output / "topology.txt",
                                     output / "network.conf", output / "backend")
            operations = tuple(Operation(f"r{rank}/norm", "all_reduce", rank, 0,
                               communication_bytes=4) for rank in range(4))
            plan = ExecutionPlan(Command("norm", "update", 0, (), 0), operations, (), (), (), "scalar reduction")
            completion = backend.execute(plan)
            self.assertEqual(len(completion.per_rank), 4)
            with (output / "backend/run_0000/ncclFlowModel_detailed_flows.csv").open() as stream:
                flows = list(csv.DictReader(stream))
            self.assertEqual({flow["channel_id"] for flow in flows}, {"0"})
            self.assertEqual(sum(int(flow["flow_size"]) for flow in flows), 24)

    @unittest.skipUnless(ASTRA.is_file() and importlib.util.find_spec("chakra"), "Requires serving ASTRA/Chakra")
    def test_fsdp2_multi_update_state_and_capacity_prefix_on_native_simai(self):
        source = small_source()
        second = deepcopy(source["steps"][0])
        second["minibatch_id"] = 1
        source["steps"].append(second)
        samples = [{"sample_id": f"r{rank}m{micro}", "group_id": f"g{rank}", "prompt_tokens": 4,
                    "output_tokens": length - 4, "reward": micro}
                   for rank in range(2) for micro, length in enumerate((8, 12))]
        ids = [s["sample_id"] for s in samples]
        workload = Workload([{"samples": samples, "training": {"epochs": [[ids, ids]]}}])

        class AuxiliaryRoles:
            def prepare(self, command, outcomes, samples):
                return (ExecutionPlan(command, tuple(Operation(f"{command.command_id}:r{rank}", "compute", rank, 1000)
                                                     for rank in range(2)), (), (), (), "synthetic auxiliary roles"),)

        for capacity, status, version in ((100000, "completed", 2), (42000, "capacity_exceeded", 1)):
            with self.subTest(capacity=capacity), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary)
                inputs(output, ranks=2)
                actor = training_model(source)
                training = SimAIDagBackend(SimAISimulation(BINARY), output / "topology.txt",
                                          output / "network.conf", output / "training")
                backend = SynchronousBackends(NativeAstraBackend(SERVING, output / "backend", ranks=2),
                                               training_backend=training)
                auxiliary = AuxiliaryRoles()
                models = RoleModels({"generate": auxiliary, "score": auxiliary, "update": actor, "publish": auxiliary})
                config = {"scope": "Two-rank native FSDP2 DAG/state fixture", "limitations": ["Synthetic costs/auxiliaries"],
                          "storage": {"capacities": {"gpu:0": capacity, "gpu:1": 100000},
                                      "allocations": actor.layout.parameter_allocations()}}
                simulator = Simulator(config, backend, workload, models)
                summary = simulator.run(output)
                self.assertEqual(summary["status"], status, summary["diagnosis"])
                self.assertEqual(summary["versions"]["training_version"], version)
                self.assertEqual(summary["versions"]["published_version"], 2 if status == "completed" else 0)
                self.assertEqual([e["training_version"] for e in simulator.events
                                  if e["event"] == "optimizer_completed"], list(range(1, version + 1)))
                self.assertTrue(set(actor.layout.optimizer_views(0)) <= simulator.storage.views.keys())
                self.assertTrue(all(not a.readers and not a.writer for a in simulator.storage.allocations.values()))
                if status == "completed":
                    self.assertEqual(len(training.runs), 2)  # Actor graph plus the native-routed publication fixture.
                    for rank in range(2):
                        self.assertEqual(simulator.storage.used(f"gpu:{rank}"), 1692 * 12)
                    self.assertEqual(summary["total_ns"], training.now_ns + backend.event_backend.now_ns)
                else:
                    self.assertEqual(backend.now_ns, training.now_ns + backend.event_backend.now_ns)

    @unittest.skipUnless(ASTRA.is_file() and importlib.util.find_spec("chakra"), "Requires generation ASTRA/Chakra")
    def test_tp2_generation_and_fsdp2_dag_repeat_with_shared_node_time(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs(output, ranks=2)
            cluster = json.loads((SERVING / "configs/cluster/single_node_single_instance.json").read_text())
            cluster["nodes"][0]["instances"][0].update(num_npus=2, tp_size=2)
            (output / "cluster.json").write_text(json.dumps(cluster))
            generation = LLMServingSimGeneration(SERVING, {"cluster_config": str(output / "cluster.json"),
                "max_num_seqs": 4, "max_num_batched_tokens": 32, "managed_residency": True}, output / "generation")
            source = small_source()
            entry = json.loads((ROOT / "examples/sync_workload.json").read_text())["rounds"][0]
            entry["training"]["epochs"] = [[[s["sample_id"] for s in entry["samples"]]]]
            for rank, rank_input in enumerate(source["steps"][0]["ranks"]):
                selected = entry["samples"][rank * 2:(rank + 1) * 2]
                rank_input["sample_ids"] = [s["sample_id"] for s in selected]
                for batch, sample in zip(rank_input["micro_batches"], selected):
                    length = sample["prompt_tokens"] + sample["output_tokens"]
                    batch.update(sample_ids=[sample["sample_id"]], tokens=length, sequence_lengths=[length],
                                 response_tokens=sample["output_tokens"])
            second = deepcopy(source["steps"][0])
            second["round_id"] = 1
            source["steps"].append(second)
            add_forwards(source)
            work = FSDP2OperatorWorkload(source)
            tasks = [t for i in range(2) for t in work.tasks(i)]
            tasks += [t for f in source["forwards"] for t in work.forward_tasks(f["round_id"], f["role"])]
            keys = dict.fromkeys(t.cost_key for t in tasks if t.kind == "compute")
            costs = OperatorCostTable("synthetic_test_gpu", [dict(kernel=k[0], dtype=k[1], shape=k[2],
                sequence_lengths=k[3], duration_ns=100, source="synthetic integration fixture") for k in keys])
            actor = FSDP2TrainingModel(work, costs, "explicit test cost table")
            old = FSDP2ForwardModel(work, costs, "explicit test cost table", role="old_log_prob")
            ref = FSDP2ForwardModel(work, costs, "explicit test cost table", role="reference")
            training = SimAIDagBackend(SimAISimulation(BINARY), output / "topology.txt",
                                      output / "network.conf", output / "training")
            backend = SynchronousBackends(NativeAstraBackend(SERVING, output / "backend", ranks=2,
                configs=generation.configs), training_backend=training)
            generation.backend = backend
            memory = generation.scheduler.memory
            residency = RolloutResidency(generation.ranks, memory.weight, generation.kv_pool_bytes)

            class PublicationFixture:
                def prepare(self, command, outcomes, samples):
                    return (ExecutionPlan(command, tuple(Operation(f"{command.command_id}:r{rank}", "compute", rank, 1000,
                            state=residency.wake_state(rank, command.command_id, weights=True, kv=True))
                        for rank in range(2)), (), (), (), "synthetic publication; restore managed reservations"),)

            auxiliary = PublicationFixture()
            config = {"scope": "Two-round native GRPO role/state interface fixture",
                      "workflow": {"policy_forwards": True, "reference": True, "rollout_sleep": True},
                      "storage": {"capacities": {"cpu:0": 100000, **{f"gpu:{rank}": memory.npu_mem for rank in range(2)}},
                                  "allocations": [*actor.layout.parameter_allocations(), *ref.parameter_allocations(),
                                                  *residency.initial_allocations()]},
                      "limitations": ["Small policy shapes/test costs, Llama/RTX serving, synthetic publication",
                                      "No complete GRPO or Qwen3/H200 accuracy claim"]}
            models = RoleModels({"sleep": RolloutSleepModel(residency), "old_log_prob": old,
                                 "reference": ref, "update": actor, "publish": auxiliary})
            controller = GRPOControllerRoles(backend)
            simulator = Simulator(config, backend, Workload([entry, entry]), models, generation,
                                  role_executors={"score": controller, "advantage": controller})
            summary = simulator.run(output)
            self.assertEqual(summary["status"], "completed", summary["diagnosis"])
            self.assertEqual(summary["completed_rounds"], 2)
            self.assertEqual(summary["versions"]["published_version"], 2)
            self.assertEqual(generation.generated_tokens, 28)
            self.assertEqual(len(training.runs), 10)
            self.assertEqual(backend.now_ns, training.now_ns + backend.event_backend.now_ns)
            self.assertEqual(sum(e["event"] == "optimizer_completed" for e in simulator.events), 2)
            completed = [e for e in simulator.events if e["event"] == "completed"]
            self.assertEqual([e["command"]["role"] for e in completed],
                             ["generate", "sleep", "score", "old_log_prob", "reference", "advantage", "update", "publish"] * 2)
            self.assertEqual([e["command"]["input_version"] for e in completed
                              if e["command"]["role"] == "reference"], [0, 0])
            self.assertFalse(any(":full" in view or ":local" in view for view in simulator.storage.views))
            self.assertEqual(simulator.storage.used("cpu:0"), 1692 * 2 * 4)
            for event in completed:
                if event["command"]["role"] == "sleep":
                    self.assertFalse(set(residency.weight_views + residency.kv_views) & event["storage"]["views"].keys())
            self.assertTrue(set(residency.weight_views + residency.kv_views) <= simulator.storage.views.keys())


if __name__ == "__main__":
    unittest.main()
