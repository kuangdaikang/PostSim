import csv
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import re
import tempfile
import unittest

from postsim.backends.astra import NativeAstraBackend
from postsim.backends.llmservingsim import LLMServingSimGeneration
from postsim.backends.simai import SimAISimulation, SimAITrainingExecutor
from postsim.backends.synchronous import SynchronousBackends
from postsim.contracts import Command, ExecutionPlan, NodeState, Operation, UpdateStep
from postsim.errors import CapacityExceeded
from postsim.execution import execute_plan
from postsim.runner import Simulator
from postsim.state import StorageLedger
from postsim.workload import Workload

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parent / "related_work_code/simai"
BINARY = ROOT.parent / ".artifacts/builds/simai_ns3/bin/scratch/ns3.36.1-AstraSimNetwork-default"
SERVING = ROOT.parent / "related_work_code/llmservingsim"
ASTRA = SERVING / "astra-sim/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware"


def inputs(output, ranks=4):
    # Virtual topology and costs only; this does not use or calibrate H100 GPUs.
    (output / "topology.txt").write_text(
        f"{ranks + 1} {ranks} 1 0 {ranks} H100\n{ranks}\n" + "".join(
            f"{rank} {ranks} 2880Gbps 0.000025ms 0\n" for rank in range(ranks)))
    (output / "empty.txt").write_text("0\n")
    config = (REPOSITORY / "astra-sim-alibabacloud/inputs/config/SimAI.conf").read_text()
    config = re.sub(r"(?m)^(FLOW_FILE|TRACE_FILE) .*$", r"\1 empty.txt", config)
    (output / "network.conf").write_text(config)
    (output / "workload.txt").write_text(
        f"HYBRID_TRANSFORMER model_parallel_NPU_group: 2 ep: 1 pp: 1 vpp: 1 ga: 1 all_gpus: {ranks} pp_comm: 0\n"
        "2\nA -1 1000 ALLGATHER 8192 1000 ALLREDUCE 8192 1000 REDUCESCATTER 16384 100\n"
        "B -1 1000 ALLREDUCE 8192 1000 NONE 0 1000 ALLREDUCE 16384 100\n")


@unittest.skipUnless(BINARY.is_file(), "Build the pinned native SimAI/ns-3 simulator first")
class SimAISimulationTests(unittest.TestCase):
    def test_native_flows_and_mixed_parallel_groups_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs(output)
            result = SimAISimulation(BINARY).run(output / "workload.txt", output / "topology.txt",
                                                 output / "network.conf", output / "native")
            self.assertEqual(result["reported_layer_rows"], 2)
            self.assertGreater(result["native_completion_ns"], 6000)
            self.assertGreater(result["rank0_streams_injected"], 0)
            self.assertEqual(result["rank0_streams_finished"], result["rank0_streams_injected"])
            self.assertTrue(result["scheduler_clock_includes_communication"])
            self.assertFalse(result["shared_clock_connected"])
            self.assertFalse(result["gpu_used"])
            native_log = (output / "native/native.log").read_text()
            self.assertIn("Collective implementation: NcclFlowModel", native_log)
            self.assertTrue((output / "native/fct_output_file.txt").read_text().strip())
            with (output / "native/ncclFlowModel_EndToEnd.csv").open() as stream:
                self.assertEqual([row[0] for row in list(csv.reader(stream))[3:-2]], ["A", "B"])
            events = []
            observed = SimAISimulation(BINARY).run(output / "workload.txt", output / "topology.txt",
                output / "network.conf", output / "observed", on_event=events.append)
            self.assertEqual(observed["native_completion_ns"], result["native_completion_ns"])
            self.assertEqual(set(observed["per_rank_completion_ns"]), set(range(4)))
            self.assertEqual([event["time_ns"] for event in events], sorted(event["time_ns"] for event in events))
            for name in ("ncclFlowModel_EndToEnd.csv", "fct_output_file.txt"):
                self.assertEqual((output / "native" / name).read_bytes(), (output / "observed" / name).read_bytes())

    @unittest.skipUnless(ASTRA.is_file() and importlib.util.find_spec("chakra"), "Requires generation ASTRA/Chakra")
    def test_synchronous_bridge_preserves_node_state_and_failure_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs(output)
            backend = SynchronousBackends(NativeAstraBackend(SERVING, output / "backend", ranks=4))
            storage = StorageLedger({f"gpu:{rank}": 4096 for rank in range(4)})

            def state(event):
                rank = event["rank"]
                view = f"temporary:r{rank}"
                if event["stage"] == "forward" and event["kind"] == "compute":
                    if event["name"] == "A":
                        return NodeState(memory=((view, f"gpu:{rank}", 4096),), completed_bindings=((view, view),))
                    return NodeState(write_views=(view,), released_views=(view,))

            actor = SimAITrainingExecutor(SimAISimulation(BINARY), backend, {"train": output / "workload.txt"},
                output / "topology.txt", output / "network.conf", output / "actor",
                workload_provenance="Explicit native fixture; no FSDP2/H200 claim", state_for_task=state)
            actor.attach_storage(storage)
            command = Command("train", "update", 0, ("sample",), 0, 1, (UpdateStep(0, 0, ("sample",)),))
            before = ExecutionPlan(Command("before", "score", 0, (), 0),
                tuple(Operation(f"before:r{rank}", "compute", rank, 2000) for rank in range(4)), (), (), (), "test")
            try:
                first = backend.execute(before)
                plan, = actor.prepare(command, (), {})
                completion = actor.execute(plan, ())
                self.assertEqual(completion.start_ns, first.end_ns)
                self.assertEqual(completion.end_ns - completion.start_ns, actor.runs[0]["native_completion_ns"])
                self.assertEqual({rank for rank, _ in completion.per_rank}, set(range(4)))
                for rank in range(4):
                    self.assertEqual(storage.used(f"gpu:{rank}"), 0)
                    self.assertEqual(storage.peak_bytes[f"gpu:{rank}"], 4096)
                operation_events = []
                after = replace(before, command=Command("after", "publish", 0, (), 1), operations=tuple(
                    replace(op, operation_id=f"after:r{op.rank}", state=NodeState()) for op in before.operations))
                last = execute_plan(backend, storage, after,
                                    lambda event, _: operation_events.append((event.time_ns, backend.now_ns)))
                self.assertEqual(last.start_ns, completion.end_ns)
                self.assertEqual(last.end_ns, completion.end_ns + 2000)
                self.assertTrue(all(event_time == now for event_time, now in operation_events))
                self.assertEqual(backend.now_ns, backend.event_backend.now_ns + actor.runs[0]["native_completion_ns"])
                # Reject the first state allocation in a fresh native process; keep the prior global prefix.
                actor.attach_storage(StorageLedger({f"gpu:{rank}": 0 for rank in range(4)}))
                actor.workloads["failure"] = output / "workload.txt"
                fail_plan, = actor.prepare(replace(command, command_id="failure"), (), {})
                with self.assertRaises(CapacityExceeded):
                    actor.execute(fail_plan, ())
                self.assertEqual(backend.now_ns, last.end_ns)
                self.assertFalse(actor.storage.allocations)
            finally:
                backend.close()

    @unittest.skipUnless(ASTRA.is_file() and importlib.util.find_spec("chakra"), "Requires generation ASTRA/Chakra")
    def test_native_training_and_tp2_serving_repeat_on_one_global_timeline(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs(output, ranks=2)
            cluster = json.loads((SERVING / "configs/cluster/single_node_single_instance.json").read_text())
            cluster["nodes"][0]["instances"][0].update(num_npus=2, tp_size=2)
            (output / "cluster.json").write_text(json.dumps(cluster))
            generation = LLMServingSimGeneration(SERVING, {
                "cluster_config": str(output / "cluster.json"), "max_num_seqs": 4, "max_num_batched_tokens": 32},
                output / "generation")
            backend = SynchronousBackends(NativeAstraBackend(SERVING, output / "backend", ranks=2,
                                                            configs=generation.configs))
            generation.backend = backend
            actor = SimAITrainingExecutor(SimAISimulation(BINARY), backend,
                {f"round{index}.update": output / "workload.txt" for index in range(2)},
                output / "topology.txt", output / "network.conf", output / "actor",
                workload_provenance="Native synthetic workload; not derived from Qwen3 sample shapes")

            class AuxiliaryRoles:
                def prepare(self, command, outcomes, samples):
                    return (ExecutionPlan(command, tuple(Operation(f"{command.command_id}:r{rank}", "compute", rank, 1000)
                                                         for rank in range(2)), (), (), (), "synthetic score/publish"),)

            data = json.loads((ROOT / "examples/sync_workload.json").read_text())
            entry = data["rounds"][0]
            entry["training"]["epochs"] = [[[sample["sample_id"] for sample in entry["samples"]]]]
            workload = Workload([entry, entry])
            memory = generation.scheduler.memory
            config = {"scope": "Two-round native-training/serving interface fixture",
                      "storage": {"capacities": {f"gpu:{rank}": memory.npu_mem for rank in range(2)},
                                  "allocations": [{"id": view, "device": f"gpu:{rank}", "bytes": memory.weight,
                                                   "views": [view]} for rank, view in enumerate(generation.weight_views)]},
                      "limitations": ["Synthetic native training input/score/publication and bundled Llama/RTX serving",
                                      "No full FSDP2/Qwen3/H200 or cross-backend contention claim"]}
            simulator = Simulator(config, backend, workload, AuxiliaryRoles(), generation, role_executors={"update": actor})
            summary = simulator.run(output)
            self.assertEqual(summary["status"], "completed", summary["diagnosis"])
            self.assertEqual(summary["versions"]["published_version"], 2)
            self.assertEqual(summary["completed_rounds"], 2)
            self.assertEqual(len(actor.runs), 2)
            self.assertEqual(generation.generated_tokens, 28)
            for index, run in enumerate(actor.runs):
                event = next(event for event in simulator.events if event["event"] == "fragment_completed"
                             and event["command"]["command_id"] == f"round{index}.update")
                c = event["completion"]
                self.assertEqual(c["end_ns"] - c["start_ns"], run["native_completion_ns"])
            second = next(event for event in simulator.events if event["event"] == "admitted"
                          and event["command"]["command_id"] == "round1.generate")
            self.assertTrue(all(request["end_ns"] > second["time_ns"] for request in generation.requests
                                if request["command_id"] == "round1.generate"))


if __name__ == "__main__":
    unittest.main()
