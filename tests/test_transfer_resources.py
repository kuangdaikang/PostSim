"""Native host-link execution, independent of GPU timing measurements."""
from pathlib import Path
import tempfile
import unittest

from postsim.backends.simai import SimAISimulation
from postsim.backends.simai_dag import SimAIDagBackend
from postsim.contracts import Command, ExecutionPlan, GeneratedSample, NodeState, Operation, Request
from postsim.policy import FSDP2ForwardModel
from postsim.state import StorageLedger
from postsim.training import FSDP2OperatorWorkload
from test_policy import add_forwards
from test_simai_simulation import BINARY, inputs
from test_training import small_source


@unittest.skipUnless(BINARY.is_file(), "Build native SimAI/ns-3 first")
class TransferResourceTests(unittest.TestCase):
    def run_graph(self, operations, resources):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs(output, ranks=2)
            backend = SimAIDagBackend(SimAISimulation(BINARY), output / "topology.txt",
                                     output / "network.conf", output / "backend", transfer_resources=resources)
            plan = ExecutionPlan(Command("copy", "reference", 0, (), 0), tuple(operations), (), (), (),
                                 "Synthetic bytes and capacities; resource semantics only")
            events = []
            result = backend.execute(plan, on_operation=events.append)
            self.assertEqual([e.time_ns for e in events], sorted(e.time_ns for e in events))
            return result, {(e.operation_id, e.phase): e.time_ns for e in events}

    def test_shared_or_independent_paths_and_compute_dependencies(self):
        for shared in (False, True):
            with self.subTest(shared=shared):
                resources = {"uplink": {"bandwidth_bytes_per_s": 10e9, "latency_ns": 7},
                             **{f"pcie{r}": {"bandwidth_bytes_per_s": 10e9, "latency_ns": 6}
                                for r in range(2)}}
                ops = []
                for rank in range(2):
                    path = ("uplink", f"pcie{rank}") if shared else (f"pcie{rank}",)
                    ops.extend((
                        Operation(f"copy{rank}", "transfer", rank, 0, memory_bytes=1000,
                                  transfer_path=path, state=NodeState()),
                        Operation(f"independent{rank}", "compute", rank, 50, state=NodeState()),
                        Operation(f"cast{rank}", "compute", rank, 10, (f"copy{rank}",), state=NodeState())))
                result, times = self.run_graph(ops, resources)
                copy_end = 213 if shared else 106
                for rank in range(2):
                    self.assertEqual(times[f"independent{rank}", "complete"], 50)
                    self.assertEqual(times[f"copy{rank}", "complete"], copy_end)
                    self.assertEqual(times[f"cast{rank}", "start"], copy_end)
                self.assertEqual(result.end_ns, copy_end + 10)

    def test_staggered_start_and_finish_redistribute_bandwidth(self):
        ops = (Operation("first", "transfer", 0, 0, memory_bytes=1000,
                         transfer_path=("host",), state=NodeState()),
               Operation("delay", "host", 1, 50, state=NodeState()),
               Operation("second", "transfer", 1, 0, ("delay",), memory_bytes=1000,
                         transfer_path=("host",), state=NodeState()))
        result, times = self.run_graph(ops, {"host": {"bandwidth_bytes_per_s": 10e9, "latency_ns": 0}})
        self.assertEqual(times["first", "complete"], 150)
        self.assertEqual(times["second", "complete"], 200)
        self.assertEqual(result.end_ns, 200)

    def test_private_bottleneck_does_not_waste_shared_capacity(self):
        ops = tuple(Operation(f"copy{r}", "transfer", r, 0, memory_bytes=1000,
                              transfer_path=("shared", f"private{r}"), state=NodeState()) for r in range(2))
        resources = {"shared": {"bandwidth_bytes_per_s": 10e9, "latency_ns": 0},
                     "private0": {"bandwidth_bytes_per_s": 2e9, "latency_ns": 0},
                     "private1": {"bandwidth_bytes_per_s": 10e9, "latency_ns": 0}}
        result, times = self.run_graph(ops, resources)
        self.assertEqual(times["copy1", "complete"], 125)
        self.assertEqual(times["copy0", "complete"], 500)
        self.assertEqual(result.end_ns, 500)

    def test_analytic_reference_model_uses_native_transfer_events_for_tensor_lifetimes(self):
        source = add_forwards(small_source())
        source["settings"].update(analytic_transfers=True, portable_costs=True)
        source["transfer_paths"] = {str(r): ["host", f"pcie{r}"] for r in range(2)}
        work = FSDP2OperatorWorkload(source)
        tasks = work.forward_tasks(0, "reference")
        costs = {task.cost_key: 100 for task in tasks if task.kind == "compute"}
        model = FSDP2ForwardModel(work, costs, "synthetic GPU costs; physical transfer parameters", role="reference")
        samples = {sample: GeneratedSample(Request(sample, "g", 0, 4, 0), batch["tokens"] - 4, "test")
                   for rank in source["steps"][0]["ranks"] for batch in rank["micro_batches"]
                   for sample in batch["sample_ids"]}
        plan = model.prepare(Command("ref", "reference", 0, tuple(samples), 0), (), samples)[0]
        operations = {operation.operation_id: operation for operation in plan.operations}
        storage = StorageLedger({"cpu:0": 1000000, "gpu:0": 1000000, "gpu:1": 1000000})
        for allocation in model.parameter_allocations():
            storage.allocate(allocation["id"], allocation["device"], allocation["bytes"])
            for view in allocation["views"]:
                storage.bind(view, allocation["id"])
        cpu_views = dict(storage.views)
        pending, events = {}, []

        def observe(event):
            operation = operations[event.operation_id]
            state = operation.state
            events.append(event)
            if event.phase == "start":
                pending[event.operation_id] = storage.admit(event.operation_id, state.memory,
                    state.read_views, state.write_views, state.completed_bindings, state.required_devices,
                    state.completed_aliases, state.released_views)
                self.assertTrue(all(view not in storage.views for view, _ in state.completed_bindings))
            else:
                storage.finish(pending.pop(event.operation_id), completed=True)
                self.assertTrue(all(view in storage.views for view, _ in state.completed_bindings))
                self.assertTrue(all(view not in storage.views for view in state.released_views))

        resources = {"host": {"bandwidth_bytes_per_s": 1e9, "latency_ns": 7},
                     **{f"pcie{r}": {"bandwidth_bytes_per_s": 2e9, "latency_ns": 3} for r in range(2)}}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs(output, ranks=2)
            backend = SimAIDagBackend(SimAISimulation(BINARY), output / "topology.txt",
                                     output / "network.conf", output / "backend", transfer_resources=resources)
            result = backend.execute(plan, on_operation=observe)
        times = {(event.operation_id, event.phase): event.time_ns for event in events}
        copies = [task for task in tasks if task.kind == "transfer"]
        self.assertEqual(len(copies), 8)
        for copy in copies:
            cast = copy.task_id.removesuffix("h2d") + "cast"
            self.assertGreater(times[copy.task_id, "complete"], times[copy.task_id, "start"])
            self.assertEqual(times[copy.task_id, "complete"], times[cast, "start"])
        self.assertEqual([e.time_ns for e in events], sorted(e.time_ns for e in events))
        self.assertGreater(result.end_ns, 0)
        self.assertFalse(pending)
        self.assertEqual(storage.views, cpu_views)
        self.assertEqual(storage.used("gpu:0"), 0)
        self.assertEqual(storage.used("gpu:1"), 0)
        self.assertTrue(all(not a.readers and not a.writer for a in storage.allocations.values()))


if __name__ == "__main__":
    unittest.main()
