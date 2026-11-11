"""Native host-link execution, independent of GPU timing measurements."""
from pathlib import Path
import tempfile
import unittest

from postsim.backends.simai import SimAISimulation
from postsim.backends.simai_dag import SimAIDagBackend
from postsim.contracts import Command, ExecutionPlan, NodeState, Operation
from fixtures import BINARY, inputs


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


if __name__ == "__main__":
    unittest.main()
