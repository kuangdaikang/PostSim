import importlib.util
from pathlib import Path
import tempfile
import unittest

from postsim.backends.astra import NativeAstraBackend
from postsim.contracts import Command, ExecutionPlan, NodeState, Operation
from postsim.errors import CapacityExceeded, StateConflict
from postsim.execution import execute_plan
from postsim.state import StorageLedger

REPOSITORY = Path(__file__).resolve().parents[1] / "related_work_code/llmservingsim"
BINARY = REPOSITORY / "astra-sim/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware"


@unittest.skipUnless(BINARY.is_file() and importlib.util.find_spec("chakra"), "Requires native ASTRA and Chakra")
class NodeStateTests(unittest.TestCase):
    def test_native_callbacks_preserve_rank_progress_and_commit_aliases(self):
        storage = StorageLedger({"gpu:0": 100, "gpu:1": 100})
        plan = ExecutionPlan(Command("nodes", "update", 0, (), 0), (
            Operation("producer", "compute", 0, 10, state=NodeState(
                memory=(("buffer", "gpu:0", 12),), completed_bindings=(("raw", "buffer"),))),
            Operation("finalize", "compute", 0, 1, ("producer",), state=NodeState(
                write_views=("raw",), completed_aliases=(("grad_a", "raw"), ("grad_b", "raw")),
                released_views=("raw",))),
            Operation("consumer", "compute", 0, 5, ("finalize",), state=NodeState(
                write_views=("grad_a", "grad_b"), released_views=("grad_a", "grad_b"))),
            Operation("slow_peer", "compute", 1, 1000, state=NodeState())), (), (), (), "synthetic_fixture")
        events = []

        def observe(event, state):
            events.append((event.operation_id, event.phase, event.time_ns, dict(storage.views), storage.used("gpu:0")))
            if event.operation_id == "producer" and event.phase == "start":
                self.assertEqual(storage.used("gpu:0"), 12)
                with self.assertRaises(StateConflict):
                    storage.admit("early_read", (), ("raw",), ())

        with tempfile.TemporaryDirectory() as directory:
            backend = NativeAstraBackend(REPOSITORY, Path(directory) / "backend", ranks=2)
            try:
                completion = execute_plan(backend, storage, plan, observe)
                self.assertEqual(completion.per_rank, ((0, 16), (1, 1000)))
                self.assertEqual(completion.end_ns, 1000)
                by_event = {(name, phase): (time, views, used) for name, phase, time, views, used in events}
                self.assertEqual(by_event[("producer", "complete")], (10, {"raw": "buffer"}, 12))
                self.assertEqual(by_event[("finalize", "complete")],
                                 (11, {"grad_a": "buffer", "grad_b": "buffer"}, 12))
                self.assertEqual(by_event[("consumer", "complete")], (16, {}, 0))
                next_plan = ExecutionPlan(plan.command, (
                    Operation("next0", "compute", 0, 2, state=NodeState()),
                    Operation("next1", "compute", 1, 3, state=NodeState())), (), (), (), "synthetic_fixture", "next")
                second = execute_plan(backend, storage, next_plan)
                self.assertEqual(second.start_ns, 1000)
                self.assertEqual(second.per_rank, ((0, 1002), (1, 1003)))
            finally:
                backend.close()

    def test_capacity_failure_cancels_inflight_targets_and_keeps_completed_prefix(self):
        storage = StorageLedger({"gpu:0": 1000, "gpu:1": 200})
        storage.allocate("master", "gpu:1", 100)
        storage.bind("weights", "master")
        plan = ExecutionPlan(Command("failure", "update", 0, (), 0), (
            Operation("inflight", "compute", 0, 1000, state=NodeState(
                memory=(("pending", "gpu:0", 200),), completed_bindings=(("not_ready", "pending"),))),
            Operation("prefix", "compute", 1, 10, state=NodeState(
                memory=(("ready", "gpu:1", 50),), completed_bindings=(("ready_view", "ready"),))),
            Operation("cannot_fit", "compute", 1, 10, ("prefix",), state=NodeState(
                memory=(("too_large", "gpu:1", 100),), completed_bindings=(("failed_view", "too_large"),)))),
            (), (), (), "synthetic_fixture")
        with tempfile.TemporaryDirectory() as directory:
            backend = NativeAstraBackend(REPOSITORY, Path(directory) / "backend", ranks=2)
            try:
                with self.assertRaises(CapacityExceeded):
                    execute_plan(backend, storage, plan)
                self.assertEqual(backend.now_ns, 10)
                self.assertEqual(storage.views, {"weights": "master", "ready_view": "ready"})
                self.assertEqual(storage.used("gpu:0"), 0)
                self.assertEqual(storage.used("gpu:1"), 150)
                self.assertTrue(all(not a.readers and not a.writer for a in storage.allocations.values()))
            finally:
                backend.close()


if __name__ == "__main__":
    unittest.main()
