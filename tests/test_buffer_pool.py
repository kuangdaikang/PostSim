import unittest

from postsim.buffer_pool import BufferCosts, StageBufferPool, project_budget
from postsim.contracts import Command, ExecutionPlan, NodeState, Operation
from postsim.errors import CapacityExceeded, CoverageMissing
from postsim.state import StorageLedger


def costs():
    return BufferCosts({"hardware": "fixture", "allocator": "native_expandable_segments",
                        "source": "synthetic test costs", "points": {
                            "growth": [{"bytes": 100000, "duration_ns": 100000}],
                            "release": [{"bytes": 100000, "duration_ns": 200000}]}}, "fixture")


class BufferPoolTests(unittest.TestCase):
    def test_reuse_incremental_growth_and_publication_reclaim(self):
        storage = StorageLedger({"gpu:0": 1000})
        storage.allocate("master", "gpu:0", 100)
        storage.bind("master", "master")
        original = storage.snapshot()
        pool = StageBufferPool(costs())

        def prepare(name, size):
            command = Command(name, "old_log_prob", 0, (), 0)
            op = Operation(name + "/compute", "compute", 0, 10,
                           state=NodeState(memory=((name + "/temporary", "gpu:0", size),)))
            return pool.prepare(ExecutionPlan(command, (op,), (), (), (), "test"), storage)

        first = prepare("first", 60)
        self.assertEqual(first.operations[0].duration_ns, 60)
        self.assertEqual(first.operations[1].depends_on, (first.operations[0].operation_id,))
        self.assertEqual(storage.snapshot(), original)  # Budget projection is read-only.
        pool.completed(first, 100)
        reused = prepare("smaller", 40)
        self.assertFalse(any(op.kind == "host" for op in reused.operations))
        pool.completed(reused, 110)
        larger = prepare("larger", 100)
        self.assertEqual(larger.operations[0].duration_ns, 40)  # Increment only.
        pool.completed(larger, 160)
        command = Command("publish", "publish", 0, (), 0)
        release = Operation("publish/r0/actor_cache_release", "host", 0, 999)
        published = pool.prepare(ExecutionPlan(command, (release,), (), (), (), "test"), storage)
        self.assertEqual(published.operations[0].duration_ns, 200)  # Replaces, never adds to 999.
        pool.completed(published, 360)
        self.assertEqual(prepare("after_release", 40).operations[0].duration_ns, 40)
        self.assertEqual(storage.snapshot(), original)

    def test_missing_coverage_does_not_supply_an_arbitrary_delay(self):
        with self.assertRaises(CoverageMissing):
            costs().cost("growth", 100001)

    def test_budget_estimate_does_not_override_native_capacity_admission(self):
        storage = StorageLedger({"gpu:0": 100})
        command = Command("actor", "update", 0, (), 0)
        op = Operation("workspace", "compute", 0, 10,
                       state=NodeState(memory=(("workspace", "gpu:0", 150),)))
        plan = ExecutionPlan(command, (op,), (), (), (), "synthetic")
        projected = project_budget(plan, storage)
        self.assertEqual(projected.peak_bytes["gpu:0"], 150)
        self.assertEqual(storage.used("gpu:0"), 0)
        self.assertEqual(projected.capacities, storage.capacities)
        with self.assertRaises(CapacityExceeded):
            storage.admit("native", op.state.memory, (), ())


if __name__ == "__main__":
    unittest.main()
