from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from postsim.backends.simai import SimAISimulation
from postsim.backends.simai_dag import SimAIDagBackend
from postsim.contracts import Command, ExecutionPlan, GeneratedSample, NodeState, Operation, Request
from postsim.forward_host import ForwardHostCosts
from postsim.policy import FSDP2ForwardModel
from postsim.training import FSDP2OperatorWorkload, TrainingTask
from test_policy import add_forwards
from test_simai_simulation import BINARY, inputs
from test_training import small_source


def host_profile(tasks, units, duration):
    keys = {t.cost_key for t in tasks if t.kind == "compute"}
    keys.update((method, "uint8", (u["parameters"], u["shard_numel"]), ())
                for u in units.values() for method in ("fsdp_pre_submit", "fsdp_post_submit"))
    return {"resource": "host", "role": "old_log_prob", "packed_position_scalar_read": True,
            "entries": [{"kernel": k, "dtype": d, "shape": s, "sequence_lengths": lengths,
                         "duration_ns": duration, "source": "synthetic CPU service", "scaling": "none"}
                        for k, d, s, lengths in keys]}


@unittest.skipUnless(BINARY.is_file(), "Build the native SimAI/ns-3 DAG frontend first")
class ForwardHostTests(unittest.TestCase):
    def execute(self, operations, directory):
        directory.mkdir()
        inputs(directory, ranks=2)
        backend = SimAIDagBackend(SimAISimulation(BINARY), directory / "topology.txt",
                                 directory / "network.conf", directory / "backend")
        events = []
        # Notifications are needed only for this small timing assertion, not in production.
        marked = tuple(replace(op, state=NodeState()) for op in operations)
        completion = backend.execute(ExecutionPlan(Command("old", "old_log_prob", 0, (), 0),
                    marked, (), (), (), "synthetic costs"), on_operation=events.append)
        return completion, {(e.operation_id, e.phase): e.time_ns for e in events}

    def test_cpu_can_submit_ahead_but_scalar_consumption_waits_for_gpu(self):
        tasks = []
        for rank in range(2):
            tail = ()
            for name, kernel, unit in (("layer0/cast", "fsdp_param_cast", "model.layers.0"),
                    ("layer0/forward/rope", "rope", "model.layers.0"),
                    ("layer0/forward/attention", "flash_attention_varlen", "model.layers.0"),
                    ("layer0/forward/mlp_residual", "add", "model.layers.0"),
                    ("layer1/cast", "fsdp_param_cast", "model.layers.1")):
                identifier = f"r{rank}/micro0/{name}"
                tasks.append(TrainingTask(identifier, rank, "compute", kernel, (1,), "bf16", tail,
                                          "forward", unit))
                tail = (identifier,)
        units = {f"model.layers.{i}": {"parameters": 1, "shard_numel": 1} for i in range(2)}
        profile = ForwardHostCosts(host_profile(tasks, units, 10))
        base = [Operation(t.task_id, "compute", t.rank, 100, t.depends_on) for t in tasks]
        with tempfile.TemporaryDirectory() as temporary:
            outcomes = []
            for variant, changed in (("baseline", None), ("long_prefix", "/forward/rope"),
                                      ("long_suffix", "/forward/mlp_residual")):
                gpu = [replace(op, duration_ns=300) if changed and op.operation_id.endswith(changed)
                       else op for op in base]
                operations = profile.apply(tasks, gpu, units)
                outcomes.append(self.execute(operations, Path(temporary) / variant))
        completion, times = outcomes[0]
        self.assertEqual(completion.end_ns, 530)
        for rank in range(2):
            prefix = f"r{rank}/micro0/"
            rope = prefix + "layer0/forward/rope"
            attention = prefix + "layer0/forward/attention"
            next_pre = prefix + "layer1/cast/fsdp_pre_submit/model.layers.1"
            self.assertEqual(times[attention + "/scalar_ready", "start"], times[rope, "complete"])
            self.assertLess(times[next_pre, "start"], times[attention, "complete"])
            self.assertEqual(outcomes[1][1][next_pre, "start"], times[next_pre, "start"] + 200)
            self.assertEqual(outcomes[2][1][next_pre, "start"], times[next_pre, "start"])

    def test_zero_host_cost_preserves_gpu_work_state_and_native_time(self):
        source = add_forwards(small_source())
        work = FSDP2OperatorWorkload(source)
        tasks = work.forward_tasks(0, "old_log_prob")
        costs = {t.cost_key: 100 for t in tasks if t.kind == "compute"}
        samples = {f"r{rank}m{micro}": GeneratedSample(
            Request(f"r{rank}m{micro}", "g", 0, 4, 0), length - 4, "fixture")
            for rank in range(2) for micro, length in enumerate((8, 12))}
        command = Command("old", "old_log_prob", 0, tuple(samples), 0)
        plain = FSDP2ForwardModel(work, costs, "GPU fixture", role="old_log_prob")
        host = ForwardHostCosts(host_profile(tasks, work.units, 0))
        extended = FSDP2ForwardModel(work, costs, "GPU fixture", role="old_log_prob", host_submission=host)
        original = plain.prepare(command, (), samples)[0].operations
        transformed = extended.prepare(command, (), samples)[0].operations
        gpu = [op for op in transformed if op.kind != "host"]
        self.assertEqual(len(original), len(gpu))
        for before, after in zip(original, gpu):
            self.assertEqual(replace(after, depends_on=before.depends_on), before)
            self.assertTrue(set(before.depends_on) <= set(after.depends_on))
        self.assertTrue(all(op.state is None for op in transformed if op.kind == "host"))
        root_post = next(i for i, op in enumerate(transformed)
                         if op.operation_id.endswith("/lm_head/fsdp_post_submit/root"))
        temperature = next(i for i, op in enumerate(transformed) if op.operation_id.endswith("/temperature"))
        self.assertLess(root_post, temperature)
        self.assertFalse(any(op.kind == "host" for op in
            FSDP2ForwardModel(work, costs, "GPU fixture", role="old_log_prob")
            .prepare(command, (), samples)[0].operations))
        with tempfile.TemporaryDirectory() as temporary:
            before, _ = self.execute(original, Path(temporary) / "before")
            after, _ = self.execute(transformed, Path(temporary) / "after")
        self.assertEqual(before.end_ns, after.end_ns)


if __name__ == "__main__":
    unittest.main()
