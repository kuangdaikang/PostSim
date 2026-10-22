import asyncio
from functools import wraps
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from postsim.experiments.verl_probe import capture_workload, engine_state_snapshot, measure_replay_polls, memory_snapshot, observed_targets, wrap_method
from postsim.experiments.verl_residency import parse_gpus, require_idle


class ProbeTests(unittest.TestCase):
    def test_replay_poll_aggregation_preserves_interval_and_sample(self):
        clock = [0]

        class ReplayBuffer:
            def __init__(self, poll_interval=2.0):
                self.poll_interval = poll_interval

            def _wait_for_next_poll(self, partition_id, last_debug_time):
                clock[0] += round(self.poll_interval * 1e9)
                return last_debug_time

            def sample(self, global_steps, partition_id, batch_size):
                self._wait_for_next_poll(partition_id, 0)
                self._wait_for_next_poll(partition_id, 0)
                clock[0] += 30_000_000
                return (global_steps, batch_size)

        measure_replay_polls(ReplayBuffer)
        for interval in (2.0, 0.01):
            with self.subTest(interval=interval), \
                    patch("postsim.experiments.verl_probe.time.monotonic_ns", side_effect=lambda: clock[0]), \
                    patch("postsim.experiments.verl_probe.emit") as emit:
                self.assertEqual(ReplayBuffer(interval).sample(3, "train", 2), (3, 2))
                emit.assert_called_once()
                record = emit.call_args.kwargs
                self.assertEqual(record["poll_count"], 2)
                self.assertEqual(record["poll_interval_s"], interval)
                self.assertEqual(record["requested_sleep_ns"], round(interval * 2e9))
                self.assertEqual(record["poll_wait_ns"], round(interval * 2e9))
                self.assertEqual(record["elapsed_ns"], round(interval * 2e9) + 30_000_000)
                self.assertEqual(record["status"], "completed")

    def test_decorated_coroutine_span_includes_awaited_work(self):
        def decorated(function):
            @wraps(function)
            def wrapper(*args, **kwargs):
                return function(*args, **kwargs)
            return wrapper

        class Worker:
            @decorated
            async def transfer(self):
                await asyncio.sleep(0)
                raise ValueError("inside coroutine")

        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, POSTSIM_PROBE_DIR=root), \
                patch("postsim.experiments.verl_probe.memory_snapshot", return_value={}):
            wrap_method(Worker, "transfer", "transfer_weights")
            with self.assertRaisesRegex(ValueError, "inside coroutine"):
                asyncio.run(Worker().transfer())
            events = [json.loads(s) for s in next(Path(root).glob("*.jsonl")).read_text().splitlines()]
            self.assertEqual(events[-1]["status"], "failed")

    def test_timing_mode_avoids_hot_path_hooks_and_device_queries(self):
        with patch.dict(os.environ, POSTSIM_PROBE_MODE="timing", POSTSIM_GPU_UUIDS="would-query-device"), \
                patch("postsim.experiments.verl_probe.importlib.import_module", side_effect=AssertionError("No GPU query")):
            self.assertEqual(memory_snapshot(), {"torch_process": None, "nvml_devices": []})
            self.assertEqual(set(observed_targets()), {"verl.trainer.ppo.v1.trainer_base", "verl.trainer.ppo.v1.trainer_sync"})

    def test_setup_does_not_import_gpu_libraries_before_binding(self):
        code = ("import sys; from postsim.experiments.optimizer_transfer import local_shapes; "
                "from postsim.experiments.verl_probe import install_worker_probe; "
                "install_worker_probe(); assert 'torch' not in sys.modules; "
                "assert not any(x.startswith('verl.') for x in sys.modules)")
        with tempfile.TemporaryDirectory() as root:
            env = os.environ.copy()
            env.update(POSTSIM_PROBE_DIR=root, POSTSIM_PROBE_MODE="observe", CUDA_VISIBLE_DEVICES="")
            subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=30)

    def test_busy_device_and_more_than_four_are_rejected(self):
        for value in ("0,1,2,3,4", "1,1", "-1"):
            with self.assertRaises(ValueError):
                parse_gpus(value)
        with self.assertRaises(ValueError):
            require_idle([1], {1: {"pids": [123], "memory_used_mib": 32}})
        require_idle([1], {1: {"pids": [], "memory_used_mib": 32}})

    def test_sync_result_dispatch_attributes_and_nested_spans(self):
        class Worker:
            def inner(self, value):
                return value + 1

            def outer(self, value):
                return self.inner(value) * 2

        Worker.outer.dispatch_contract = {"mode": "one_to_all", "blocking": False}
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, POSTSIM_PROBE_DIR=root), \
                patch('postsim.experiments.verl_probe.memory_snapshot', return_value={}):
            wrap_method(Worker, "inner", "inner")
            wrap_method(Worker, "outer", "outer")
            self.assertEqual(Worker().outer(3), 8)
            self.assertEqual(Worker.outer.dispatch_contract, {"mode": "one_to_all", "blocking": False})
            records = [json.loads(x) for x in next(Path(root).glob('*.jsonl')).read_text().splitlines()]
            outer, inner = records[:2]
            self.assertEqual(inner['parent_span_id'], outer['span_id'])
            self.assertEqual([r['event'] for r in records], ['begin', 'begin', 'end', 'end'])

    def test_async_and_failed_calls_keep_their_behavior(self):
        class Worker:
            async def calculate(self, value):
                await asyncio.sleep(0)
                return value * 3

            def fail(self):
                raise MemoryError('original failure')

        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, POSTSIM_PROBE_DIR=root), \
                patch('postsim.experiments.verl_probe.memory_snapshot', return_value={}):
            wrap_method(Worker, "calculate", "async")
            wrap_method(Worker, "fail", "failed")
            self.assertEqual(asyncio.run(Worker().calculate(4)), 12)
            with self.assertRaisesRegex(MemoryError, 'original failure'):
                Worker().fail()
            records = [json.loads(x) for x in next(Path(root).glob('*.jsonl')).read_text().splitlines()]
            self.assertEqual(records[-1]['status'], 'failed')
            self.assertEqual(records[-1]['error'], 'MemoryError: original failure')

    def test_queue_metadata_reaches_worker_without_fetching_tensors(self):
        class BatchMeta:
            size = 16

            def __contains__(self, key):
                raise AssertionError("The observer must not fetch queue data")

        class Worker:
            def compute_log_prob(self, data):
                return data

        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, POSTSIM_PROBE_DIR=root), \
                patch('postsim.experiments.verl_probe.memory_snapshot', return_value={}):
            wrap_method(Worker, "compute_log_prob", "old_log_prob")
            batch = BatchMeta()
            self.assertIs(Worker().compute_log_prob(batch), batch)
            records = [json.loads(x) for x in next(Path(root).glob('*.jsonl')).read_text().splitlines()]
            self.assertEqual(records[-1]['status'], 'completed')
            self.assertEqual(records[-1]['metadata']['batch_size'], 16)
            self.assertEqual(records[-1]['metadata']['batch_type'], 'BatchMeta')

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires the optional verl measurement environment")
    def test_forward_metadata_accepts_tensordict_uid_lists(self):
        import torch
        from tensordict import TensorDict

        class Worker:
            def forward_step(self, micro_batch, forward_only=True):
                return "unchanged"

        batch = TensorDict({
            "input_ids": torch.nested.nested_tensor([torch.ones(3), torch.ones(5)], layout=torch.jagged),
            "uid": ["g", "g"],
            "loss_mask": torch.nested.nested_tensor([torch.tensor([0, 0, 1]),
                                                     torch.tensor([0, 0, 0, 1, 1])], layout=torch.jagged),
        }, batch_size=[2])
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, POSTSIM_PROBE_DIR=root), \
                patch("postsim.experiments.verl_probe.memory_snapshot", return_value={}):
            wrap_method(Worker, "forward_step", "physical_forward")
            self.assertEqual(Worker().forward_step(batch), "unchanged")
            metadata = json.loads(next(Path(root).glob("*.jsonl")).read_text().splitlines()[0])["metadata"]
        self.assertEqual(metadata["group_ids"], ["g", "g"])
        self.assertEqual(metadata["sequence_lengths"], [3, 5])
        self.assertEqual(metadata["response_lengths"], [1, 2])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires the optional verl measurement environment")
    def test_workload_capture_preserves_exact_lengths_and_sample_keys(self):
        import torch
        from types import SimpleNamespace

        data = {"prompts": torch.nested.nested_tensor([torch.ones(2), torch.ones(3)], layout=torch.jagged),
                "responses": torch.nested.nested_tensor([torch.ones(1), torch.ones(2)], layout=torch.jagged),
                "rm_scores": torch.tensor([[1., 0.], [0., 0.]])}
        queue = SimpleNamespace(kv_batch_get=lambda **kw: data)
        batch = SimpleNamespace(keys=["g_0_0", "g_1_0"], partition_id="train")
        with patch("postsim.experiments.verl_probe.emit") as emit, \
                patch("postsim.experiments.verl_probe.importlib.import_module", return_value=queue):
            capture_workload(SimpleNamespace(global_steps=1), batch)
        fields = emit.call_args.kwargs
        self.assertEqual(fields["round_id"], 0)
        self.assertEqual([(s["prompt_tokens"], s["output_tokens"], s["reward"]) for s in fields["samples"]],
                         [(2, 1, 1.), (3, 2, 0.)])
        self.assertEqual([s["sample_id"] for s in fields["samples"]], batch.keys)
        self.assertEqual({s["group_id"] for s in fields["samples"]}, {"g"})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires the optional verl measurement environment")
    def test_optimizer_state_is_created_by_real_step_and_counted_locally(self):
        import torch
        from types import SimpleNamespace

        class Engine:
            engine_config = SimpleNamespace(forward_only=False)
            mode = "train"
            is_param_offload_enabled = False
            is_optimizer_offload_enabled = True
            _uses_fsdp2_cpu_offload_policy = False

            def __init__(self):
                self.module = torch.nn.Linear(3, 2, bias=False)
                self.optimizer = torch.optim.Adam(self.module.parameters())

            def optimizer_step(self):
                self.optimizer.step()
                return "original result"

        engine = Engine()
        self.assertEqual(engine_state_snapshot(engine)["optimizer"], [])
        next(engine.module.parameters()).grad = torch.ones((2, 3))
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, POSTSIM_PROBE_DIR=root), \
                patch('postsim.experiments.verl_probe.memory_snapshot', return_value={}):
            wrap_method(Engine, "optimizer_step", "optimizer_step")
            self.assertEqual(engine.optimizer_step(), "original result")
            records = [json.loads(x) for x in next(Path(root).glob('*.jsonl')).read_text().splitlines()]
            self.assertEqual(records[0]["engine_state"]["optimizer"], [])
            states = records[1]["engine_state"]["optimizer"]
            self.assertEqual({s["kind"] for s in states}, {"step", "exp_avg", "exp_avg_sq"})
            self.assertEqual(sum(s["local_payload_bytes"] for s in states), 52)


if __name__ == '__main__':
    unittest.main()
