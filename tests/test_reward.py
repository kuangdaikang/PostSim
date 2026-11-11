"""Frozen reward lifecycle on native backends and the shared synchronous clock."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from fixtures import ASTRA, BINARY, CONTROL_PRESETS_NS, ROOT, SERVING, prepared_task
from postsim.backends.astra import NativeAstraBackend
from postsim.backends.llmservingsim import LLMServingSimInference
from postsim.backends.simai import SimAISimulation
from postsim.backends.simai_dag import SimAIDagBackend
from postsim.backends.synchronous import SynchronousBackends
from postsim.configuration import prepare_reward_inputs, prepare_sync_inputs
from postsim.contracts import Command, OutcomePlan, Request
from postsim.reward import NeuralReward
from postsim.state import StorageLedger


@unittest.skipUnless(ASTRA.is_file() and BINARY.is_file() and importlib.util.find_spec("chakra"),
                     "Requires native serving ASTRA and training SimAI")
class RewardTests(unittest.TestCase):
    def test_two_rounds_restore_and_return_frozen_weights_on_the_common_clock(self):
        task = prepared_task()
        task["model_config"].update(max_position_embeddings=128, torch_dtype="bfloat16")
        task["reward_model_name"] = "postsim-test/tiny-scalar-reward"
        task["reward_model_config"] = task["model_config"]
        task["training"]["controller"]["reward_model"] = {
            "model_name": task["reward_model_name"], "model_config": task["model_config"],
            "rollout": {"engine_kwargs": {}, "tensor_model_parallel_size": 2, "data_parallel_size": 1,
                "max_num_seqs": 4, "max_num_batched_tokens": 8, "gpu_memory_utilization": .0001,
                "enable_chunked_prefill": True, "dtype": "bfloat16", "seed": 42}}
        hardware = json.loads((ROOT / "configs/hardware/h200_nvl_nv6_2gpu.json").read_text())
        class Layers:
            source = "Explicit synthetic scalar inference, not measured performance"
            def __call__(self, layer, config, tp, batch):
                return 100
            def report(self):
                return {"synthetic": True}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            prepare_sync_inputs(hardware, task, output)
            settings = prepare_reward_inputs(hardware, task, output)
            inference = LLMServingSimInference(SERVING, settings, output / "reward", cost_provider=Layers(),
                host_delays_ns=CONTROL_PRESETS_NS["generation"])
            policy_native = NativeAstraBackend(SERVING, output / "policy_backend", ranks=2)
            training = SimAIDagBackend(SimAISimulation(BINARY, network_backend="flowsim"),
                output / "physical_topology.txt", output / "network.conf", output / "training",
                transfer_resources=hardware["transfer_resources"])
            backend = SynchronousBackends(policy_native, training_backend=training)
            reward_native = NativeAstraBackend(SERVING, output / "reward_backend", ranks=2, configs=inference.configs)
            inference.backend = backend
            reward = NeuralReward(inference, reward_native, backend, hardware["transfer_paths"],
                                  CONTROL_PRESETS_NS["management"])
            storage = StorageLedger({"cpu:0": hardware["cpu"]["memory_capacity_bytes"],
                                     **{f"gpu:{rank}": inference.capacity_bytes for rank in inference.ranks}})
            for rank in inference.ranks:
                view = f"policy_static:r{rank}"
                storage.allocate(view, f"gpu:{rank}", 4096)
                storage.bind(view, view)
            for allocation in reward.initial_allocations():
                storage.allocate(allocation["id"], allocation["device"], allocation["bytes"])
                for view in allocation["views"]:
                    storage.bind(view, allocation["id"])
            reward.attach_storage(storage)
            policy_before = {key: vars(storage.allocations[key]).copy() for key in storage.allocations
                             if key.startswith("policy_static:")}
            ends = []
            try:
                for round_id in range(2):
                    outcomes = tuple(OutcomePlan(Request(f"s{index}", f"g{index // 2}", round_id, 4, 0),
                                                 4 + index * 2, "fixed workload") for index in range(4))
                    command = Command(f"round{round_id}.score", "score", round_id,
                                      tuple(row.request.sample_id for row in outcomes), 0)
                    plan, = reward.prepare(command, outcomes, {})
                    completion = reward.execute(plan, outcomes)
                    self.assertEqual(completion.end_ns, backend.now_ns)
                    self.assertGreater(completion.end_ns, completion.start_ns)
                    ends.append(completion.end_ns)
                    self.assertIs(backend.event_backend, policy_native)
                    self.assertEqual(policy_native.now_ns, 0)
                    for rank in inference.ranks:
                        self.assertIn(f"reward_backup:r{rank}", storage.views)
                        self.assertNotIn(f"reward_weights:r{rank}", storage.views)
                        self.assertNotIn(f"reward_kv:r{rank}", storage.views)
                    if round_id == 0:
                        with backend.external_phase() as advance:
                            advance(12345)
                self.assertGreater(ends[1], ends[0])
                self.assertEqual(backend.now_ns, training.now_ns + reward_native.now_ns + 12345)
                records = reward.report()["records"]
                self.assertEqual([row["stage"] for row in records], ["wake", "classify", "sleep"] * 2)
                self.assertTrue(all(left["end_ns"] <= right["start_ns"] for left, right in zip(records, records[1:])))
                self.assertEqual(sum(row.get("transfer_bytes", 0) for row in records),
                                 2 * 2 * len(inference.ranks) * inference.weight_bytes)
                for rank in inference.ranks:
                    self.assertGreater(reward.round_peak_bytes["0"][f"gpu:{rank}"],
                                       4096 + inference.weight_bytes)
                result = inference.report()
                self.assertEqual(len(result["requests"]), 8)
                self.assertEqual(result["generated_tokens"], 0)
                self.assertTrue(all("output_tokens" not in row and "ttft_ns" not in row for row in result["requests"]))
                self.assertTrue(all(item["final_kv_used_blocks"] == 0 for item in result["memory"]["instances"]))
                self.assertFalse(any("optimizer" in name or "exp_avg" in name for name in storage.views))
                self.assertEqual({key: vars(storage.allocations[key]).copy() for key in policy_before}, policy_before)
                self.assertFalse(any(allocation.readers or allocation.writer for allocation in storage.allocations.values()))
            finally:
                reward_native.close()
                backend.close()
