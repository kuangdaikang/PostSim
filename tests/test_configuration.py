"""PostSim prepares the task and training hardware; serving inherits native defaults."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from postsim.configuration import policy_rank_count, prepare_reward_inputs, prepare_sync_inputs, prepare_task
from postsim.interconnect import interconnect_inputs
from postsim.workload import Workload
from postsim.workflow import SyncRL
from postsim.state import VersionState
from fixtures import prepared_task


ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.hardware = json.loads((ROOT / "configs/hardware/h200_nvl_nv6_2gpu.json").read_text())
        self.task = prepared_task()

    def test_reward_inputs_use_independent_scalar_model_and_native_budget(self):
        from postsim.backends.reward_config import scalar_reward_config
        task = self.task
        task["training"]["controller"]["reward_model"] = {
            "model_name": "Qwen/reward", "model_config": scalar_reward_config(task["model_config"]),
            "vision_encoder_budget": None,
            "rollout": {"tensor_model_parallel_size": 2, "data_parallel_size": 1,
                "gpu_memory_utilization": 0.17, "max_num_seqs": 8, "max_num_batched_tokens": 64,
                "enable_chunked_prefill": True, "dtype": "bfloat16", "seed": 7, "engine_kwargs": {}}}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            _, actor = prepare_sync_inputs(self.hardware, task, output)
            reward = prepare_reward_inputs(self.hardware, task, output)
            self.assertEqual(reward["task"], "classify")
            self.assertEqual(reward["gpu_memory_utilization"], 0.17)
            self.assertEqual(reward["cudagraph"]["mode"], "NONE")
            self.assertNotEqual(reward["cluster_config"], actor["cluster_config"])
            cluster = json.loads(Path(reward["cluster_config"]).read_text())
            self.assertEqual(cluster["physical_network"]["rank_to_node"], [0, 1])
            model = json.loads((Path(reward["model_config_root"]) / "reward/Qwen/reward.json").read_text())
            self.assertEqual((model["postsim_task"], model["num_labels"], model["head_pooling"]),
                             ("classify", 1, "LAST"))
            self.assertNotIn("postsim_task", task["model_config"])

    def test_machine_change_reaches_both_backends_and_shared_capacity(self):
        hardware = self.hardware
        hardware["gpu"].update(name="hypothetical GPU", memory_capacity_bytes=96 * 2**30,
                               memory_bandwidth_bytes_per_s=3e12, compute_capability=8.0)
        hardware["cpu"].update(memory_capacity_bytes=256 * 2**30, memory_bandwidth_bytes_per_s=80e9)
        hardware["interconnect"]["simccl_preset"] = "A100"
        for edge in hardware["interconnect"]["links"]:
            edge.update(bandwidth_bytes_per_s=40e9, latency_ns=60)
        hardware["transfer_resources"] = {"host": {"bandwidth_bytes_per_s": 32e9, "latency_ns": 100}}
        hardware["transfer_paths"] = {"0": ["host"], "1": ["host"]}
        hardware["simai"]["network"]["PACKET_PAYLOAD_SIZE"] = 4096
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs = output / "inputs"
            inputs.mkdir()
            task = dict(self.task)
            prepared = task.pop("training")
            task["verl"] = {"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1}
            for key in ("model_config", "workload"):
                (inputs / f"{key}.json").write_text(json.dumps(task[key]))
                task[key] = f"{key}.json"
            path = inputs / "task.json"
            path.write_text(json.dumps(task))
            with patch("postsim.configuration.VerlFSDP2Source.generate_task", return_value=prepared) as generate:
                normalized = prepare_task(path, 2, output, verl_repository=ROOT / "related_work_code/verl",
                                          verl_python=Path("/usr/bin/python3"))
            self.assertEqual(generate.call_args.args[0]["workload"], self.task["workload"])
            self.assertEqual(generate.call_args.args[0]["model_config"], self.task["model_config"])
            self.assertEqual(generate.call_args.args[1:], (2, output / "verl"))
            self.assertEqual(normalized["training"], prepared)
            source, settings = prepare_sync_inputs(hardware, normalized, output)
            cluster = json.loads((output / "physical_cluster.json").read_text())
            node = cluster["nodes"][0]
            instance = node["instances"][0]
            self.assertEqual(cluster["physical_network"], {
                "nodes": hardware["interconnect"]["nodes"],
                "links": hardware["interconnect"]["links"], "rank_to_node": [0, 1]})
            self.assertEqual((output / "physical_topology.txt").read_text(),
                             "2 2 0 0 1 A100\n0 1 320Gbps 60ns 0\n")
            for key in ("link_bw", "link_latency", "collective_links", "endpoint_delay_ns"):
                self.assertNotIn(key, cluster)
            self.assertNotIn("endpoint_delay_ns", settings)
            self.assertEqual(instance["hardware"], "hypothetical GPU")
            self.assertEqual(instance["npu_mem"], {"mem_size": 96, "mem_bw": 3000, "mem_latency": 0})
            self.assertEqual(node["cpu_mem"], {"mem_size": 256, "mem_bw": 80, "mem_latency": 0})
            self.assertEqual(source["transfer_paths"], hardware["transfer_paths"])
            self.assertIn("PACKET_PAYLOAD_SIZE 4096\n", (output / "network.conf").read_text())
            architecture = json.loads((Path(settings["model_config_root"]) /
                                       (self.task["model_name"] + ".json")).read_text())
            self.assertEqual(architecture, self.task["model_config"])
            self.assertEqual(source["model"]["layers"], architecture["num_hidden_layers"])
            normalized["training"]["publication"]["tensor_parallel_size"] = 1
            _, settings = prepare_sync_inputs(hardware, normalized, output)
            replicas = json.loads((output / "physical_cluster.json").read_text())["nodes"][0]
            self.assertEqual(replicas["num_instances"], 2)
            self.assertEqual([item["num_npus"] for item in replicas["instances"]], [1, 1])
            self.assertEqual(settings["routing_seed"], normalized["training"]["controller"]["routing_seed"])

    def test_fixed_media_spans_reach_generation_without_functional_pixels(self):
        sample = dict(sample_id="s0", group_id="g0", prompt_tokens=20, output_tokens=4,
            media=[dict(media_id="video0", kind="video", grid_thw=[2, 4, 4],
                        token_spans=[[2, 4], [9, 4]])])
        second = dict(sample, sample_id="s1")
        entry = dict(samples=[sample, second], training={"epochs": [[["s0", "s1"]]]})
        work = Workload([entry])
        requests = SyncRL(work).requests(VersionState())
        self.assertEqual(requests[0].media[0].grid_thw, (2, 4, 4))
        self.assertEqual(requests[0].media[0].token_spans, ((2, 4), (9, 4)))
        self.assertEqual(work.resolve(requests[0]).output_tokens, 4)
        sample["media"][0]["token_spans"] = [[2, 4], [5, 4]]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            Workload([entry])

    def test_planning_reserves_a_world_replica_outside_the_policy_pool(self):
        self.hardware["gpu_count"] = 3
        self.hardware["interconnect"] = json.loads(
            (ROOT / "configs/hardware/h200_nvl_uniform_3gpu.json").read_text())["interconnect"]
        self.hardware["transfer_paths"]["2"] = ["pcie_gpu7"]
        world = json.loads((ROOT / "configs/models/architectures/ivideogpt_bair_64_act_cond.json").read_text())
        self.task["planning"] = {"world_model_ranks": [2], "world_model": world}
        self.task["model_config"] = {"model_type": "qwen3_vl", "text_config": self.task["model_config"],
                                     "vision_config": {"in_channels": 3, "patch_size": 16,
                                                       "temporal_patch_size": 2, "spatial_merge_size": 2}}
        self.task["training"]["controller"]["vision_encoder_budget"] = {
            "compute_tokens": 16, "cache_tokens": 16, "source": "synthetic placement fixture"}
        for entry in self.task["workload"]["rounds"]:
            entry["planning"] = [{"sample_ids": [sample["sample_id"] for sample in entry["samples"]],
                                  "world_calls": []}]
        self.assertEqual(policy_rank_count(self.task, 3), 2)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            raw = dict(self.task)
            prepared = raw.pop("training")
            raw["verl"] = {}
            raw["planning"] = dict(raw["planning"], world_model="world.json")
            (output / "world.json").write_text(json.dumps(world))
            path = output / "task.json"
            path.write_text(json.dumps(raw))
            with patch("postsim.configuration.VerlFSDP2Source.generate_task", return_value=prepared) as generate:
                task = prepare_task(path, 3, output, verl_repository=ROOT / "related_work_code/verl",
                                    verl_python=Path("/usr/bin/python3"))
            self.assertEqual(generate.call_args.args[1], 2)
            self.assertEqual(task["planning"]["world_model"], world)
            self.assertEqual(generate.call_args.args[0]["planning"]["world_model"], world)
            source, _ = prepare_sync_inputs(self.hardware, task, output)
            self.assertEqual(set(source["transfer_paths"]), {"0", "1"})
            self.assertEqual((output / "physical_topology.txt").read_text().splitlines()[0], "3 3 0 0 3 H100")
            cluster = json.loads((output / "physical_cluster.json").read_text())
            self.assertEqual(cluster["physical_network"], {
                "nodes": self.hardware["interconnect"]["nodes"],
                "links": self.hardware["interconnect"]["links"], "rank_to_node": [0, 1]})
            self.assertEqual([node["id"] for node in cluster["physical_network"]["nodes"]], [0, 1, 2])
            node = cluster["nodes"][0]
            self.assertEqual(sum(instance["num_npus"] for instance in node["instances"]), 2)
        self.task["planning"]["world_model_ranks"] = [1]
        with self.assertRaisesRegex(ValueError, "prefix"):
            policy_rank_count(self.task, 3)

    def test_planning_requires_an_explicit_world_architecture(self):
        task = dict(self.task)
        task.pop("training")
        task["planning"] = {"world_model_ranks": [2]}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            path = output / "task.json"
            path.write_text(json.dumps(task))
            with self.assertRaisesRegex(ValueError, "explicit world_model architecture"):
                prepare_task(path, 3, output, verl_repository=ROOT / "related_work_code/verl",
                             verl_python=Path("/usr/bin/python3"))
            world = json.loads((ROOT / "configs/models/architectures/ivideogpt_bair_64_act_cond.json").read_text())
            for field in ("action_dimensions", "generation"):
                task["planning"]["world_model"] = {key: value for key, value in world.items() if key != field}
                path.write_text(json.dumps(task))
                with self.assertRaisesRegex(ValueError, "action dimensions and generation settings"):
                    prepare_task(path, 3, output, verl_repository=ROOT / "related_work_code/verl",
                                 verl_python=Path("/usr/bin/python3"))

    def test_old_serving_and_generation_overrides_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            legacy = output / "expanded.json"
            legacy.write_text(json.dumps(self.task))
            with self.assertRaisesRegex(ValueError, "generated at runtime"):
                prepare_task(legacy, 2, output, verl_repository=ROOT / "related_work_code/verl",
                             verl_python=Path("/usr/bin/python3"))
            self.hardware["serving_communication"] = {"endpoint_delay_ns": 1300}
            with self.assertRaisesRegex(ValueError, "serving_communication"):
                prepare_sync_inputs(self.hardware, self.task, output)
            del self.hardware["serving_communication"]
            self.task["generation"]["cluster_config"] = "stale_h200_cluster.json"
            with self.assertRaisesRegex(ValueError, "generation fields"):
                prepare_sync_inputs(self.hardware, self.task, output)


class InterconnectTests(unittest.TestCase):
    def test_direct_graphs_and_two_switch_domains_preserve_individual_links(self):
        for ranks in (2, 3, 4, 8):
            graph = {"simccl_preset": "H100", "gpus_per_server": ranks,
                     "nodes": [{"id": rank, "kind": "gpu"} for rank in range(ranks)],
                     "links": [{"source": source, "target": target,
                                "bandwidth_bytes_per_s": 90e9, "latency_ns": 25}
                               for source in range(ranks) for target in range(source + 1, ranks)]}
            native, normalized = interconnect_inputs(ranks=ranks, interconnect=graph)
            self.assertEqual(native.splitlines()[0], f"{ranks} {ranks} 0 0 {len(graph['links'])} H100")
            self.assertEqual(normalized, graph)
        graph = {"simccl_preset": "H100", "gpus_per_server": 2,
                 "nodes": [{"id": rank, "kind": "gpu"} for rank in range(4)]
                          + [{"id": 4, "kind": "nvswitch"}, {"id": 5, "kind": "nvswitch"},
                             {"id": 6, "kind": "switch"}],
                 "links": [{"source": rank, "target": 4 + rank // 2,
                            "bandwidth_bytes_per_s": 90e9, "latency_ns": 25} for rank in range(4)]
                          + [{"source": node, "target": 6, "bandwidth_bytes_per_s": 10e9,
                              "latency_ns": 200} for node in (4, 5)]}
        native, normalized = interconnect_inputs(ranks=4, interconnect=graph)
        self.assertEqual(native.splitlines()[:2], ["7 2 2 1 6 H100", "4 5 6"])
        self.assertIn("0 4 720Gbps 25ns 0\n", native)
        self.assertIn("4 6 80Gbps 200ns 0\n", native)
        self.assertEqual(normalized, graph)
        graph["links"].append(dict(graph["links"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            interconnect_inputs(ranks=4, interconnect=graph)
        graph["links"].pop()
        graph["gpus_per_server"] = 4
        with self.assertRaisesRegex(ValueError, "one NVSwitch"):
            interconnect_inputs(ranks=4, interconnect=graph)


if __name__ == "__main__":
    unittest.main()
