"""One full CPU-only migration run; synthetic model, no accuracy claim."""
import importlib.util
import contextlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from postsim.cli import main
from fixtures import CONTROL_PRESETS_NS
from fixtures import ASTRA, BINARY, ROOT, add_forwards, publication_source


def synthetic_llama_source():
    source = publication_source()
    hidden, intermediate, vocab, heads, kv_heads, dim = 256, 512, 128, 4, 2, 64
    for unit in source["model"]["units"]:
        tensors = []
        for tensor in unit["tensors"]:
            name = tensor["name"]
            if name.endswith(("q_norm.weight", "k_norm.weight")):
                continue
            if name in ("model.embed_tokens.weight", "lm_head.weight"):
                shape = (vocab, hidden)
            elif name.endswith("q_proj.weight"):
                shape = (heads * dim, hidden)
            elif name.endswith(("k_proj.weight", "v_proj.weight")):
                shape = (kv_heads * dim, hidden)
            elif name.endswith("o_proj.weight"):
                shape = (hidden, heads * dim)
            elif name.endswith(("gate_proj.weight", "up_proj.weight")):
                shape = (intermediate, hidden)
            elif name.endswith("down_proj.weight"):
                shape = (hidden, intermediate)
            else:
                shape = (hidden,)
            tensors.append(dict(name=name, shape=shape, shard_shape=(shape[0] // 2, *shape[1:]),
                                local_shapes=[(shape[0] // 2, *shape[1:])] * 2))
        unit.update(tensors=tensors, parameters=len(tensors), numel=sum(math.prod(t["shape"]) for t in tensors))
        unit["shard_numel"] = unit["numel"] // 2
        unit["local_numel"] = [unit["shard_numel"]] * 2
    source["model"].update(model_type="llama", qk_norm=False, tie_word_embeddings=False,
        hidden_size=hidden, intermediate_size=intermediate, vocab_size=vocab,
        attention_heads=heads, kv_heads=kv_heads, head_dim=dim,
        parameters=sum(unit["numel"] for unit in source["model"]["units"]))
    source["model"]["head"]["out_features"] = vocab
    source["model"]["parameter_order"] = [name for name in source["model"]["parameter_order"]
                                          if not name.endswith(("q_norm.weight", "k_norm.weight"))]
    source["publication"]["bucket_bytes"] = 128 * 1024
    return add_forwards(source)


@unittest.skipUnless(BINARY.is_file() and ASTRA.is_file() and importlib.util.find_spec("chakra"),
                     "Requires native SimAI, serving ASTRA and Chakra")
class PortableGRPOTests(unittest.TestCase):
    def test_existing_h200_baselines_execute_complete_a100_llama_without_target_operator_profile(self):
        for network in ("ns3", "flowsim"):
            with self.subTest(network=network):
                self._check_complete_grpo(network)

    def _check_complete_grpo(self, network):
        import yaml

        sys.path.insert(0, str(ROOT / "related_work_code/llmservingsim"))
        try:
            from serving.core import hardware_defaults
        finally:
            sys.path.pop(0)
        source = synthetic_llama_source()
        model = source["model"]
        profile = ROOT / "profiles"
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            samples = [{"sample_id": sample, "group_id": f"g{rank['rank']}", "prompt_tokens": 4,
                        "output_tokens": batch["tokens"] - 4}
                       for rank in source["steps"][0]["ranks"] for micro, batch in enumerate(rank["micro_batches"])
                       for sample in batch["sample_ids"]]
            workload = {"rounds": [{"samples": samples,
                        "training": {"epochs": [[[sample["sample_id"] for sample in samples]]]}}]}
            model_name = "postsim-test/synthetic-llama-1layer"
            hf_config = {"model_type": "llama", "architectures": ["LlamaForCausalLM"],
                         "hidden_size": model["hidden_size"], "intermediate_size": model["intermediate_size"],
                         "num_hidden_layers": model["layers"], "num_attention_heads": model["attention_heads"],
                         "num_key_value_heads": model["kv_heads"], "head_dim": model["head_dim"],
                         "vocab_size": model["vocab_size"], "tie_word_embeddings": False,
                         "hidden_act": "silu", "torch_dtype": "bfloat16", "max_position_embeddings": 4096,
                         "attention_bias": False, "mlp_bias": False, "attention_dropout": 0.0}
            hardware = json.loads((ROOT / "configs/hardware/h200_nvl_nv6_2gpu.json").read_text())
            if network == "flowsim":
                hardware["simai"].pop("network_backend")  # Formal entry defaults to flow-level execution.
            else:
                hardware["simai"]["network_backend"] = network
            hardware["gpu"] = json.loads((profile / "hardware/a100_sxm_80gb.json").read_text())
            hardware["gpu"].update(memory_capacity_bytes=80 * 2**30, memory_latency_ns=0, compute_capability=8.0)
            hardware["cpu"]["memory_capacity_bytes"] = 16 * 2**30
            hardware["interconnect"]["simccl_preset"] = "A100"
            for edge in hardware["interconnect"]["links"]:
                edge.update(bandwidth_bytes_per_s=40e9, latency_ns=50)
            communication = {"link_bw": {"value": 40e9 / 2**30, "source": "assumed"},
                             "link_latency": {"value": 50, "source": "assumed"},
                             "endpoint_delay_ns": {"value": 1300, "source": "assumed"},
                             "collective_scope": {"ranks": 2, "endpoint_delay_ns": 1300},
                             "collective_links": {
                                 "all_reduce": {"link_bw": {"value": 25, "source": "assumed"},
                                                "link_latency": {"value": 300, "source": "assumed"}},
                                 "all_gather": {"link_bw": {"value": 20, "source": "assumed"},
                                                "link_latency": {"value": 500, "source": "assumed"}}}}
            native_perf = directory / "native_perf"
            hardware_yaml = native_perf / hardware["gpu"]["name"] / "hardware.yaml"
            hardware_yaml.parent.mkdir(parents=True)
            hardware_yaml.write_text(json.dumps({"hardware": hardware["gpu"]["name"],
                                                 "defaults": communication}))
            hardware["transfer_resources"] = {
                "host": {"bandwidth_bytes_per_s": 32e9, "latency_ns": 100},
                **{f"pcie{r}": {"bandwidth_bytes_per_s": 32e9, "latency_ns": 100} for r in range(2)}}
            hardware["transfer_paths"] = {str(r): ["host", f"pcie{r}"] for r in range(2)}
            hardware["limitations"] = ["Synthetic test machine and link, not measured A100 parameters"]
            task = {"scope": "Existing H200 baselines scaled to A100; synthetic one-layer Llama CPU integration",
                    "model_name": model_name, "model_config": hf_config,
                    "verl": {"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1},
                    "generation": {"max_num_seqs": 4, "max_num_batched_tokens": 32,
                                   "gpu_memory_utilization": 0.0001, "block_size": 16,
                                   "enable_chunked_prefill": True, "long_prefill_token_threshold": 0,
                                   "reserve_full_isl": True, "async_scheduling": True,
                                   "dtype": "bfloat16", "kv_cache_dtype": "bfloat16",
                                   "cudagraph": {"mode": "FULL_AND_PIECEWISE"}},
                    "sampling": {"temperature": 0.7, "top_k": 20, "top_p": 0.8,
                                 "logprobs": 0, "logprobs_mode": "processed_logprobs"},
                    "workload": workload}
            output = directory / "run"
            (directory / "hardware.json").write_text(json.dumps(hardware))
            (directory / "model.json").write_text(json.dumps(task))
            unrelated = directory / "unrelated_profiles"
            bad_profile = unrelated / hardware["gpu"]["name"] / "hardware.yaml"
            bad_profile.parent.mkdir(parents=True)
            bad_profile.write_text("invalid: [yaml\n")

            def native_profile_root():
                self.assertNotIn("LLMSERVINGSIM_PROFILE_ROOT", os.environ)
                return str(native_perf)

            with contextlib.redirect_stdout(io.StringIO()), \
                    patch("postsim.configuration.VerlFSDP2Source.generate_task", return_value=source) as prepare, \
                    patch.object(hardware_defaults, "_perf_root", side_effect=native_profile_root), \
                    patch.dict(os.environ, {
                    "LLMSERVINGSIM_PROFILE_ROOT": str(unrelated),
                    "LLMSERVINGSIM_MODEL_CONFIG_ROOT": str(unrelated)}):
                status = main(["run", "--hardware", str(directory / "hardware.json"),
                               "--model", str(directory / "model.json"), "--output", str(output)])
                self.assertEqual(os.environ["LLMSERVINGSIM_PROFILE_ROOT"], str(unrelated))
            prepare.assert_called_once()
            self.assertEqual(prepare.call_args.args[0]["model_config"], hf_config)
            self.assertEqual(prepare.call_args.args[1:], (2, output / "verl"))
            self.assertEqual(status, 0)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["status"], "completed", summary["diagnosis"])
            native_summaries = list((output / "training").glob("run_*/summary.json"))
            self.assertTrue(native_summaries)
            self.assertTrue(all(json.loads(path.read_text())["network_backend"] == network
                                for path in native_summaries))
            self.assertEqual(summary["completed_rounds"], 1)
            self.assertEqual(summary["versions"]["training_version"], 1)
            self.assertEqual(summary["versions"]["published_version"], 1)
            self.assertEqual(summary["generation"]["generated_tokens"], 24)
            self.assertTrue(all(item["final_kv_used_blocks"] == 0
                                for item in summary["generation"]["memory"]["instances"]))
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["timing"]["total_ns"], summary["total_ns"])
            self.assertEqual(report["throughput"]["whole_run"]["output_tokens"], 24)
            self.assertEqual(report["capacity"]["status"], "passed")
            self.assertEqual(report["kv_cache"]["instances"][0]["final_used_blocks"], 0)
            self.assertEqual(report["work"]["generation"]["status"], "available")
            self.assertTrue(report["work"]["generation"]["by_rank"]["0"]["collective_payload_bytes"])
            self.assertFalse(summary["generation"]["accuracy_validated"])
            self.assertGreater(summary["generation"]["cost_model"]["lookup_counts"]["scaled"], 0)
            self.assertGreater(summary["generation"]["cost_model"]["execution_mode_lookups"]["cuda_graph_reference"], 0)
            self.assertTrue(any(batch["cudagraph_mode"] for batch in summary["generation"]["batches"]))
            coverage = json.loads((output / "cost_coverage.json").read_text())
            self.assertFalse(coverage["missing"])
            self.assertTrue(all(row["kind"] == "scaled" for row in coverage["covered"]))
            self.assertTrue(any(row["extrapolated"] for row in coverage["covered"]))
            events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
            roles = [event["command"]["role"] for event in events if event["event"] == "completed"]
            self.assertEqual(set(roles), {"generate", "sleep", "score", "old_log_prob", "reference",
                                         "advantage", "update", "publish"})
            self.assertEqual(len(roles), 8)
            advantage, = [event["completion"] for event in events
                          if event["event"] == "completed" and event["command"]["role"] == "advantage"]
            self.assertEqual(advantage["end_ns"] - advantage["start_ns"], CONTROL_PRESETS_NS["advantage"])
            score, = [event["completion"] for event in events
                      if event["event"] == "completed" and event["command"]["role"] == "score"]
            self.assertEqual(score["end_ns"] - score["start_ns"], CONTROL_PRESETS_NS["rule_score"])
            self.assertEqual([event["time_ns"] for event in events], sorted(event["time_ns"] for event in events))
            preparation = [event for event in events
                           if event["event"] == "node_complete"
                           and event["operation_id"].rsplit("/", 1)[-1] in CONTROL_PRESETS_NS["preparation"]]
            self.assertFalse(any(event.get("operation_id", "").endswith("/prepare_buffers") for event in events))
            starts = {event["operation_id"]: event["time_ns"] for event in events if event["event"] == "node_start"}
            for transaction, duration in CONTROL_PRESETS_NS["preparation"].items():
                nodes = [event for event in preparation if event["operation_id"].endswith("/" + transaction)]
                self.assertTrue(nodes, transaction)
                if transaction.startswith("optimizer_"):
                    self.assertEqual(len(nodes), 2)  # One optimizer step, two parallel ranks.
                for event in nodes:
                    self.assertEqual(event["time_ns"] - starts[event["operation_id"]], duration)
            sleep, = [event["completion"] for event in events
                      if event["event"] == "completed" and event["command"]["role"] == "sleep"]
            self.assertEqual(sleep["end_ns"] - sleep["start_ns"], CONTROL_PRESETS_NS["management"]["sleep"])
            runtime = json.loads((output / "config.json").read_text())
            self.assertEqual(runtime["model"]["training"], json.loads(json.dumps(source)))
            self.assertEqual((output / "physical_topology.txt").read_text(),
                             "2 2 0 0 1 A100\n0 1 320Gbps 50ns 0\n")
            physical_cluster = json.loads((output / "physical_cluster.json").read_text())
            for key in ("link_bw", "link_latency", "collective_links", "endpoint_delay_ns"):
                self.assertNotIn(key, physical_cluster)
            serving_network = yaml.safe_load((output / "backend/network.yml").read_text())
            graph = serving_network["physical_network"]
            self.assertEqual(graph["rank_to_node"], [0, 1])
            self.assertEqual(graph["nodes"], hardware["interconnect"]["nodes"])
            edge, = graph["links"]
            self.assertEqual((edge["source"], edge["target"]), (0, 1))
            self.assertEqual(edge["bandwidth_bytes_per_s"], 40e9)
            self.assertEqual(edge["latency_ns"], 50)
            for operation, settings in communication["collective_links"].items():
                override = edge["collective_overrides"][operation]
                self.assertEqual(override["bandwidth_bytes_per_s"], settings["link_bw"]["value"] * 2**30)
                self.assertEqual(override["latency_ns"], settings["link_latency"]["value"])
            self.assertNotIn("collective_networks", serving_network)
            serving_system = json.loads((output / "backend/system.json").read_text())
            self.assertEqual(serving_system["endpoint-delay"], 1300)
            self.assertEqual(runtime["transition_costs"]["duration_ns"], CONTROL_PRESETS_NS["management"])
            self.assertEqual(runtime["cpu_vmm_preset"]["duration_ns"], CONTROL_PRESETS_NS)
            views = summary["storage"]["views"]
            self.assertFalse(any(name.endswith((":copy_input", ":local", ":full", ":bucket")) for name in views))
            self.assertTrue(any(name.startswith("reference:") for name in views))
            self.assertTrue(any(":exp_avg:" in name for name in views))
            self.assertFalse((directory / "profiles").exists())


if __name__ == "__main__":
    unittest.main()
