"""One full CPU-only migration run; synthetic model, no accuracy claim."""
import importlib.util
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from postsim.cli import main
from postsim.grpo import CPU_VMM_PRESETS_NS
from test_policy import add_forwards
from test_publication import publication_source
from test_simai_simulation import ASTRA, BINARY, ROOT, SERVING, inputs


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
            tensors.append(dict(name=name, shape=shape, shard_shape=(shape[0] // 2, *shape[1:])))
        unit.update(tensors=tensors, parameters=len(tensors), numel=sum(math.prod(t["shape"]) for t in tensors))
        unit["shard_numel"] = unit["numel"] // 2
    source["model"].update(model_type="llama", qk_norm=False, tie_word_embeddings=False,
        hidden_size=hidden, intermediate_size=intermediate, vocab_size=vocab,
        attention_heads=heads, kv_heads=kv_heads, head_dim=dim,
        parameters=sum(unit["numel"] for unit in source["model"]["units"]))
    source["model"]["parameter_order"] = [name for name in source["model"]["parameter_order"]
                                          if not name.endswith(("q_norm.weight", "k_norm.weight"))]
    source["publication"]["bucket_bytes"] = 128 * 1024
    return add_forwards(source)


@unittest.skipUnless(BINARY.is_file() and ASTRA.is_file() and importlib.util.find_spec("chakra"),
                     "Requires native SimAI, serving ASTRA and Chakra")
class PortableGRPOTests(unittest.TestCase):
    def test_existing_h200_baselines_execute_complete_a100_llama_without_target_profile(self):
        source = synthetic_llama_source()
        model = source["model"]
        profile = ROOT / "profiles"
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            inputs(directory, ranks=2)
            # Virtual fabric, with an A100 SimCCL preset. Both adapters describe
            # a 40 GB/s path: two 25 ns switch links versus one 50 ns abstraction.
            topology = directory / "topology.txt"
            topology.write_text(topology.read_text().replace(" H100\n", " A100\n").replace("2880Gbps", "320Gbps"))
            (directory / "source.json").write_text(json.dumps(source))
            samples = [{"sample_id": sample, "group_id": f"g{rank['rank']}", "prompt_tokens": 4,
                        "output_tokens": batch["tokens"] - 4, "reward": micro}
                       for rank in source["steps"][0]["ranks"] for micro, batch in enumerate(rank["micro_batches"])
                       for sample in batch["sample_ids"]]
            workload = {"rounds": [{"samples": samples,
                        "training": {"epochs": [[[sample["sample_id"] for sample in samples]]]}}]}
            (directory / "workload.json").write_text(json.dumps(workload))
            model_name = "postsim-test/synthetic-llama-1layer"
            config_path = directory / "models" / (model_name + ".json")
            config_path.parent.mkdir(parents=True)
            hf_config = {"model_type": "llama", "architectures": ["LlamaForCausalLM"],
                         "hidden_size": model["hidden_size"], "intermediate_size": model["intermediate_size"],
                         "num_hidden_layers": model["layers"], "num_attention_heads": model["attention_heads"],
                         "num_key_value_heads": model["kv_heads"], "head_dim": model["head_dim"],
                         "vocab_size": model["vocab_size"], "tie_word_embeddings": False,
                         "hidden_act": "silu", "torch_dtype": "bfloat16", "max_position_embeddings": 4096,
                         "attention_bias": False, "mlp_bias": False, "attention_dropout": 0.0}
            config_path.write_text(json.dumps(hf_config))
            cluster = {"num_nodes": 1, "link_bw": 40e9 / 2**30, "link_latency": 50,
                       "nodes": [{"num_instances": 1,
                                  "cpu_mem": {"mem_size": 16, "mem_bw": 64, "mem_latency": 0},
                                  "instances": [{"model_name": model_name, "hardware": "A100-portable-example",
                                      "compute_capability": 8.0, "cudagraph": {"mode": "NONE"},
                                      "num_npus": 2, "tp_size": 2, "pd_type": None,
                                      "npu_mem": {"mem_size": 80, "mem_bw": 2039, "mem_latency": 0}}]}]}
            (directory / "cluster.json").write_text(json.dumps(cluster))
            config = {"scope": "Existing H200 baselines scaled to A100; synthetic one-layer Llama CPU integration",
                      "backend": {"repository": str(SERVING)},
                      "training_backend": {"binary": str(BINARY), "topology": "topology.txt",
                                           "network_config": "network.conf"},
                      "role_models": {"kind": "fsdp2", "source": "source.json", "cost_table": str(profile / "compute/h200_nvl/operators.json")},
                      "generation": {"cluster_config": "cluster.json", "model_config_root": "models",
                                     "max_num_seqs": 4, "max_num_batched_tokens": 32,
                                     "gpu_memory_utilization": 0.0001},
                      "portable_costs": {
                          "baseline_hardware": str(ROOT / "profiles/hardware/h200_nvl.json"),
                          "target_hardware": str(ROOT / "profiles/hardware/a100_sxm_80gb.json"),
                          "serving_profile": str(profile / "generation/h200_nvl/serving/perf/H200NVL/Qwen/Qwen3-8B/bf16/tp2"),
                          "serving_model_config": str(profile / "generation/models/Qwen/Qwen3-8B.json"),
                          "serving_tp": 2,
                          "sampling": {"temperature": 0.7, "top_k": 20, "top_p": 0.8,
                                       "logprobs": 0, "logprobs_mode": "processed_logprobs"},
                          "reference_attention_implementation": "flash_attention_v3",
                          "reference_attention_source": "Existing H200 FA3 baseline; reference-model scaling, not A100 native execution",
                          "sampler_baseline": str(profile / "generation/h200_nvl/sampler.json"),
                          "transfer_resources": {"host": {"bandwidth_bytes_per_s": 32e9, "latency_ns": 100},
                              **{f"pcie{r}": {"bandwidth_bytes_per_s": 32e9, "latency_ns": 100} for r in range(2)}},
                          "transfer_paths": {str(r): ["host", f"pcie{r}"] for r in range(2)}},
                      "cpu_capacity_bytes": 16 * 2**30, "workload": "workload.json",
                      "limitations": ["Synthetic model/inputs/fabric; integration and state semantics only, no accuracy claim."]}
            output = directory / "run"
            (directory / "config.json").write_text(json.dumps(config))
            with contextlib.redirect_stdout(io.StringIO()):
                status = main(["run", "--config", str(directory / "config.json"), "--output", str(output)])
            self.assertEqual(status, 0)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["status"], "completed", summary["diagnosis"])
            self.assertEqual(summary["completed_rounds"], 1)
            self.assertEqual(summary["versions"]["training_version"], 1)
            self.assertEqual(summary["versions"]["published_version"], 1)
            self.assertEqual(summary["generation"]["generated_tokens"], 24)
            self.assertEqual(summary["generation"]["memory"]["final_kv_used_blocks"], 0)
            self.assertFalse(summary["generation"]["accuracy_validated"])
            self.assertGreater(summary["generation"]["cost_model"]["lookup_counts"]["scaled"], 0)
            coverage = json.loads((output / "cost_coverage.json").read_text())
            self.assertFalse(coverage["missing"])
            self.assertTrue(all(row["kind"] == "scaled" for row in coverage["covered"]))
            self.assertTrue(any(row["extrapolated"] for row in coverage["covered"]))
            events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
            roles = [event["command"]["role"] for event in events if event["event"] == "completed"]
            self.assertEqual(set(roles), {"generate", "sleep", "score", "old_log_prob", "reference",
                                         "advantage", "update", "publish"})
            self.assertEqual(len(roles), 8)
            self.assertEqual([event["time_ns"] for event in events], sorted(event["time_ns"] for event in events))
            preparation = [event for event in events
                           if event["event"] == "node_complete"
                           and event["operation_id"].rsplit("/", 1)[-1] in CPU_VMM_PRESETS_NS["preparation"]]
            self.assertFalse(any(event.get("operation_id", "").endswith("/prepare_buffers") for event in events))
            starts = {event["operation_id"]: event["time_ns"] for event in events if event["event"] == "node_start"}
            for transaction, duration in CPU_VMM_PRESETS_NS["preparation"].items():
                nodes = [event for event in preparation if event["operation_id"].endswith("/" + transaction)]
                self.assertTrue(nodes, transaction)
                if transaction.startswith("optimizer_"):
                    self.assertEqual(len(nodes), 2)  # One optimizer step, two parallel ranks.
                for event in nodes:
                    self.assertEqual(event["time_ns"] - starts[event["operation_id"]], duration)
            sleep, = [event["completion"] for event in events
                      if event["event"] == "completed" and event["command"]["role"] == "sleep"]
            self.assertEqual(sleep["end_ns"] - sleep["start_ns"], CPU_VMM_PRESETS_NS["management"]["sleep"])
            runtime = json.loads((output / "config.json").read_text())
            self.assertEqual(runtime["transition_costs"]["duration_ns"], CPU_VMM_PRESETS_NS["management"])
            self.assertEqual(runtime["cpu_vmm_preset"]["duration_ns"], CPU_VMM_PRESETS_NS)
            views = summary["storage"]["views"]
            self.assertFalse(any(name.endswith((":copy_input", ":local", ":full", ":bucket")) for name in views))
            self.assertTrue(any(name.startswith("reference:") for name in views))
            self.assertTrue(any(":exp_avg:" in name for name in views))
            self.assertFalse((directory / "profiles").exists())


if __name__ == "__main__":
    unittest.main()
