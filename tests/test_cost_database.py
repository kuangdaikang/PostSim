import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from postsim.cost_database import CostDatabase
from postsim.costs import OperatorCostTable
from postsim.world_inference import WorldModelInference


ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "profiles/cost_database.json"
SAMPLING = dict(temperature=0.7, top_k=20, top_p=0.8, logprobs=0, logprobs_mode="processed_logprobs")


class CostDatabaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.database = CostDatabase.from_path(DATABASE,
            target_hardware=ROOT / "profiles/hardware/h200_nvl.json")

    def test_training_and_both_model_shapes_share_one_cost_instance(self):
        database = self.database
        provider = database.serving(sampling=SAMPLING)
        self.assertIs(provider.costs, database.costs)
        training_key = next(key for key in database.table.entries if key[0] == "gemm_nt")
        self.assertEqual(database.costs.lookup(training_key)["kind"], "measured")
        for model in ("Qwen/Qwen3-8B", "meta-llama/Llama-3.1-70B"):
            config = json.loads((ROOT / f"profiles/operators/models/{model}.json").read_text())
            batch = SimpleNamespace(total_len=8192, lm_head_len=1,
                                    batch=SimpleNamespace(cudagraph_mode=0))
            self.assertGreater(provider("qkv_proj", config, 2, batch), 0)
        self.assertEqual(provider.report()["lookup_counts"], {"measured": 2})
        families = {family[0] for family in database.costs.families}
        self.assertIn("flash_attention_varlen", families)
        self.assertIn("fsdp_gather_pack", families)
        self.assertIn("fsdp_gather_copy_out", families)
        self.assertIn("vllm/0.24.0/eager/flash_attention_v3/attention_prefill", families)
        sampler = json.loads((ROOT / "profiles/generation/h200_nvl/sampler.json").read_text())
        sampler_shapes = {(row["sequences"], row["vocab_size"])
                          for row in sampler["rows"] if row["mode"].startswith("grpo")}
        imported = [key for key in database.table.entries if "/sampler_" in key[0]]
        self.assertEqual(len(imported), len(sampler_shapes))
        self.assertEqual({key[2] for key in imported}, sampler_shapes)
        holdout = OperatorCostTable.from_path(ROOT / "profiles/operators/h200_nvl/holdout/training.json",
                                              hardware=database.baseline_hardware.name)
        self.assertTrue(holdout.entries.keys().isdisjoint(database.table.entries))
        control = json.loads((ROOT / "profiles/control/presets.json").read_text())
        self.assertEqual(database.control_presets_ns, control["duration_ns"])
        self.assertEqual(database.control_source, control["source"])

    def test_world_fp32_residuals_reuse_shared_add_costs(self):
        config = json.loads((ROOT / "configs/models/architectures/ivideogpt_bair_64_act_cond.json").read_text())
        database = self.database
        with tempfile.TemporaryDirectory() as temporary:
            world = WorldModelInference(config,
                repository=ROOT / "related_work_code/llmservingsim",
                provider=database.serving(sampling=SAMPLING), output=temporary, submit_ns=10)
            for frames in (4, 16):
                operators = world._operators(1, frames)
                residuals = [op for op in operators if op.name.endswith("/residual")]
                self.assertTrue(residuals)
                self.assertEqual(residuals[0].cost_key, ("add", "fp32", (257, 768), ()))
                self.assertTrue(all(op.outputs[0].dtype == "fp32" for op in residuals))
                views = [op for op in operators if op.kernel == "tensor_view"]
                self.assertEqual(len(views), 1)
                self.assertEqual(views[0].outputs[0].dtype, "int64")
                markers = [op for op in operators if op.name.endswith("/token_ids")]
                self.assertEqual(len(markers), frames)
                future = next(op for op in operators if op.name == "decode/future_token_ids")
                self.assertEqual(future.cost_key, ("torch/reorder", "int64", (frames * 16,), ()))
                for key in dict.fromkeys(op.cost_key for op in operators if op.kernel != "tensor_view"):
                    with self.subTest(frames=frames, key=key):
                        self.assertGreater(database.costs[key], 0)

    def test_duplicate_sources_do_not_duplicate_or_overwrite_measurements(self):
        config = json.loads(DATABASE.read_text())
        config["baseline_hardware"] = str(DATABASE.parent / config["baseline_hardware"])
        config["generation"]["sampler"] = str(DATABASE.parent / config["generation"]["sampler"])
        config["control"]["presets"] = str(DATABASE.parent / config["control"]["presets"])
        operators = config["operators"]
        for profile in operators["serving_profiles"]:
            for field in ("path", "model_config"):
                profile[field] = str(DATABASE.parent / profile[field])
        operators["tables"] = [str(DATABASE.parent / source) for source in operators["tables"]]
        source = Path(operators["tables"][0])
        operators["tables"].append(str(source))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "database.json"
            path.write_text(json.dumps(config))
            repeated = CostDatabase.from_path(path, target_hardware=self.database.baseline_hardware)
            self.assertEqual(len(repeated.table.entries), len(self.database.table.entries))
            conflict = json.loads(source.read_text())
            conflict["entries"] = [dict(conflict["entries"][0])]
            conflict["entries"][0]["duration_ns"] += 1
            conflict["entries"][0]["source"] = "conflicting measured source"
            (root / "conflict.json").write_text(json.dumps(conflict))
            operators["tables"][-1] = "conflict.json"
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "Conflicting operator measurements"):
                CostDatabase.from_path(path, target_hardware=self.database.baseline_hardware)


if __name__ == "__main__":
    unittest.main()
