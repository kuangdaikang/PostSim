import json
from pathlib import Path
import unittest

from postsim.cost_database import CostDatabase
from postsim.operator_work import operator_work
from postsim.world_model import codec_operators
from postsim.vision import vision_graph


ROOT = Path(__file__).resolve().parents[1]


class EstimatedCostTests(unittest.TestCase):
    def test_world_model_uses_measured_costs_before_explicit_estimates(self):
        measured = CostDatabase.from_path(ROOT / "profiles/cost_database.json",
                                         target_hardware=ROOT / "profiles/hardware/h200_nvl.json")
        estimated = CostDatabase.from_path(ROOT / "profiles/estimated/cost_database.json",
                                          target_hardware=ROOT / "profiles/hardware/h200_nvl.json")
        migrated = CostDatabase.from_path(ROOT / "profiles/estimated/cost_database.json",
                                         target_hardware=ROOT / "profiles/hardware/a100_sxm_80gb.json")
        config = json.loads((ROOT / "configs/models/architectures/ivideogpt_bair_64_act_cond.json").read_text())
        local = {(op.kernel, op.dtype): op.cost_key for phase in ("encode", "decode")
                 for op in codec_operators(config, 1, 2, phase) if op.kernel.startswith("torch/")}
        for key in local.values():
            self.assertGreater(estimated.costs[key], 0)
            self.assertEqual(estimated.costs[key], measured.costs[key])
        keys = (("torch/conv2d", "bf16", (1, 3, 64, 64, 128, 3, 1, 2), ()),
                ("torch/embedding", "fp32", (256, 8192, 64), ()),
                ("torch/token_assemble", "int64", (1, 257), ()),
                ("torch/topk", "fp32", (2, 16386, 100), ()),
                ("torch/multinomial", "fp32", (2, 16386), ()),
                ("torch/softmax", "fp32", (2, 16386), ()),
                ("torch/add_position", "bf16", (1536,), ()),
                ("torch/reorder", "int64", (514,), ()),
                ("torch/concat", "fp32", (1579008,), ()))
        for key in keys:
            baseline = measured.costs.lookup(key)
            self.assertIn(baseline["kind"], ("measured", "scaled"))
            self.assertEqual(estimated.costs[key], baseline["duration_ns"])
            # Fixed-dominated measured service can remain equal after rounding.
            self.assertGreaterEqual(migrated.costs[key], baseline["duration_ns"])
        for key in (("torch/concat", "int64", (4112,), ()),):
            with self.assertRaises(KeyError):
                measured.costs.lookup(key)
            baseline = estimated.costs.lookup(key)
            self.assertEqual(baseline["kind"], "estimated")
            self.assertGreater(baseline["duration_ns"], 0)
            self.assertGreater(migrated.costs[key], baseline["duration_ns"])

    def test_opt_in_is_explicit_and_keeps_measured_costs(self):
        hardware = ROOT / "profiles/hardware/h200_nvl.json"
        measured = CostDatabase.from_path(ROOT / "profiles/cost_database.json", target_hardware=hardware)
        estimated = CostDatabase.from_path(ROOT / "profiles/estimated/cost_database.json", target_hardware=hardware)
        self.assertTrue(measured.table.entries.keys() <= estimated.table.entries.keys())
        key = ("value_loss", "fp32", (2, 256), ())
        self.assertIn(measured.costs.lookup(key)["kind"], ("measured", "scaled"))
        self.assertEqual(estimated.costs[key], measured.costs[key])
        existing = next(iter(measured.table.entries))
        self.assertEqual(measured.costs[existing], estimated.costs[existing])
        with self.assertRaises(KeyError):
            estimated.costs.lookup(("unknown_kernel", "bf16", (1,), ()))
        for key in (("moe_route", "fp32", (32, 128, 8), ()),
                    ("vllm_moe_gemm_up", "bf16", (16, 8, 128, 8, 1536, 2048), (2,) * 8),
                    ("grouped_gemm_nt", "bf16", (2, 16, 32), (4, 8)),
                    ("grouped_gemm_nn", "bf16", (2, 16, 32), (4, 8)),
                    ("grouped_gemm_tn", "bf16", (2, 16, 32), (4, 8)),
                    ("vocab_parallel_cross_entropy", "bf16", (32, 32768), ())):
            self.assertGreater(estimated.costs[key], 0)
        grouped = operator_work(("grouped_gemm_nt", "bf16", (2, 16, 32), (4, 8)))
        self.assertEqual((grouped.flops, grouped.memory_bytes), (12288, 3200))

    def test_visual_frontend_queries_only_shape_keyed_operator_costs(self):
        database = CostDatabase.from_path(ROOT / "profiles/estimated/cost_database.json",
                                         target_hardware=ROOT / "profiles/hardware/h200_nvl.json")
        migrated = CostDatabase.from_path(ROOT / "profiles/estimated/cost_database.json",
                                         target_hardware=ROOT / "profiles/hardware/a100_sxm_80gb.json")
        config = json.loads((ROOT / "configs/models/architectures/qwen3_vl_8b.json").read_text())["vision_config"]
        graphs = [vision_graph(config, [[1, 16, 16]] * n, 2) for n in (1, 2)]
        totals = [sum(database.costs[op.cost_key] for op in graph["operators"]) for graph in graphs]
        self.assertGreater(totals[1], totals[0])
        self.assertEqual(graphs[1]["output_bytes"], 2 * graphs[0]["output_bytes"])
        self.assertEqual(graphs[1]["static_bytes"], graphs[0]["static_bytes"])
        first = graphs[0]["operators"][0]
        local = database.costs.lookup(first.cost_key)
        self.assertIn(local["kind"], ("measured", "scaled"))
        self.assertGreater(migrated.costs[first.cost_key], local["duration_ns"])
        strict = CostDatabase.from_path(ROOT / "profiles/cost_database.json",
                                       target_hardware=ROOT / "profiles/hardware/h200_nvl.json")
        self.assertEqual(strict.costs[first.cost_key], local["duration_ns"])
