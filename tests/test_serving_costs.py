import json
from pathlib import Path
import unittest
from types import SimpleNamespace

from postsim.cost_database import CostDatabase
from postsim.costs import OperatorCostTable, PortableOperatorCosts
from postsim.hardware import GPUHardware
from postsim.serving_costs import _attention_shape, serving_work
from postsim.moe_costs import moe_operator_keys, moe_routing_ids
from postsim.operator_work import operator_work

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "profiles/operators/models/Qwen/Qwen3-8B.json"


class ServingCostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(CONFIG.read_text())

    def test_attention_keeps_request_composition_without_order_dependence(self):
        layer, uneven = _attention_shape(self.model, 2, [(4, 8), (2, 0)], [12, 20])
        _, balanced = _attention_shape(self.model, 2, [(4, 8), (2, 0)], [16, 16])
        self.assertEqual(uneven[:6], balanced[:6])
        self.assertNotEqual(uneven, balanced)
        self.assertEqual((layer, uneven),
                         _attention_shape(self.model, 2, [(2, 0), (4, 8)], [20, 12]))
        kernel = f"vllm/0.24.0/eager/{layer}"
        uneven_work = serving_work((kernel, "bf16", uneven, ()))
        balanced_work = serving_work((kernel, "bf16", balanced, ()))
        self.assertEqual(uneven_work.flops, balanced_work.flops)
        self.assertEqual(uneven_work.memory_bytes, balanced_work.memory_bytes)
        self.assertNotEqual(uneven_work.features, balanced_work.features)
        table = OperatorCostTable("fixture", [
            dict(kernel=kernel, dtype="bf16", shape=shape, duration_ns=cost, source="fixture")
            for shape, cost in ((uneven, 2000), (balanced, 1000))])
        self.assertEqual(len(table.entries), 2)
        self.assertEqual(table[(kernel, "bf16", uneven, ())], 2000)

    def test_decode_neighbours_use_request_count_and_per_request_kv(self):
        hardware = GPUHardware.from_path(ROOT / "profiles/hardware/h200_nvl.json")
        entries = []
        for requests, kv in ((8, 8192), (8, 4096), (32, 2048)):
            layer, shape = _attention_shape(self.model, 2, [], [kv] * requests)
            kernel = f"vllm/0.24.0/eager/{layer}"
            work = serving_work((kernel, "bf16", shape, ()))
            roof = hardware.roofline_ns(work.flops, work.memory_bytes, work.compute_path)
            entries.append(dict(kernel=kernel, dtype="bf16", shape=shape,
                                duration_ns=5000 + round(3 * roof), source=f"{requests}x{kv}"))
        costs = PortableOperatorCosts(OperatorCostTable(hardware.name, entries),
                                      baseline_hardware=hardware, target_hardware=hardware,
                                      work_estimator=serving_work)
        layer, shape = _attention_shape(self.model, 2, [], [6144] * 12)
        result = costs.lookup((f"vllm/0.24.0/eager/{layer}", "bf16", shape, ()))
        self.assertEqual(set(result["source"].split("; ")), {"8x8192", "8x4096"})
        self.assertNotIn("32x2048", result["source"])

    def test_qwen30b_experts_use_assignment_counts_and_local_matrix_width(self):
        database = CostDatabase.from_path(ROOT / "profiles/estimated/cost_database.json",
            target_hardware=ROOT / "profiles/hardware/h200_nvl.json")
        provider = database.serving(sampling=database.serving_settings["baseline_sampling"])
        self.assertEqual(provider.communication_profile['domain_sizes'],[2,4,8])
        self.assertTrue(provider.communication_source.endswith('communication/llmservingsim_ring.json'))
        model = json.loads((ROOT / "configs/models/architectures/qwen3_30b_a3b_2507.json").read_text())
        batch = SimpleNamespace(batch=SimpleNamespace(cudagraph_mode=0), total_len=16, lm_head_len=2)
        arguments = dict(gate_tokens=16,gathered_tokens=32,expert_counts=(8,)*16,
            intermediate=768,batch=batch)
        times = provider.moe_components(model,**arguments)
        self.assertTrue(all(t > 0 for t in times))
        self.assertEqual({key[0] for key in provider.lookups}, {'gemm_nt','vllm_moe_topk',
            'vllm_moe_align','vllm_moe_gemm_up','silu_and_mul','vllm_moe_gemm_down',
            'vllm_moe_sum','tensor_copy'})
        self.assertIn(('vllm_moe_gemm_up','bf16',(32,8,128,16,1536,2048),(8,)*16),provider.lookups)
        self.assertIn(('silu_and_mul','bf16',(256,768),()),provider.lookups)
        self.assertIn(('vllm_moe_sum','bf16',(32,8,2048),()),provider.lookups)
        self.assertIn(('tensor_copy','bf16',(16*2048,),()),provider.lookups)
        provider.moe_components(model,**(arguments|dict(intermediate=384)))
        self.assertIn(('vllm_moe_gemm_up','bf16',(32,8,128,16,768,2048),(8,)*16),provider.lookups)
        # Equal assignment totals can occupy different padded GEMM blocks.
        spread = ('vllm_moe_gemm_up','bf16',(32,8,128,2,1536,2048),(8,8))
        packed = (*spread[:3],(16,0))
        self.assertGreater(operator_work(spread).flops,operator_work(packed).flops)
        ids = moe_routing_ids(4,2,8,(3,3,0,0))
        self.assertTrue(all(len(set(row))==2 for row in ids))
        self.assertEqual([sum(i==expert for row in ids for i in row) for expert in range(4)],[3,3,0,0])
        _, naive, copies = moe_operator_keys(gate_tokens=1,gathered_tokens=1,
            hidden=16,intermediate=32,global_experts=128,top_k=8,expert_counts=(1,)*8+(0,)*120)
        self.assertEqual(naive[0],('vllm_moe_metadata','bf16',(1,),()))
        self.assertEqual(copies,(('tensor_copy','bf16',(16,),()),))
        _, naive, _ = moe_operator_keys(gate_tokens=2,gathered_tokens=2,
            hidden=128,intermediate=32,global_experts=128,top_k=8,expert_counts=(2,)*8+(0,)*120)
        # The naive path launches one padded block per assignment, even when
        # two tokens select the same expert; it does not group their rows.
        self.assertEqual(operator_work(naive[1]).flops,2*(2*8*16)*64*128)
        provider('qkv_proj', model, 8, batch)
        self.assertIn(('vllm/0.24.0/eager/qkv_proj','bf16',(16,768,2048),()),provider.lookups)
        measured = CostDatabase.from_path(ROOT / "profiles/cost_database.json",
            target_hardware=ROOT / "profiles/hardware/h200_nvl.json")
        measured_provider = measured.serving(sampling=measured.serving_settings['baseline_sampling'])
        self.assertIsNone(measured_provider.communication_profile)
        self.assertEqual(measured_provider.moe_components(model, **arguments), times)


if __name__ == "__main__":
    unittest.main()
