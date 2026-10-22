import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from postsim.backends.astra import NativeAstraBackend
from postsim.backends.llmservingsim import LLMServingSimGeneration
from postsim.contracts import ExecutionPlan, Operation
from postsim.errors import CoverageMissing
from postsim.hardware import GPUHardware
from postsim.grpo import run_sync_grpo
from postsim.runner import Simulator
from postsim.serving_costs import ServingCosts, _attention_shape, _module_shape, serving_work
from postsim.workload import Workload

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parent / "related_work_code/llmservingsim"
BINARY = REPOSITORY / "astra-sim/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware"
PROFILE = ROOT / "profiles/generation/h200_nvl/serving/perf/H200NVL/Qwen/Qwen3-8B/bf16/tp2"
CONFIG = ROOT / "profiles/generation/models/Qwen/Qwen3-8B.json"
SAMPLING = dict(temperature=0.7, top_k=20, top_p=0.8, logprobs=0, logprobs_mode="processed_logprobs")


class ServingCostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(CONFIG.read_text())
        cls.provider = ServingCosts.from_profile(PROFILE, model_config=CONFIG, tp=2,
            baseline_hardware=GPUHardware.from_path(ROOT / "profiles/hardware/h200_nvl.json"),
            target_hardware=GPUHardware.from_path(ROOT / "profiles/hardware/a100_sxm_80gb.json"),
            sampling=SAMPLING, baseline_attention_implementation="flash_attention_v3",
            attention_source="reference-model FA3 scaling test; not target kernel executability")

    def test_portable_entry_rejects_target_specific_timing_tables(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "source.json").write_text("{}")
            for field in ("transition_costs", "buffer_costs", "forward_host_costs"):
                with self.subTest(field=field):
                    config = {"portable_costs": {}, "role_models": {
                        "source": "source.json", field: "target-specific.json"}}
                    with self.assertRaisesRegex(ValueError, "cannot use hardware/model-specific"):
                        run_sync_grpo(config, root, root)

    def test_actual_module_shapes_and_causal_work(self):
        self.assertEqual(_module_shape("qkv_proj", self.model, 2, 17), (17, 3072, 4096))
        self.assertEqual(_module_shape("lm_head", self.model, 2, 3), (3, 75968, 4096))
        self.assertEqual(_module_shape("sampler", self.model, 2, 3), (3, 151936))
        layer, shape = _attention_shape(self.model, 2, [(4, 8), (2, 0)], [12, 20])
        self.assertEqual(layer, "attention_mixed")
        self.assertEqual(shape[:3], (8, 158, 48))
        work = serving_work((f"vllm/0.24.0/eager/{layer}", "bf16", shape, ()))
        self.assertEqual(work.flops, 2 * 158 * 16 * 128)

    def test_real_baseline_scales_gemm_and_keeps_sampler_algorithms_separate(self):
        batch = SimpleNamespace(batch=SimpleNamespace(cudagraph_mode=0), total_len=17, lm_head_len=3)
        result = self.provider("qkv_proj", self.model, 2, batch)
        self.assertGreater(result, 0)
        self.assertEqual(self.provider.report()["lookup_counts"]["scaled"], 1)
        self.assertGreater(self.provider("sampler", self.model, 2, batch), 0)
        families = {family[0].rsplit("/", 1)[-1] for family in self.provider.costs.families}
        self.assertTrue({"sampler_sort", "sampler_triton"}.issubset(families))
        self.assertNotIn("sampler", families)
        attention_batch = SimpleNamespace(batch=SimpleNamespace(cudagraph_mode=0,
            prefill_q_list=[17], prefill_k_list=[0], decode_k_list=[]), decode_q_len=1)
        self.assertGreater(self.provider("attention", self.model, 2, attention_batch), 0)
        report = self.provider.report()
        self.assertEqual(report["reference_attention_implementation"], "flash_attention_v3")
        self.assertFalse(report["target_kernel_equivalence_validated"])
        original = self.provider.sampling
        self.provider.sampling = dict(SAMPLING, temperature=0)
        try:
            with self.assertRaisesRegex(CoverageMissing, "settings"):
                self.provider("sampler", self.model, 2, batch)
        finally:
            self.provider.sampling = original
        with self.assertRaisesRegex(CoverageMissing, "CUDA graph"):
            self.provider("qkv_proj", self.model, 2,
                          SimpleNamespace(batch=SimpleNamespace(cudagraph_mode=2)))

    @unittest.skipUnless(BINARY.is_file() and importlib.util.find_spec("chakra"), "Requires native ASTRA and Chakra")
    def test_native_generation_runs_without_target_profile_and_keeps_all_architecture_layers(self):
        class FixtureProvider:
            source = "unit-test device-cost fixture; not accuracy evidence"
            def __init__(self):
                self.layers = set()
            def __call__(self, layer, config, tp, batch):
                self.layers.add(layer)
                self.assertions = (config["model_type"], tp)
                return 1000
            def report(self):
                return {"kind": "fixture"}

        class AuxiliaryRoles:
            def prepare(self, command, outcomes, samples):
                indices = range(len(command.steps)) if command.role == "update" else (None,)
                return tuple(ExecutionPlan(command,
                    tuple(Operation(f"{command.command_id}:{index}:r{rank}", "compute", rank, 1000)
                          for rank in range(2)), (), (), (), "fixture", fragment_id=str(index), optimizer_step=index)
                    for index in indices)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            cluster = json.loads((REPOSITORY / "configs/cluster/single_node_single_instance.json").read_text())
            cluster.update(link_bw=100, link_latency=1000)
            instance = cluster["nodes"][0]["instances"][0]
            instance.update(model_name="meta-llama/Llama-3.1-8B", hardware="unprofiled-test-target",
                            num_npus=2, tp_size=2, compute_capability=8.0, cudagraph={"mode": "NONE"},
                            npu_mem={"mem_size": 80, "mem_bw": 2000, "mem_latency": 0})
            cluster_path = output / "cluster.json"
            cluster_path.write_text(json.dumps(cluster))
            provider = FixtureProvider()
            generation = LLMServingSimGeneration(REPOSITORY, {
                "cluster_config": str(cluster_path), "profile_root": str(output / "no-profiles"),
                "max_num_seqs": 4, "max_num_batched_tokens": 32}, output / "generation", cost_provider=provider)
            memory = generation.scheduler.memory
            config = {"scope": "portable provider native integration fixture", "limitations": ["No accuracy claim"],
                      "storage": {"capacities": {f"gpu:{rank}": memory.npu_mem for rank in range(2)},
                                  "allocations": [{"id": view, "device": f"gpu:{rank}", "bytes": memory.weight,
                                                   "views": [view]} for rank, view in enumerate(generation.weight_views)]}}
            backend = NativeAstraBackend(REPOSITORY, output / "backend", configs=generation.configs, ranks=2)
            generation.backend = backend
            workload = Workload.from_path(ROOT / "examples/sync_workload.json")
            summary = Simulator(config, backend, workload, AuxiliaryRoles(), generation).run(output)
            self.assertEqual(summary["status"], "completed", summary["diagnosis"])
            self.assertEqual(summary["generation"]["generated_tokens"], 14)
            self.assertEqual(provider.assertions, ("llama", 2))
            self.assertEqual(provider.layers, {"embedding", "layernorm", "qkv_proj", "rotary_emb", "attention",
                                               "o_proj", "gate_up_proj", "act_fn", "down_proj",
                                               "final_layernorm", "lm_head", "sampler"})
            self.assertFalse((output / "no-profiles").exists())
            self.assertEqual(summary["generation"]["memory"]["final_kv_used_blocks"], 0)


if __name__ == "__main__":
    unittest.main()
