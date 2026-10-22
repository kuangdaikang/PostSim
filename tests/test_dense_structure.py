"""CPU structure checks; synthetic shapes are not model-accuracy validation."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from postsim.errors import Unsupported
from postsim.publication import Qwen3TPWeightLayout, publication_cost_keys
from postsim.training import FSDP2OperatorWorkload
from postsim.training_state import Qwen3ActivationBudget
from test_publication import publication_source


class DenseStructureTests(unittest.TestCase):
    def test_llama_omits_qk_norm_in_forward_recompute_backward_and_storage(self):
        qwen = publication_source()
        llama = deepcopy(qwen)
        llama["model"].update(model_type="llama", qk_norm=False, tie_word_embeddings=False)
        for unit in llama["model"]["units"]:
            unit["tensors"] = [tensor for tensor in unit["tensors"]
                               if not tensor["name"].endswith(("q_norm.weight", "k_norm.weight"))]
            unit["parameters"] = len(unit["tensors"])
            unit["numel"] = sum(math.prod(t["shape"]) for t in unit["tensors"])
            unit["shard_numel"] = unit["numel"] // llama["ranks"]
        llama["model"]["parameter_order"] = [name for name in llama["model"]["parameter_order"]
                                              if not name.endswith(("q_norm.weight", "k_norm.weight"))]
        qwen_tasks = FSDP2OperatorWorkload(qwen).tasks(0)
        llama_tasks = FSDP2OperatorWorkload(llama).tasks(0)
        self.assertFalse(any(t.task_id.endswith(("/q_norm", "/k_norm")) for t in llama_tasks))
        self.assertEqual(len(qwen_tasks) - len(llama_tasks), 2 * 2 * 3 * 2)  # DP, microbatches, phases, Q/K.
        by_id = {t.task_id: t for t in llama_tasks}
        self.assertTrue(all(set(t.depends_on) <= by_id.keys() for t in llama_tasks))
        self.assertEqual(Qwen3TPWeightLayout(qwen, 2).weight_bytes -
                         Qwen3TPWeightLayout(llama, 2).weight_bytes, 16)
        saved_qwen = Qwen3ActivationBudget(qwen).layer_bytes(8)["saved"]
        saved_llama = Qwen3ActivationBudget(llama).layer_bytes(8)["saved"]
        self.assertEqual(saved_qwen - saved_llama, 8 * (16 + 8) * 6)
        self.assertTrue(publication_cost_keys(llama))

    def test_inconsistent_norm_metadata_and_shared_embeddings_are_explicit(self):
        source = publication_source()
        source["model"]["qk_norm"] = False
        with self.assertRaisesRegex(Unsupported, "metadata"):
            FSDP2OperatorWorkload(source)
        source["model"].update(qk_norm=True, tie_word_embeddings=True)
        with self.assertRaisesRegex(Unsupported, "Tied embeddings"):
            FSDP2OperatorWorkload(source)
        with self.assertRaisesRegex(Unsupported, "Tied embeddings"):
            Qwen3TPWeightLayout(source, 2)

    def test_portable_tensor_list_costs_record_parameter_count(self):
        source = publication_source()
        source["settings"]["portable_costs"] = True
        work = FSDP2OperatorWorkload(source)
        for task in work.tasks(0):
            if task.kernel in ("fsdp_param_cast", "gradient_accumulate"):
                unit = work.units[task.unit]
                self.assertEqual(task.shape, (unit["shard_numel"], unit["parameters"]))

    @unittest.skipUnless(os.getenv("POSTSIM_VERL_PYTHON"), "Requires the actual verl/Transformers CPU environment")
    def test_meta_qwen_and_two_llama_sizes_generate_shapes_without_checkpoint_or_cuda(self):
        root = Path(__file__).resolve().parents[1]
        cases = [
            dict(model_type="qwen3", hidden_size=16, intermediate_size=48, num_hidden_layers=2,
                 num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=64),
            dict(model_type="llama", hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                 num_attention_heads=4, num_key_value_heads=2, vocab_size=64),
            dict(model_type="llama", hidden_size=32, intermediate_size=80, num_hidden_layers=2,
                 num_attention_heads=4, num_key_value_heads=2, vocab_size=128),
        ]
        script = """
import json, sys, torch
from pathlib import Path
from postsim.backends._verl_fsdp2 import inspect_model
root = Path(sys.argv[1])
runtime = {"actor_rollout_ref": {"actor": {"fsdp_config": {"wrap_policy": {}}}}}
results = [inspect_model(root / str(i), runtime, 2) for i in range(3)]
try:
    inspect_model(root / 'tied', runtime, 2)
except ValueError as error:
    assert 'Tied embeddings' in str(error)
else:
    raise AssertionError('Tied embeddings were silently accepted')
assert not torch.cuda.is_initialized()
(root / 'result.json').write_text(json.dumps(results))
"""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for name, case in [(str(i), c) for i, c in enumerate(cases)] + [
                    ("tied", cases[1] | {"tie_word_embeddings": True})]:
                model_dir = output / name
                model_dir.mkdir()
                (model_dir / "config.json").write_text(json.dumps(
                    {"tie_word_embeddings": False, "attention_bias": False, "attention_dropout": 0,
                     "hidden_act": "silu", "use_sliding_window": False, **case}))
            env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                                "PYTHONPATH": os.pathsep.join((str(root / "src"),
                                                               str(root.parent / "related_work_code/verl")))}
            result = subprocess.run([os.environ["POSTSIM_VERL_PYTHON"], "-c", script, str(output)],
                                    env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            models = json.loads((output / "result.json").read_text())
        for case, model in zip(cases, models):
            with self.subTest(case=case["model_type"], hidden=case["hidden_size"]):
                self.assertEqual(model["model_type"], case["model_type"])
                self.assertEqual(model["qk_norm"], case["model_type"] == "qwen3")
                self.assertEqual(model["head_dim"], case.get("head_dim", case["hidden_size"] // 4))
                h, i, d, layers, vocab = (model[k] for k in (
                    "hidden_size", "intermediate_size", "head_dim", "layers", "vocab_size"))
                expected = 2*vocab*h + h + layers*(2*h + 2*h*d*(4+2) + 3*h*i +
                                                   (2*d if model["qk_norm"] else 0))
                self.assertEqual(model["parameters"], expected)
                self.assertEqual(len(model["units"]), layers + 3)
                source = publication_source()
                source["model"] = model
                tasks = FSDP2OperatorWorkload(source).tasks(0)
                query = next(t for t in tasks if t.task_id.endswith("micro0/layer0/forward/q_proj"))
                self.assertEqual(query.shape, (8, 4*d, h))
                self.assertTrue(Qwen3ActivationBudget(source).states(tasks, training=True))
                self.assertGreater(Qwen3TPWeightLayout(source, 2).weight_bytes, 0)
                self.assertTrue(publication_cost_keys(source))


if __name__ == "__main__":
    unittest.main()
