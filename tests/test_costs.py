from pathlib import Path
import tempfile
import unittest

from postsim.costs import OperatorCostTable

ROOT = Path(__file__).resolve().parents[1]


class CostTableTests(unittest.TestCase):
    def test_aiob_units_shape_scaling_and_hardware_boundary(self):
        example = ROOT.parent / "related_work_code/simai/aicb/workload/aiob_inputs/Example.txt"
        table = OperatorCostTable.from_aiob(example, hardware="example_gpu_unspecified", bindings=[
            {"section": "atten_linear", "kernel": "gemm_nt", "dtype": "bf16", "shape": [8, 16, 16],
             "scaling": "tokens", "scale_range": [0.5, 2]}])
        self.assertEqual(table["gemm_nt", "bf16", (8, 16, 16), ()], 349000)
        self.assertEqual(table["gemm_nt", "bf16", (12, 16, 16), ()], 523500)
        self.assertTrue(table.lookup(("gemm_nt", "bf16", (12, 16, 16), ()))["scaled"])
        for key in (("gemm_nt", "bf16", (24, 16, 16), ()), ("gemm_nt", "bf16", (8, 32, 16), ()),
                    ("gemm_nn", "bf16", (8, 16, 16), ())):
            with self.assertRaises(KeyError):
                table[key]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "costs.json"
            table.write(path)
            with self.assertRaisesRegex(ValueError, "hardware"):
                OperatorCostTable.from_path(path, hardware="NVIDIA H200 NVL")

    def test_attention_lengths_and_wgrad_use_their_own_work_axes(self):
        table = OperatorCostTable("test_gpu", [
            dict(kernel="flash_attention_varlen", dtype="bf16", shape=[20, 4, 2, 8],
                 sequence_lengths=[8, 12], duration_ns=11400, source="test", scaling="attention"),
            dict(kernel="gemm_tn", dtype="bf16", shape=[16, 8, 20],
                 duration_ns=2000, source="test", scaling="tokens"),
            dict(kernel="gemm_tn", dtype="bf16", shape=[16, 8, 24],
                 duration_ns=2600, source="measured override", scaling="tokens")])
        self.assertEqual(table["flash_attention_varlen", "bf16", (20, 4, 2, 8), (10, 10)], 11000)
        self.assertEqual(table["gemm_tn", "bf16", (16, 8, 10), ()], 1000)
        self.assertEqual(table["gemm_tn", "bf16", (16, 8, 24), ()], 2600)
        with self.assertRaises(KeyError):
            table["flash_attention_varlen_backward", "bf16", (20, 4, 2, 8), (8, 12)]

    def test_interpolation_retains_fixed_cost_between_measured_shapes(self):
        table = OperatorCostTable("test_gpu", [
            dict(kernel="embedding_backward", dtype="bf16", shape=[100, 1000, 16],
                 duration_ns=11000, source="small", scaling="tokens"),
            dict(kernel="embedding_backward", dtype="bf16", shape=[200, 1000, 16],
                 duration_ns=12000, source="large", scaling="tokens")])
        result = table.lookup(("embedding_backward", "bf16", (150, 1000, 16), ()))
        self.assertEqual(result["duration_ns"], 11500)
        self.assertTrue(result["interpolated"])
        with self.assertRaises(KeyError):
            table["embedding_backward", "bf16", (450, 1000, 16), ()]


if __name__ == "__main__":
    unittest.main()
