import unittest

from postsim.costs import OperatorCostTable, PortableOperatorCosts
from postsim.hardware import GPUHardware
from postsim.operator_work import operator_work


class PPOCostTests(unittest.TestCase):
    def test_new_implementations_require_their_own_measurements(self):
        hardware = GPUHardware("baseline", 100e9, {"bf16_tensor": 10e12, "fp32": 1e12})
        table = OperatorCostTable(hardware.name, [
            {"kernel": "gemm_nt", "dtype": "bf16", "shape": [256, 1, 4096],
             "duration_ns": 10000, "source": "synthetic CPU test fixture"},
            {"kernel": "grpo_policy_loss", "dtype": "fp32", "shape": [256],
             "duration_ns": 10000, "source": "synthetic CPU test fixture"}])
        costs = PortableOperatorCosts(table, baseline_hardware=hardware, target_hardware=hardware)
        for key in (("gemm_nt_bias", "bf16", (256, 1, 4096), ()),
                    ("value_bias_backward", "bf16", (256,), ()),
                    ("value_loss", "fp32", (1, 256), ()),
                    ("value_loss_backward", "fp32", (1, 256), ())):
            with self.subTest(key=key):
                self.assertGreater(operator_work(key).memory_bytes, 0)
                with self.assertRaisesRegex(KeyError, "No baseline implementation family"):
                    costs.lookup(key)


if __name__ == "__main__":
    unittest.main()
