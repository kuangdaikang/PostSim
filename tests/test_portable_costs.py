import unittest

from postsim.costs import OperatorCostTable, PortableOperatorCosts
from postsim.hardware import GPUHardware
from postsim.operator_work import operator_work
from postsim.vision import vision_operator_work


BASE = GPUHardware("baseline", 100e9, {"bf16_tensor": 10e12, "fp32": 1e12})


def measured_table(keys, *, work_estimator=operator_work, fixed=1000, rho=2):
    entries = []
    for key in keys:
        work = work_estimator(key)
        duration = fixed + rho * BASE.roofline_ns(work.flops, work.memory_bytes, work.compute_path)
        entries.append(dict(kernel=key[0], dtype=key[1], shape=key[2], sequence_lengths=key[3],
                            duration_ns=round(duration), source="synthetic known device-cost law"))
    return OperatorCostTable(BASE.name, entries)


class PortableCostTests(unittest.TestCase):
    def test_empty_work_anchor_does_not_define_active_work_efficiency(self):
        entries = [dict(kernel="torch/indexed_add", dtype="bf16", shape=shape,
                        duration_ns=duration, source=f"visual={shape[1] - 1}")
                   for shape, duration in (((1, 1, 4096), 1000), ((2, 3, 4096), 8000),
                                           ((4, 5, 4096), 10000))]
        costs = PortableOperatorCosts(OperatorCostTable(BASE.name, entries),
            baseline_hardware=BASE, target_hardware=BASE, work_estimator=vision_operator_work)
        result = costs.lookup(("torch/indexed_add", "bf16", (1, 2, 4096), ()))
        self.assertLess(result["duration_ns"], 100000)
        target = GPUHardware("different_balance", 10e9, {"bf16_tensor": 100e12, "fp32": 10e12})
        migrated = PortableOperatorCosts(OperatorCostTable(BASE.name, entries),
            baseline_hardware=BASE, target_hardware=target, work_estimator=vision_operator_work)
        self.assertEqual(migrated.lookup(("torch/indexed_add", "bf16", (1, 2, 4096), ()))["source"],
                         result["source"])

    def test_fixed_dominated_anchor_does_not_scale_launch_time(self):
        entries = [dict(kernel="tensor_copy", dtype="bf16", shape=(count,),
                        duration_ns=duration, source="fixed-dominated measurements")
                   for count, duration in ((1, 1000), (3, 3000), (100, 2000))]
        costs = PortableOperatorCosts(OperatorCostTable(BASE.name, entries),
            baseline_hardware=BASE, target_hardware=BASE)
        result = costs.lookup(("tensor_copy", "bf16", (2,), ()))
        self.assertEqual(result["scaling_method"], "fixed_plus_roofline")
        self.assertGreaterEqual(result["duration_ns"], result["fixed_ns"])
        self.assertLess(result["duration_ns"], 3000)

    def test_shape_migration_and_hardware_bottleneck_switch(self):
        keys = [("gemm_nt", "bf16", (n, n, n), ()) for n in (256, 512, 1024)]
        target = GPUHardware("more_compute_less_bandwidth", 50e9, {"bf16_tensor": 100e12, "fp32": 1e12})
        costs = PortableOperatorCosts(measured_table(keys), baseline_hardware=BASE, target_hardware=target)
        key = "gemm_nt", "bf16", (2048, 1536, 1024), ()
        work = operator_work(key)
        result = costs.lookup(key)
        self.assertEqual(result["kind"], "scaled")
        self.assertTrue(result["extrapolated"])
        self.assertAlmostEqual(result["duration_ns"], 1000 + 2 * target.roofline_ns(
            work.flops, work.memory_bytes, work.compute_path), delta=5)
        # This workload was compute-bound on BASE and becomes memory-bound;
        # multiplying its whole measured time by 0.1 would have the wrong sign.
        self.assertGreater(work.flops / BASE.compute_flops_per_s["bf16_tensor"],
                           work.memory_bytes / BASE.memory_bandwidth_bytes_per_s)
        self.assertLess(work.flops / target.compute_flops_per_s["bf16_tensor"],
                        work.memory_bytes / target.memory_bandwidth_bytes_per_s)


if __name__ == "__main__":
    unittest.main()
