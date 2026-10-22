import unittest

from postsim.costs import OperatorCostTable, PortableOperatorCosts
from postsim.hardware import GPUHardware
from postsim.operator_work import OperatorWork, operator_work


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

    def test_baseline_exact_data_and_implementation_boundaries(self):
        keys = [("gemm_nt", "bf16", (n, 256, 128), ()) for n in (64, 128, 256)]
        table = measured_table(keys)
        costs = PortableOperatorCosts(table, baseline_hardware=BASE, target_hardware=BASE)
        self.assertEqual(costs.lookup(keys[0])["kind"], "measured")
        self.assertEqual(costs[keys[0]], table[keys[0]])
        for kernel in ("gemm_nn", "gemm_tn", "vllm_gemm_nt"):
            with self.assertRaises(KeyError):
                costs[(kernel, "bf16", keys[0][2], ())]
        with self.assertRaises(KeyError):
            costs[("gemm_nt", "fp32", keys[0][2], ())]

    def test_single_point_and_compound_host_transfer_are_not_guessed(self):
        key = "adamw", "fp32", (4096, 8), ()
        target = GPUHardware("target", 200e9, {"bf16_tensor": 20e12, "fp32": 2e12})
        costs = PortableOperatorCosts(measured_table([key]), baseline_hardware=BASE, target_hardware=target)
        report = costs.coverage([], extra_keys=[key, ("host_to_device_fp32_bf16", "bf16", (4096,), ())])
        self.assertFalse(report["covered"])
        self.assertEqual(len(report["missing"]), 2)
        self.assertIn("two distinct", report["missing"][0]["reason"])
        self.assertEqual(report["missing"][1]["kind"], "unsupported")

    def test_serving_can_share_scaling_without_training_efficiency(self):
        def serving_work(key):
            if key[0] != "vllm_dense:qkv":
                raise KeyError(key)
            m, n, k = key[2]
            return OperatorWork(2 * m * n * k, 2 * (m * k + n * k + m * n),
                                "bf16_tensor", key[2])

        keys = [("vllm_dense:qkv", "bf16", (n, 256, 128), ()) for n in (32, 128, 512)]
        target = GPUHardware("target", 200e9, {"bf16_tensor": 20e12, "fp32": 2e12})
        costs = PortableOperatorCosts(measured_table(keys, work_estimator=serving_work),
                                      baseline_hardware=BASE, target_hardware=target,
                                      work_estimator=serving_work)
        result = costs.lookup(("vllm_dense:qkv", "bf16", (64, 512, 256), ()))
        self.assertEqual(result["kind"], "scaled")
        with self.assertRaises(KeyError):
            costs[("gemm_nt", "bf16", (64, 512, 256), ())]

    def test_attention_uses_lengths_and_separate_backward_baselines(self):
        keys = [("flash_attention_varlen", "bf16", (n, 8, 2, 64), (n,)) for n in (128, 256, 512)]
        costs = PortableOperatorCosts(measured_table(keys), baseline_hardware=BASE, target_hardware=BASE)
        key = "flash_attention_varlen", "bf16", (256, 8, 2, 64), (128, 128)
        self.assertLess(operator_work(key).flops, operator_work(keys[1]).flops)
        self.assertEqual(costs.lookup(key)["kind"], "scaled")
        with self.assertRaises(KeyError):
            costs[("flash_attention_varlen_backward", *key[1:])]
        with self.assertRaises(KeyError):
            costs[("flash_attention_varlen", "bf16", (256, 8, 2, 64), ())]

    def test_fixed_dominated_point_uses_explicit_approximate_roofline_scaling(self):
        entries = [dict(kernel="add", dtype="bf16", shape=(n,), duration_ns=t, source="short noisy probe")
                   for n, t in ((1, 10), (2, 9), (100, 11))]
        table = OperatorCostTable(BASE.name, entries)
        key = "add", "bf16", (2,), ()
        same = PortableOperatorCosts(table, baseline_hardware=BASE, target_hardware=BASE)
        self.assertEqual(same[key], 9)
        target = GPUHardware("quarter_bandwidth", BASE.memory_bandwidth_bytes_per_s / 4,
                             BASE.compute_flops_per_s)
        moved = PortableOperatorCosts(table, baseline_hardware=BASE, target_hardware=target)
        result = moved.lookup(key)
        self.assertEqual(result["duration_ns"], 36)
        self.assertTrue(result["approximate"])
        self.assertTrue(result["unseparated_fixed"])
        self.assertEqual(result["scaling_method"], "unseparated_roofline_ratio")

    def test_per_parameter_device_cost_is_not_scaled_as_memory_traffic(self):
        target = GPUHardware("twice_bandwidth", BASE.memory_bandwidth_bytes_per_s * 2,
                             BASE.compute_flops_per_s)
        for kernel in ("gpu_cast_fp32_bf16", "gradient_accumulate"):
            entries = []
            for n, p in ((1000, 1), (10000, 1), (1000, 16), (10000, 16)):
                key = kernel, "fp32", (n, p), ()
                work = operator_work(key)
                duration = 100 * p + 2 * BASE.roofline_ns(work.flops, work.memory_bytes, work.compute_path)
                entries.append(dict(kernel=kernel, dtype="fp32", shape=(n, p), duration_ns=round(duration),
                                    source="known per-call law"))
            costs = PortableOperatorCosts(OperatorCostTable(BASE.name, entries),
                                          baseline_hardware=BASE, target_hardware=target)
            key = kernel, "fp32", (5000, 8), ()
            work = operator_work(key)
            result = costs.lookup(key)
            self.assertEqual(result["scaling_method"], "per_call_plus_roofline")
            self.assertAlmostEqual(result["fixed_ns"], 800)
            self.assertEqual(result["duration_ns"], round(800 + 2 * target.roofline_ns(
                work.flops, work.memory_bytes, work.compute_path)))
            self.assertFalse(result["unseparated_fixed"])

    def test_exact_layout_wins_over_another_layout_with_the_same_work_features(self):
        def aggregated_work(key):
            return OperatorWork(0, key[2][0] * 10, "fp32", (key[2][0],))

        rows = [dict(kernel="implementation", dtype="bf16", shape=(n,), sequence_lengths=lengths,
                     duration_ns=t, source=source)
                for n, lengths, t, source in ((9, (4, 4, 1), 1100, "layout441"),
                                              (9, (5, 2, 2), 1300, "layout522"),
                                              (18, (9, 9), 5000, "larger"))]
        table = OperatorCostTable(BASE.name, rows)
        target = GPUHardware("same_rates", BASE.memory_bandwidth_bytes_per_s, BASE.compute_flops_per_s)
        costs = PortableOperatorCosts(table, baseline_hardware=BASE, target_hardware=target,
                                      work_estimator=aggregated_work)
        result = costs.lookup(("implementation", "bf16", (9,), (5, 2, 2)))
        self.assertEqual(result["duration_ns"], 1300)
        self.assertEqual(result["source"], "layout522")


if __name__ == "__main__":
    unittest.main()
