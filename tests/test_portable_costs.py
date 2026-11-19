import unittest
from dataclasses import replace

from postsim.costs import EstimatedOperatorCosts, OperatorCostTable, PortableOperatorCosts
from postsim.hardware import GPUHardware
from postsim.operator_work import operator_work
from postsim.serving_costs import serving_work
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
    def test_hardware_efficiency_changes_variable_cost_and_preserves_fixed_service(self):
        source = replace(BASE, execution_efficiency=0.5)
        target = replace(BASE, name="target", execution_efficiency=0.25)
        keys = [("gemm_nt", "bf16", (n, n, n), ()) for n in (256, 512, 1024)]
        costs = PortableOperatorCosts(measured_table(keys),
            baseline_hardware=source, target_hardware=target)
        key = keys[1]
        work = operator_work(key)
        result = costs.lookup(key)
        self.assertEqual(result["hardware_efficiency_ratio"], 2)
        self.assertAlmostEqual(result["duration_ns"], 1000 + 4 * target.roofline_ns(
            work.flops, work.memory_bytes, work.compute_path), delta=5)
        self.assertAlmostEqual(result["fixed_ns"], 1000, delta=5)
        fallback = PortableOperatorCosts(OperatorCostTable(BASE.name, [
            dict(kernel="tensor_copy", dtype="bf16", shape=(1024,),
                 duration_ns=1000, source="one source size")]),
            baseline_hardware=source, target_hardware=target)
        self.assertEqual(fallback["tensor_copy", "bf16", (1024,), ()], 2000)
        estimated = EstimatedOperatorCosts(OperatorCostTable(BASE.name, []),
            baseline_hardware=source, target_hardware=target,
            estimates={"source": "explicit estimate", "rates": {
                "compute_efficiency": 0.5, "memory_efficiency": 0.5,
                "device_launch_ns": 1000}, "families": {
                "gemm_nt": {"dtypes": ["bf16"], "device_launches": 1}}})
        self.assertAlmostEqual(estimated[key], 1000 + 4 * target.roofline_ns(
            work.flops, work.memory_bytes, work.compute_path), delta=1)
        descriptor = dict(name="target", memory_bandwidth_bytes_per_s=100e9,
                          compute_flops_per_s=BASE.compute_flops_per_s, execution_efficiency=0.25)
        self.assertEqual(GPUHardware.from_dict(descriptor).execution_efficiency, 0.25)
        descriptor["execution_efficiency"] = 0
        with self.assertRaises(ValueError):
            GPUHardware.from_dict(descriptor)

    def test_hopper_instruction_ceiling_distinguishes_fa2_from_fa3_and_gemm(self):
        descriptor = dict(name="Hopper", compute_capability=9.0,
            memory_bandwidth_bytes_per_s=100e9,
            compute_flops_per_s={"bf16_tensor": 90e12, "fp32": 10e12})
        hardware = GPUHardware.from_dict(descriptor)
        self.assertEqual(hardware.compute_rate("bf16_tensor_mma_sync"), 60e12)
        self.assertEqual(hardware.compute_rate("bf16_tensor"), 90e12)
        fa2 = operator_work(("flash_attention_varlen", "bf16", (128, 16, 2, 128), (128,)))
        shape = (128, 16512, 128, 16, 2, 128, 2, 1, 1, 128, 1)
        fa3 = serving_work(("vllm/0.24.0/eager/flash_attention_v3/attention_prefill", "bf16", shape, ()))
        self.assertEqual(fa2.compute_path, "bf16_tensor_mma_sync")
        self.assertEqual(fa3.compute_path, "bf16_tensor")
        self.assertEqual(operator_work(("gemm_nt", "bf16", (16, 128, 128), ())).compute_path,
                         "bf16_tensor")
        descriptor["compute_flops_per_s"]["bf16_tensor_mma_sync"] = 55e12
        self.assertEqual(GPUHardware.from_dict(descriptor).compute_rate("bf16_tensor_mma_sync"), 55e12)
        descriptor.pop("compute_capability")
        descriptor["compute_flops_per_s"].pop("bf16_tensor_mma_sync")
        self.assertEqual(GPUHardware.from_dict(descriptor).compute_rate("bf16_tensor_mma_sync"), 90e12)

    def test_same_hopper_rates_preserve_fa2_measured_cost(self):
        descriptor = dict(name="Hopper", compute_capability=9.0,
            memory_bandwidth_bytes_per_s=100e9,
            compute_flops_per_s={"bf16_tensor": 10e12, "fp32": 1e12})
        source = GPUHardware.from_dict(descriptor)
        target = GPUHardware.from_dict(descriptor | {"name": "another Hopper"})
        entries = []
        for length in (512, 1024, 2048):
            key = "flash_attention_varlen", "bf16", (length, 32, 8, 128), (length,)
            work = operator_work(key)
            duration = round(1000 + 2 * source.roofline_ns(work.flops, work.memory_bytes, work.compute_path))
            entries.append(dict(kernel=key[0], dtype=key[1], shape=key[2], sequence_lengths=key[3],
                                duration_ns=duration, source="independent source size sweep"))
        costs = PortableOperatorCosts(OperatorCostTable(source.name, entries),
            baseline_hardware=source, target_hardware=target)
        for entry in entries:
            self.assertEqual(costs[entry["kernel"], entry["dtype"], entry["shape"], entry["sequence_lengths"]],
                             entry["duration_ns"])

    def test_large_source_sizes_do_not_erase_short_kernel_fixed_plateau(self):
        entries = [dict(kernel="tensor_copy", dtype="bf16", shape=(count,),
                        duration_ns=duration, source="short plateau and large-work regimes")
                   for count, duration in ((1, 1000), (2, 1000), (4, 1000),
                                           (1000000, 100000), (2000000, 300000))]
        target = GPUHardware("less_bandwidth", 10e9, BASE.compute_flops_per_s)
        costs = PortableOperatorCosts(OperatorCostTable(BASE.name, entries),
            baseline_hardware=BASE, target_hardware=target)
        result = costs.lookup(("tensor_copy", "bf16", (2,), ()))
        self.assertGreater(result["fixed_ns"], 900)
        self.assertLess(result["duration_ns"], 2000)

    def test_multi_call_migration_preserves_measured_anchor_at_equal_rates(self):
        entries = []
        for calls in (1, 2, 8):
            for count in (1024, 16384, 262144):
                key = "gpu_cast_fp32_bf16", "fp32", (count, calls), ()
                work = operator_work(key)
                roof = BASE.roofline_ns(work.flops, work.memory_bytes, work.compute_path)
                entries.append(dict(kernel=key[0], dtype=key[1], shape=key[2],
                    duration_ns=round(1000 * calls + (1 + calls) * roof),
                    source="independent measured tensor-count layouts"))
        target = GPUHardware("same_rates_other_device", BASE.memory_bandwidth_bytes_per_s,
                             BASE.compute_flops_per_s)
        costs = PortableOperatorCosts(OperatorCostTable(BASE.name, entries),
            baseline_hardware=BASE, target_hardware=target)
        for entry in entries:
            key = entry["kernel"], entry["dtype"], entry["shape"], ()
            self.assertEqual(costs[key], entry["duration_ns"])
            self.assertEqual(costs.lookup(key)["fixed_fit_scope"], "measured_layout")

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
