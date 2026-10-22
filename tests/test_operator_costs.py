import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

from postsim.experiments._operator_kernels import kernel


class OperatorCostTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires Torch for CPU dispatch observation")
    def test_accumulation_executes_one_add_per_parameter_view(self):
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode

        allocated, additions = [], []

        def cpu_ones(shape, **kwargs):
            tensor = torch.ones(shape, dtype=kwargs["dtype"])
            allocated.append(tensor)
            return tensor

        class ObserveAdds(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func == torch.ops.aten.add_.Tensor:
                    additions.append(tuple(args[0].shape))
                return func(*args, **(kwargs or {}))

        source = {"model": {"units": [{"shard_numel": 8, "tensors": [
            {"shard_shape": [2, 3]}, {"shard_shape": [2]},
        ]}]}}
        cpu = SimpleNamespace(float32=torch.float32, bfloat16=torch.bfloat16,
                              ones=cpu_ones, split=torch.split)
        measured = kernel(cpu, ("gradient_accumulate", "fp32", (8,), ()), source, 64)
        with ObserveAdds():
            measured()
        self.assertEqual(additions, [(2, 3), (2,)])
        self.assertTrue(torch.equal(allocated[0], torch.ones(8)))
        self.assertTrue(torch.equal(allocated[1], torch.full((8,), 2.0)))

    def test_fsdp_cast_preserves_parameter_partitions_and_foreach_path(self):
        first, second, output = Mock(), Mock(), Mock()
        splits = [object(), object()]
        torch = SimpleNamespace(
            float32="fp32", bfloat16="bf16",
            ones=Mock(side_effect=[first, second, output]),
            split=Mock(return_value=splits), _foreach_copy_=Mock(return_value="copied"),
        )
        source = {"model": {"units": [{"shard_numel": 8, "parameters": 1, "tensors": [{"shard_shape": [8]}]},
            {"shard_numel": 8, "parameters": 2, "tensors": [
            {"shard_shape": [2, 3]}, {"shard_shape": [2]},
        ]}]}}
        measured = kernel(torch, ("fsdp_param_cast", "fp32", (8, 2), ()), source, 64)
        self.assertEqual(torch.ones.call_args_list, [
            call((2, 3), device="cuda", dtype="fp32", requires_grad=False),
            call((2,), device="cuda", dtype="fp32", requires_grad=False),
            call((8,), device="cuda", dtype="bf16", requires_grad=False),
        ])
        first.view.assert_called_once_with(-1)
        second.view.assert_called_once_with(-1)
        torch.split.assert_called_once_with(output, [6, 2])
        torch._foreach_copy_.assert_not_called()
        self.assertEqual(measured(), "copied")
        torch._foreach_copy_.assert_called_once_with(splits, [first.view.return_value, second.view.return_value])

    def test_reference_cast_probe_excludes_host_copy_and_preserves_each_parameter(self):
        source = {"model": {"units": [{"shard_numel": 8, "parameters": 2, "tensors": [
            {"shard_shape": [2, 3]}, {"shard_shape": [2]},
        ]}]}}
        first, second, target_first, target_second = [Mock() for _ in range(4)]
        torch = SimpleNamespace(float32="fp32", bfloat16="bf16",
                                ones=Mock(side_effect=[first, second, target_first, target_second]))
        measured = kernel(torch, ("gpu_cast_fp32_bf16", "fp32", (8, 2), ()), source, 64)
        measured()
        target_first.copy_.assert_called_once_with(first)
        target_second.copy_.assert_called_once_with(second)
        self.assertTrue(all(call.kwargs["device"] == "cuda" for call in torch.ones.call_args_list))


if __name__ == "__main__":
    unittest.main()
