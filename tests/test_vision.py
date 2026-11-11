import unittest

from postsim.vision import (VISION_KERNELS, vision_graph, vision_language_keys,
                            vision_layout, vision_operator_work)
from postsim.world_model import world_operator_work


def vision_config():
    return dict(deepstack_visual_indexes=[8, 16, 24], depth=27,
        hidden_act="gelu_pytorch_tanh", hidden_size=1152, intermediate_size=4304,
        in_channels=3, num_heads=16, num_position_embeddings=2304,
        out_hidden_size=4096, patch_size=16, spatial_merge_size=2, temporal_patch_size=2)


def work(key):
    return (vision_operator_work if key[0] in VISION_KERNELS else world_operator_work)(key)


class VisionTests(unittest.TestCase):
    def test_structure_matches_official_visual_parameter_inventory(self):
        layout = vision_layout(vision_config())
        # Independently checked by meta-constructing the official HF visual model.
        self.assertEqual(layout["parameter_bytes"], 576388336 * 2)
        self.assertEqual(layout["buffer_bytes"], 72)
        self.assertLess(vision_layout(vision_config(), 2)["parameter_bytes"], layout["parameter_bytes"])
        with self.assertRaisesRegex(ValueError, "Visual TP"):
            vision_layout(vision_config(), 3)

    def test_graph_carries_real_frame_attention_and_reduction_boundaries(self):
        graph = vision_graph(vision_config(), [(1, 8, 8), (2, 4, 4)], 2)
        known = {tensor.name for tensor in graph["input_tensors"]}
        for op in graph["operators"]:
            self.assertLessEqual(set(op.inputs), known)
            for output in op.outputs:
                self.assertNotIn(output.name, known)
                known.add(output.name)
            self.assertGreater(work(op.cost_key).flops + work(op.cost_key).memory_bytes, 0)
        self.assertEqual(graph["pooler"].shape, (24, 4096))
        self.assertEqual(len(graph["deepstack"]), 3)
        self.assertEqual(graph["output_bytes"], 4 * 24 * 4096 * 2)
        self.assertGreater(graph["workspace_bytes"], 0)
        attention = next(op for op in graph["operators"] if op.kernel == "torch/flash_attention_varlen_noncausal")
        self.assertEqual(attention.lengths, (64, 16, 16))
        self.assertEqual(work(attention.cost_key).flops, 4 * (64 * 64 + 2 * 16 * 16) * 576)
        reductions = [i for i, op in enumerate(graph["operators"]) if op.all_reduce_bytes]
        self.assertEqual(len(reductions), 2 * 27 + 4)
        for index in reductions:
            self.assertEqual(graph["operators"][index].kernel, "gemm_nt")
            self.assertEqual(graph["operators"][index + 1].kernel, "torch/bias_add")
        self.assertFalse(any("reshape" in op.name for op in graph["operators"]))

    def test_language_fusion_is_primitive_keys_not_a_phase_measurement(self):
        for implementation in ("transformers", "megatron", "vllm"):
            for visual in (0, 8):
                keys = vision_language_keys(32, visual, 64, 3, implementation)
                for stage in keys.values():
                    for key in stage:
                        self.assertGreater(work(key).memory_bytes, 0)
        self.assertEqual(len(vision_language_keys(32, 8, 64, 3, "megatron")["deepstack_add"]), 4)


if __name__ == "__main__":
    unittest.main()
