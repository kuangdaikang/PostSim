import unittest

from postsim.world_model import (DECODE_CONTEXT_INPUT, DECODE_FUTURE_INPUT, DECODE_OUTPUT,
                                ENCODE_INPUT, ENCODE_OUTPUT, codec_operators, language_config,
                                world_layout, world_operator_work)


def world_config():
    return dict(model_type="ivideogpt", checkpoint="thuml/ivideogpt-bair-64-act-cond",
        parameter_dtype="float32", compute_dtype="bfloat16",
        action_dimensions=4, generation=dict(do_sample=True, temperature=1.0, top_k=100),
        transformer_config=dict(model_type="llama", hidden_size=768, intermediate_size=3072,
            num_hidden_layers=12, num_attention_heads=12, num_key_value_heads=12,
            max_position_embeddings=1024, vocab_size=16386, tie_word_embeddings=False),
        tokenizer_config=dict(_class_name="CompressiveVQModel", context_length=1, resolution=64,
            block_out_channels=[128, 256, 512], latent_channels=64, layers_per_block=2,
            in_channels=3, out_channels=3, norm_num_groups=32, num_vq_embeddings=8192,
            num_dyn_embeddings=8192, patch_size=4, max_att_resolution=16, norm_type="group",
            act_fn="silu", mid_block_add_attention=False,
            down_block_types=["DownEncoderBlock2D"] * 3,
            up_block_types=["UpDecoderBlock2D"] * 3))


class WorldModelTests(unittest.TestCase):
    def test_resident_structure_matches_official_cpu_checkpoint_inventory(self):
        layout = world_layout(world_config())
        self.assertEqual(layout["codec_parameter_bytes"], 455325976)
        self.assertEqual(layout["language_parameter_bytes"], 553752576)
        self.assertEqual(layout["buffer_bytes"], 7341568)
        self.assertEqual(layout["static_bytes"], 1016420120)
        self.assertEqual(layout["codec_parameter_tensor_count"], 420)
        self.assertEqual(layout["language_parameter_tensor_count"], 113)
        self.assertEqual((layout["context_tokens"], layout["frame_tokens"]), (257, 16))
        self.assertFalse(layout["cross_frame_kv_cache"])
        self.assertEqual(language_config(world_config())["hidden_size"], 768)

    def test_codec_graph_has_real_operator_keys_and_condition_lifetimes(self):
        for phase, external, expected_output in (
            ("encode", {ENCODE_INPUT}, ENCODE_OUTPUT),
            ("decode", {DECODE_CONTEXT_INPUT, DECODE_FUTURE_INPUT}, DECODE_OUTPUT),
        ):
            operators = codec_operators(world_config(), 2, 4, phase)
            known, consumers = set(external), {}
            for op in operators:
                self.assertLessEqual(set(op.inputs), known)
                for name in op.inputs:
                    consumers.setdefault(name, []).append(op.name)
                for output in op.outputs:
                    self.assertNotIn(output.name, known)
                    known.add(output.name)
                    self.assertGreater(output.nbytes, 0)
                work = world_operator_work(op.cost_key)
                self.assertGreater(work.flops + work.memory_bytes, 0)
            self.assertEqual(operators[-1].outputs[0].name, expected_output)
            self.assertFalse(any("phase" in op.kernel or "predict" in op.kernel for op in operators))
            if phase == "encode":
                self.assertEqual(operators[-1].outputs[0].shape, (2, 257))
                self.assertTrue(any("cond_encoder.cross_att_blocks" in op.name for op in operators))
                self.assertTrue(any("placeholder" in op.name for op in operators))
                # Residual tensors and context features survive to their actual consumers.
                self.assertGreaterEqual(len(consumers["encode/encoder.conv_in"]), 2)
                self.assertTrue(any("cond_encoder.cross_att_blocks.0.kv_norm" in name
                                    for name in consumers["encode/encoder.down_blocks.1.downsample"]))
            else:
                self.assertEqual(operators[-1].outputs[0].shape, (2, 5, 3, 64, 64))
                self.assertTrue(any(op.kernel == "torch/resize" for op in operators))
                self.assertTrue(any(op.shape[0] == 8 for op in operators if op.kernel == "torch/conv2d"))

    def test_architecture_and_horizon_cannot_be_inferred_from_a_cost_row(self):
        config = world_config()
        with self.assertRaisesRegex(ValueError, "position window"):
            codec_operators(config, 1, 46, "encode")
        config["parameter_dtype"] = "bfloat16"
        with self.assertRaisesRegex(ValueError, "FP32/BF16"):
            world_layout(config)


if __name__ == "__main__":
    unittest.main()
