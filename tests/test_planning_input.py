"""Fixed planning membership and dependency contracts; no model execution."""
from dataclasses import asdict
import json
import unittest
from types import SimpleNamespace

from postsim.workload import Workload
from postsim.planning import PlanningGeneration


def two_step_round():
    return {
        "samples": [dict(sample_id=f"s{i}", group_id=f"g{i // 2}", prompt_tokens=8, output_tokens=2,
            media=[dict(media_id="video", kind="video", grid_thw=[1, 2, 2], token_spans=[[1, 1]])])
            for i in range(4)],
        "training": {"epochs": [[["s0", "s1", "s2", "s3"]]]},
        "planning": [
            {"sample_ids": ["s0", "s1"], "world_calls": [{"replica": 0,
                "action_sample_ids": ["s0", "s0", "s1"], "predicted_frames": 2,
                "consumers": [{"request_index": 0, "sample_id": sample, "media_id": "video"}
                              for sample in ("s2", "s3")]}]},
            {"sample_ids": ["s2", "s3"], "world_calls": []},
        ],
    }


class PlanningInputTests(unittest.TestCase):
    def test_fixed_batches_and_reused_output_have_distinct_training_samples(self):
        round_input, = Workload([two_step_round()]).rounds
        first, second = round_input.planning
        call, = first.world_calls
        self.assertEqual(first.sample_ids, ("s0", "s1"))
        self.assertEqual(second.sample_ids, ("s2", "s3"))
        self.assertEqual(call.action_sample_ids, ("s0", "s0", "s1"))
        self.assertEqual(call.batch, 3)
        self.assertEqual(tuple(item.sample_id for item in call.consumers), ("s2", "s3"))
        # CPU source preparation serializes the same round, while reading only
        # samples/epochs for batching; planning adds no numerical model inputs.
        serialized = json.loads(json.dumps(asdict(round_input)))
        self.assertEqual(serialized["epochs"], [[["s0", "s1", "s2", "s3"]]])
        self.assertEqual(len(serialized["samples"]), 4)
        self.assertEqual(serialized["planning"][0]["world_calls"][0]["predicted_frames"], 2)

    def test_output_cannot_feed_current_or_previous_action(self):
        raw = two_step_round()
        raw["planning"][0]["world_calls"][0]["consumers"][0]["sample_id"] = "s0"
        with self.assertRaisesRegex(ValueError, "later planning step"):
            Workload([raw])
        raw = two_step_round()
        raw["planning"][0]["world_calls"][0]["action_sample_ids"] = ["s2"]
        with self.assertRaisesRegex(ValueError, "current planning step"):
            Workload([raw])

    def test_policy_window_keeps_full_world_prediction(self):
        raw = two_step_round()
        call = raw['planning'][0]['world_calls'][0]
        call['predicted_frames'] = 16
        for consumer in call['consumers']:
            consumer.update(frame_start=12, frame_count=4)
        for sample in raw['samples'][2:]:
            sample['media'][0].update(grid_thw=[2, 2, 2], token_spans=[[1, 2]])
        workload = Workload([raw])
        policy = SimpleNamespace(backend=None, media_inputs=SimpleNamespace())
        model = SimpleNamespace(layout={'static_bytes': 1})
        PlanningGeneration(policy, workload, model,
            {'transfer_paths': {}, 'cpu': {'memory_bandwidth_bytes_per_s': 1}},
            {'world_model_ranks': [2]}, {'temporal_patch_size': 2}, 0)
        parsed = workload.rounds[0].planning[0].world_calls[0]
        self.assertEqual(parsed.predicted_frames, 16)
        self.assertEqual(parsed.consumers[0].consumed_frames(16), 4)
        call['consumers'][0]['frame_start'] = 13
        with self.assertRaisesRegex(ValueError, 'frame window'):
            Workload([raw])


if __name__ == "__main__":
    unittest.main()
