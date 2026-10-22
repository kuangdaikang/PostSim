import unittest

from postsim.experiments.verl_omission import timing_ablation


class OmissionTests(unittest.TestCase):
    def test_nested_sleep_and_parallel_workers_are_subtracted_once(self):
        records, steps = [], []
        for step in (1, 2):
            offset, identifier = step * 20, step * 3
            for phase, span, parent, start, end in (
                ("sample_and_update", identifier, None, 0, 8),
                ("rollout_sleep_barrier", identifier + 1, identifier, 4, 5),
                ("publish_barrier", identifier + 2, None, 8, 10),
            ):
                common = {"phase": phase, "span_id": span, "parent_span_id": parent,
                          "pid": 1, "metadata": {"global_step": step}}
                records.extend([
                    {**common, "event": "begin", "monotonic_ns": (offset + start) * 10**9},
                    {**common, "event": "end", "monotonic_ns": (offset + end) * 10**9,
                     "elapsed_ns": (end - start) * 10**9, "status": "completed"},
                ])
            # Two rank spans describe the same publication, not two extra phases.
            records.extend({"phase": "weight_sync", "pid": pid, "event": "end",
                            "elapsed_ns": 2 * 10**9} for pid in (2, 3))
            steps.append({"step": step, "metrics": {"timing_s/step": 10, "timing_s/update_weights": 2}})
        result = timing_ablation({"steps": steps}, records)
        self.assertEqual(result["steps"][1]["omit_publication_estimate_s"], 8)
        self.assertEqual(result["steps"][1]["omit_sleep_and_publication_estimate_s"], 7)
        self.assertEqual(result["post_first_step"]["omit_sleep_and_publication_error_pct"], 30)


if __name__ == "__main__":
    unittest.main()
