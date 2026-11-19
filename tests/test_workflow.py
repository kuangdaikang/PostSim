"""Generation inputs remain distinct from captured training tensors."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from postsim.contracts import Capabilities, Completion, ExecutionPlan, GeneratedSample
from postsim.runner import Simulator
from postsim.state import VersionState
from postsim.workflow import SyncRL
from postsim.workload import Workload


def round_input():
    return {"samples": [
        {"sample_id": "a", "group_id": "g", "prompt_tokens": 10,
         "generation_prompt_tokens": 15, "output_tokens": 4},
        {"sample_id": "b", "group_id": "g", "prompt_tokens": 20, "output_tokens": 6}],
        "generation_sample_ids": ["b", "a"],
        "training": {"epochs": [[["b", "a"]]]}}


class WorkflowInputTests(unittest.TestCase):
    def test_rollout_order_and_lengths_do_not_change_later_role_inputs(self):
        class Backend:
            now_ns = 0
            capabilities = Capabilities((0,), (), "control-only test", False)

            def close(self):
                pass

        backend, seen = Backend(), {}

        class Roles:
            def attach_storage(self, storage):
                pass

            def prepare(self, command, outcomes, samples):
                seen[command.role] = (command, [(o.request.sample_id, o.request.prompt_tokens)
                                               for o in outcomes], tuple(samples))
                return (ExecutionPlan(command, (), (), (), (), "control-only test",
                                      optimizer_step=0 if command.role == "update" else None),)

            def execute(self, plan, outcomes):
                start = backend.now_ns
                backend.now_ns += 1
                return Completion(plan.execution_id, start, backend.now_ns, ((0, backend.now_ns),))

            def report(self):
                return {}

        roles = Roles()
        workload = Workload([round_input()])
        config = {"scope": "generation/training input separation", "limitations": [],
                  "workflow": {"reference": True},
                  "storage": {"capacities": {"gpu:0": 1}, "allocations": []}}
        executors = {role: roles for role in
                     ("generate", "score", "old_log_prob", "reference", "advantage", "update", "publish")}
        with tempfile.TemporaryDirectory() as temporary, patch("postsim.report.write_report"):
            summary = Simulator(config, backend, workload, None, role_executors=executors).run(Path(temporary))
        self.assertEqual(summary["status"], "completed", summary["diagnosis"])
        self.assertEqual(seen["generate"][0].sample_ids, ("b", "a"))
        self.assertEqual(seen["generate"][1], [("b", 20), ("a", 15)])
        for role in executors.keys() - {"generate"}:
            self.assertEqual(seen[role][1:], ([("a", 10), ("b", 20)], ("a", "b")))
        self.assertEqual(seen["update"][0].steps[0].sample_ids, ("b", "a"))
        self.assertEqual(summary["versions"]["training_version"], 1)
        self.assertEqual(summary["versions"]["published_version"], 1)

    def test_generation_order_must_cover_each_training_sample_once(self):
        for ids in (["a"], ["a", "a"], ["a", "unknown"]):
            entry = deepcopy(round_input())
            entry["generation_sample_ids"] = ids
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "permutation"):
                Workload([entry])

    def test_generation_media_positions_do_not_replace_training_media(self):
        entry = round_input()
        sample = entry["samples"][0]
        common = {"media_id": "video", "kind": "video", "grid_thw": [2, 2, 4]}
        sample["media"] = [{**common, "token_spans": [[2, 2], [7, 2]]}]
        sample["generation_media"] = [{**common, "token_spans": [[4, 2], [10, 2]]}]
        workload = Workload([entry])
        workflow = SyncRL(workload)
        versions = VersionState()
        command = workflow.next_command(versions)
        requests = workflow.requests(versions)
        self.assertEqual(requests[1].media[0].token_spans, ((4, 2), (10, 2)))
        generated = tuple(GeneratedSample(r, workload.resolve(r).output_tokens, "synthetic") for r in requests)
        workflow.completed(command, generated)
        self.assertEqual(workflow.generated["a"].request.media[0].token_spans, ((2, 2), (7, 2)))
        self.assertEqual(workload.rounds[0].samples[0].media[0].token_spans, ((2, 2), (7, 2)))


if __name__ == "__main__":
    unittest.main()
