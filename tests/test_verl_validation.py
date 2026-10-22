import json
from pathlib import Path
import tempfile
import unittest

from postsim.experiments.verl_compare import compare
from postsim.experiments.verl_report import summarize


class NativeReportTests(unittest.TestCase):
    def test_preserved_trainer_stdout_supplements_missing_console_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "manifest.json").write_text(json.dumps({
                "status": "completed", "probe_mode": "timing", "gpus": [0, 1], "overrides": [
                    "trainer.total_training_steps=3", "data.max_response_length=1024",
                    "data.train_batch_size=2", "actor_rollout_ref.rollout.n=4"]}))
            lines = [f"step:{step} - response_length/max:256 - response_length/clip_ratio:0.5 - "
                     f"actor/perf/max_memory_allocated_gb:{70 + step} - "
                     f"actor/perf/max_memory_reserved_gb:{80 + step}\n" for step in (1, 2, 3)]
            (case / "runtime.log").write_text(lines[0] + lines[1] + lines[0])
            partial = summarize(case)
            self.assertFalse(partial["checks"]["native_step_metrics_complete"])
            self.assertFalse(partial["driver_console_metrics_complete"])
            self.assertEqual([s["step"] for s in partial["steps"]], [1, 2])

            (case / "trainer_stdout.log").write_text("".join(lines))
            (case / "observations").mkdir()
            records = []
            for span, phase in enumerate(("rollout_sleep_barrier", "publish_barrier"), 1):
                common = {"pid": 1, "span_id": span, "phase": phase, "metadata": {"global_step": 3}}
                records.append({**common, "event": "begin", "monotonic_ns": span * 10**10})
                records.append({**common, "event": "end", "monotonic_ns": span * 10**10 + 2 * 10**9,
                                "elapsed_ns": 2 * 10**9, "status": "completed", "memory": {"nvml_devices": []}})
            (case / "observations/pid-1.jsonl").write_text("\n".join(map(json.dumps, records)))
            report = summarize(case)
            self.assertTrue(report["checks"]["native_step_metrics_complete"])
            self.assertFalse(report["driver_console_metrics_complete"])
            self.assertEqual([s["step"] for s in report["steps"]], [1, 2, 3])
            self.assertEqual([s["metric_source"] for s in report["steps"]],
                             ["runtime.log", "runtime.log", "trainer_stdout.log"])
            last = report["steps"][-1]
            self.assertEqual(last["metrics"]["actor/perf/max_memory_allocated_gb"], 73)
            self.assertEqual(last["metrics"]["actor/perf/max_memory_reserved_gb"], 83)
            self.assertEqual(last["configured_response_cap_hit_ratio"], 0)
            self.assertEqual(report["state_snapshots"], [
                {"phase": phase, "step": 3, "elapsed_s": 2, "devices": []}
                for phase in ("rollout_sleep_barrier", "publish_barrier")])


class ComparisonTests(unittest.TestCase):
    def test_continuous_window_sleep_counting_and_same_run_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            analysis, simulation = case / "analysis", case / "simulation"
            analysis.mkdir()
            simulation.mkdir()
            phases = {"generate": 4, "sleep": 1, "old_log_prob": 1,
                      "reference": 2, "update": 6, "publish": 1}
            metrics = {"timing_s/gen": 5, "timing_s/old_log_prob": 1,
                       "timing_s/ref": 2, "timing_s/update_actor": 6, "timing_s/update_weights": 1}
            config = {"role_models": {"source": str(analysis / "source/workload.json")},
                      "workload": str(analysis / "workload.json")}
            snapshots = [{"phase": "rollout_sleep_barrier", "step": step, "elapsed_s": 2}
                         for step in (1, 2)]
            files = {
                analysis / "native_report.json": {"steps": [{"step": 1, "metrics": metrics},
                                                              {"step": 2, "metrics": metrics}],
                                                   "state_snapshots": snapshots},
                analysis / "summary.json": {
                    "native_checks": {}, "batching_matches": True, "costs": {"missing": 0},
                    "controller_windows": [
                        {"step": 1, "controller_window_s": 10, "publish_to_publish_s": None},
                        {"step": 2, "controller_window_s": 18, "publish_to_publish_s": 20}]},
                simulation / "summary.json": {"status": "completed", "completed_rounds": 2,
                                               "storage": {"peak_bytes": {}}},
                simulation / "config.json": config,
            }
            for path, value in files.items():
                path.write_text(json.dumps(value))
            events = [{"event": "completed", "command": {"round_id": r, "role": role},
                       "completion": {"start_ns": 0, "end_ns": seconds * 10**9}}
                      for r in (0, 1) for role, seconds in phases.items()]
            (simulation / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
            result = compare(case, simulation)
            self.assertEqual(result["after_first_step"],
                             {"native_s": 20, "simulation_s": 15, "relative_error": -0.25})
            self.assertEqual(result["rounds"][1]["stages"][0]["simulation_s"], 5)
            self.assertEqual(result["rounds"][1]["native_stage_sum_s"], 15)
            self.assertEqual(result["rounds"][1]["controller_residual_s"], 3)
            self.assertEqual(result["rounds"][1]["interstep_gap_s"], 2)
            self.assertIsNone(result["rounds"][0]["interstep_gap_s"])
            self.assertEqual(result["after_first_step_stages"][0],
                             {"role": "generate", "simulation_s": 5, "native_s": 5,
                              "error_s": 0, "relative_error": 0, "native_sleep_s": 2, "simulated_sleep_s": 1,
                              "native_gen_excluding_sleep_s": 3, "simulated_gen_excluding_sleep_s": 4})
            self.assertEqual(result["rounds"][1]["stages"][0]["native_sleep_s"], 2)
            self.assertEqual(result["rounds"][1]["stages"][0]["native_gen_excluding_sleep_s"], 3)
            partial_metrics = {k: v for k, v in metrics.items() if k != "timing_s/ref"}
            (analysis / "native_report.json").write_text(json.dumps({"state_snapshots": snapshots, "steps": [
                {"step": 1, "metrics": metrics}, {"step": 2, "metrics": partial_metrics}]}))
            partial = compare(case, simulation)
            self.assertIsNone(partial["rounds"][1]["native_stage_sum_s"])
            self.assertIsNone(partial["rounds"][1]["controller_residual_s"])
            self.assertEqual(partial["rounds"][1]["interstep_gap_s"], 2)
            self.assertEqual(partial["after_first_step_stages"][2],
                             {"role": "reference", "simulation_s": 2, "native_s": None,
                              "error_s": None, "relative_error": None})
            self.assertEqual(partial["after_first_step_stages"][0], result["after_first_step_stages"][0])
            config["workload"] = str(case / "different_run/workload.json")
            (simulation / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "this run's complete workload"):
                compare(case, simulation)


if __name__ == "__main__":
    unittest.main()
