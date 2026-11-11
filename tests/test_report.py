"""Report windows and work volumes must not double count ranks or overlap."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from postsim.contracts import NodeState, Operation, OperationEvent
from postsim.report import write_report
from postsim.runner import Simulator
from postsim.state import StorageLedger


class ReportTests(unittest.TestCase):
    def test_node_memory_updates_include_released_views_without_unrelated_devices(self):
        simulator = object.__new__(Simulator)
        simulator.backend = SimpleNamespace(now_ns=0)
        simulator.storage = StorageLedger({'gpu:0':100, 'gpu:1':100, 'gpu:2':100})
        simulator.storage.allocate('old', 'gpu:1', 20)
        simulator.storage.bind('old_view', 'old')
        simulator.events = []
        state = NodeState(memory=(('temporary', 'gpu:0', 30),),
                          write_views=('old_view',), released_views=('old_view',))
        operation = Operation('op', 'compute', 0, 10, (), state=state)
        observer = simulator._node_observer(None, SimpleNamespace(operations=(operation,)))
        admission = simulator.storage.admit('op', state.memory, (), state.write_views,
                                            released_views=state.released_views)
        observer(OperationEvent('op', 0, 'start', 0), state)
        simulator.storage.finish(admission, completed=True)
        simulator.backend.now_ns = 10
        observer(OperationEvent('op', 0, 'complete', 10), state)
        self.assertEqual(simulator.events[0]['used_bytes'], {'gpu:0':30, 'gpu:1':20})
        self.assertEqual(simulator.events[1]['used_bytes'], {'gpu:0':0, 'gpu:1':0})
        self.assertEqual(simulator.events[1]['peak_bytes'], {'gpu:0':30, 'gpu:1':20})

    def test_internal_media_reward_and_planning_peaks_keep_their_role_and_round(self):
        summary = {"version": "test", "status": "completed", "diagnosis": None, "scope": "planning",
                   "total_ns": 42, "completed_rounds": 2, "limitations": [],
                   "storage": {"used_bytes": {"gpu:2": 20}, "peak_bytes": {"gpu:2": 98}},
                   "generation": {"round_peak_bytes": {"0": {"gpu:2": 70}, "1": {"gpu:2": 30}},
                       "media_input": {"records": [], "round_peak_bytes": {"0": {"gpu:2": 95}}},
                       "planning": {"world_model": "fixture", "world_model_ranks": [2],
                       "static_bytes_per_replica": 20, "records": [], "scope": "fixture",
                       "round_peak_bytes": {"0": {"gpu:2": 90}, "1": {"gpu:2": 40}}}}}
        summary["native_roles"] = {"score": {"scope": "frozen fixture",
            "round_peak_bytes": {"0": {"gpu:2": 80}, "1": {"gpu:2": 50}},
            "records": [{"stage": "classify", "start_ns": 10, "end_ns": 20}],
            "inference": {"requests": [{"input_tokens": 7, "latency_ns": 10}],
                "memory": {"instances": [{"weight_bytes": 20}]}, "communication": {},
                "round_peak_bytes": {"0": {"gpu:2": 98}},
                "media_input": {"round_peak_bytes": {"1": {"gpu:2": 60}}}}}}
        config = {"model": {"reward_model_name": "fixture"}, "workflow": {"algorithm": "grpo"},
                  "storage": {"capacities": {"gpu:2": 100}}}
        events = []
        for round_id in range(2):
            for role, start, end in (("generate", 0, 10), ("score", 10, 20), ("publish", 20, 21)):
                events.append({"event": "completed", "command": {"role": role, "round_id": round_id},
                               "completion": {"start_ns": 21 * round_id + start, "end_ns": 21 * round_id + end},
                               "storage": {"used_bytes": {"gpu:2": 20}}})
        with tempfile.TemporaryDirectory() as temporary:
            report = write_report(Path(temporary), summary=summary, config=config, events=events)
        self.assertEqual([row["peak_storage_gib"]["gpu:2"] for row in report["timing"]["rounds"]],
                         [98 / 2**30, 60 / 2**30])
        self.assertEqual(report["storage"]["peak_used_bytes"]["gpu:2"], 98)
        self.assertEqual(report["timing"]["total_ns"], 42)
        self.assertEqual(report["key_metrics"]["reward_model_requests"], 1)
        self.assertEqual(report["key_metrics"]["completed_requests"], 0)
        self.assertEqual(report["key_metrics"]["output_tokens"], 0)
        self.assertEqual(report["reward_model"]["input_tokens"], 7)

    def test_completed_windows_and_capacity_failure_are_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "training").mkdir()
            (output / "training/graph_0000.txt").write_text(
                "POSTSIM_DAG_V4 2 4 1 1\n0 10 0\n0 1 2 0 1\n"
                "1 0 compute 40 0 -1 -1 -1 0 0 0\n2 1 compute 40 0 -1 -1 -1 0 0 0\n"
                "3 0 all_gather 0 16 0 0 0 0 1 1 0\n4 1 transfer 0 32 -1 -1 -1 0 1 2 1 0\n")
            summary = {"version": "test", "status": "completed", "diagnosis": None, "scope": "test",
                       "total_ns": 300, "completed_rounds": 1, "limitations": [],
                       "storage": {"used_bytes": {"gpu:0": 20}, "peak_bytes": {"gpu:0": 70}},
                       "generation": {"requests": [{"request": {"sample_id": "s", "round_id": 0},
                           "input_tokens": 3, "output_tokens": 2, "end_ns": 100,
                           "latency_ns": 100, "ttft_ns": 40, "tpot_ns": 60}], "batches": [],
                           "num_preemptions": 1, "recompute_tokens": 3,
                           "memory": {"instances": [{"instance_id": 0, "ranks": [0],
                                      "kv_pool_bytes": 64, "kv_capacity_blocks": 8,
                                      "bytes_per_block": 8, "peak_npu_bytes": 136, "peak_kv_used_blocks": 2,
                                      "weight_bytes": 20, "final_kv_used_blocks": 0}]}}}
            config = {"workflow": {"algorithm": "grpo"}, "storage": {"capacities": {"gpu:0": 100}}}
            events = []
            for role, start, end in (("generate", 0, 100), ("update", 100, 280), ("publish", 280, 300)):
                command = {"role": role, "round_id": 0}
                events.extend([{"event": "admitted", "command": command, "storage": {"used_bytes": {"gpu:0": 20}}},
                    {"event": "node_start", "used_bytes": {"gpu:0": 70 if role == "update" else 30}},
                    {"event": "completed", "command": command, "completion": {"start_ns": start, "end_ns": end},
                     "storage": {"used_bytes": {"gpu:0": 20}}}])
            (output / "summary.json").write_text(json.dumps(summary))
            (output / "config.json").write_text(json.dumps(config))
            (output / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            report = write_report(output)
            self.assertEqual(report["throughput"]["whole_run"]["completed_requests"], 1)
            self.assertEqual(report["throughput"]["generation_windows"]["window_ns"], 100)
            self.assertEqual(next(iter(report)), "key_metrics")
            self.assertEqual(report["key_metrics"]["total_s"], 300 / 1e9)
            self.assertEqual(report["key_metrics"]["request_ttft_p95_s"], 40 / 1e9)
            self.assertEqual(report["key_metrics"]["peak_gpu_pool_gib"], 70 / 2**30)
            self.assertNotIn("items", report["requests"])
            self.assertEqual(report["timing"]["rounds"][0]["duration_s"], 300 / 1e9)
            self.assertEqual(report["timing"]["rounds"][0]["peak_storage_gib"]["gpu:0"], 70 / 2**30)
            self.assertEqual(report["kv_cache"]["peak_used_blocks"], 2)
            work = report["work"]["training_and_transitions"]["by_rank"]
            self.assertEqual(work["0"]["gpu_compute_service_ns"], 40)
            self.assertEqual(work["0"]["collective_payload_bytes"]["all_gather"], 16)
            self.assertEqual(work["1"]["memory_transfer_bytes"], 32)
            self.assertNotIn("link_bandwidth", report)
            summary.update(status="capacity_exceeded", diagnosis="gpu:0 cannot admit", completed_rounds=0)
            failed = write_report(output, summary=summary, config=config, events=events[:-1])
            self.assertEqual(failed["capacity"]["status"], "failed")
            self.assertFalse(failed["timing"]["rounds"][0]["completed"])
            self.assertEqual(failed["simulation"]["diagnosis"], "gpu:0 cannot admit")
