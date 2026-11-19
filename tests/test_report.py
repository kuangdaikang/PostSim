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
    def test_inference_work_includes_dp_batches_all_to_all_and_total_cpu_service(self):
        from chakra.schema.protobuf.et_def_pb2 import (ALL_TO_ALL, COMM_COLL_NODE, COMP_NODE,
            MEM_LOAD_NODE, MEM_STORE_NODE, GlobalMetadata, Node)
        from chakra.src.third_party.utils.protolib import encodeMessage
        from postsim.report import _inference_work

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            root = output / "generation/inputs/workload/model"
            inference = {"batches": []}
            for name, ranks in (("dp_0_batch0", (0, 1)), ("dp_0_batch1", (0, 1)),
                                ("instance2_batch0", (2,)), ("event_handler", (3,))):
                folder = root / name
                folder.mkdir(parents=True)
                for rank in ranks:
                    nodes = [Node(id=1, type=COMP_NODE, duration_micros=25),
                             Node(id=2, type=COMP_NODE, duration_micros=5),
                             Node(id=3, type=COMM_COLL_NODE), Node(id=4, type=MEM_LOAD_NODE),
                             Node(id=5, type=MEM_STORE_NODE)]
                    nodes[1].attr.add(name="is_cpu_op", bool_val=True)
                    nodes[2].attr.add(name="comm_type", int64_val=ALL_TO_ALL)
                    nodes[2].attr.add(name="comm_size", int64_val=32)
                    nodes[3].attr.add(name="tensor_size", uint64_val=64)
                    nodes[4].attr.add(name="tensor_size", uint64_val=128)
                    with (folder / f"llm.{rank}.et").open("wb") as stream:
                        encodeMessage(stream, GlobalMetadata())
                        for node in nodes:
                            encodeMessage(stream, node)
                if name != "event_handler":
                    inference["batches"].append({"host_services": [
                        {"rank": rank, "service_ns": 50, "overlapped_ns": 45} for rank in ranks]})
            work = _inference_work(output, inference, "generation")
            self.assertEqual(work["rank_graphs"], 5)
            self.assertEqual(set(work["by_rank"]), {"0", "1", "2"})
            self.assertEqual(work["by_rank"]["0"], {"nodes": 10, "gpu_compute_service_ns": 50,
                "host_service_ns": 100, "collective_payload_bytes": {"all_to_all": 64},
                "memory_transfer_bytes": 384})
            self.assertEqual(work["by_rank"]["2"]["nodes"], 5)
            self.assertIs(_inference_work(Path("not_retained"), {"work": work}, "generation"), work)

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
            (output / "training/run_0000").mkdir(parents=True)
            (output / "training/run_0000/summary.json").write_text(json.dumps({"work": {
                "status": "available", "graphs": 1, "by_rank": {
                    "0": {"nodes": 2, "gpu_compute_service_ns": 40, "host_service_ns": 0,
                          "collective_payload_bytes": {"all_gather": 16}, "memory_transfer_bytes": 0},
                    "1": {"nodes": 2, "gpu_compute_service_ns": 40, "host_service_ns": 0,
                          "collective_payload_bytes": {}, "memory_transfer_bytes": 32}}}}))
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
