import csv
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from postsim.backends.simai import SimAISimulation
from postsim.backends.simai_dag import SimAIDagBackend
from postsim.backends.astra import NativeAstraBackend
from postsim.backends.synchronous import SynchronousBackends
from postsim.contracts import Command, ExecutionPlan, NodeState, Operation
from postsim.errors import BackendFailure, Unsupported
from postsim.models import RoleModels
from fixtures import inputs, BINARY, ASTRA, SERVING


class SimAIEventProtocolTests(unittest.TestCase):
    def test_timeout_tracks_valid_events_and_cleans_up_a_stalled_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            timeout_s = 0.6
            script = """
import sys
import time
for line in (
    'PostSimTask start 0 1 0 1 first dag compute 0 10',
    'PostSimTask complete 0 1 10',
    'PostSimTask start 0 2 10 2 second dag compute 0 10',
    'PostSimTask complete 0 2 20',
    'PostSimRank complete 0 20',
):
    time.sleep(0.2)
    print(line, flush=True)
    assert input() == 'continue'
"""
            events = []
            start = time.monotonic()
            result = SimAISimulation._interact(
                [sys.executable, "-u", "-c", script], output, os.environ.copy(), 1, events.append, timeout_s)
            self.assertGreater(time.monotonic() - start, timeout_s)
            self.assertEqual(result, (0, {0: 20}, 5))
            self.assertEqual([event["phase"] for event in events],
                             ["start", "complete", "start", "complete", "rank_complete"])

            children = []
            popen = subprocess.Popen

            def launch(*args, **kwargs):
                process = popen(*args, **kwargs)
                children.append(process)
                return process

            stalled = "import time\nwhile True:\n print('ordinary log', flush=True)\n time.sleep(0.05)\n"
            with patch("postsim.backends.simai.subprocess.Popen", side_effect=launch):
                with self.assertRaisesRegex(BackendFailure, "event timeout"):
                    SimAISimulation._interact(
                        [sys.executable, "-u", "-c", stalled], output, os.environ.copy(), 1, events.append, timeout_s)
            self.assertIsNotNone(children[0].poll())
            self.assertIn("ordinary log", (output / "native.log").read_text())


@unittest.skipUnless(BINARY.is_file(), "Build the native SimAI/ns-3 DAG frontend first")
class SimAIDagTests(unittest.TestCase):
    def test_flowsim_switch_links_do_not_require_packet_ecn_thresholds(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs(output, ranks=2)
            (output / "topology.txt").write_text(
                "3 2 0 1 2 H100\n2\n0 2 320Gbps 25ns 0\n1 2 320Gbps 25ns 0\n")
            config = (output / "network.conf").read_text()
            for key in ("KMIN_MAP", "KMAX_MAP", "PMAX_MAP"):
                config = re.sub(rf"(?m)^{key} .*$", f"{key} 0", config)
            (output / "network.conf").write_text(config)
            plan = ExecutionPlan(Command("switch", "update", 0, (), 0), tuple(
                Operation(f"reduce/r{rank}", "all_reduce", rank, 0,
                    communication_bytes=65536, state=NodeState()) for rank in range(2)),
                (), (), (), "synthetic")
            backend = SimAIDagBackend(SimAISimulation(BINARY, network_backend="flowsim"),
                output / "topology.txt", output / "network.conf", output / "flowsim")
            events = []
            completion = backend.execute(plan, on_operation=events.append)
            self.assertEqual(len(events), 4)
            self.assertTrue(all(end > 0 for _, end in completion.per_rank))

    def test_small_allreduce_preserves_payload_and_finishes_on_every_rank(self):
        for network in ("flowsim", "ns3"):
            for ranks in (2, 4, 8):
                with self.subTest(network=network, ranks=ranks), tempfile.TemporaryDirectory() as temporary:
                    output = Path(temporary)
                    inputs(output, ranks=ranks)
                    backend = SimAIDagBackend(SimAISimulation(BINARY, network_backend=network),
                        output / "topology.txt", output / "network.conf", output / "backend")
                    for index, payload in enumerate((4, 8, 65536)):
                        operations = tuple(Operation(f"reduce/r{rank}", "all_reduce", rank, 0,
                            communication_bytes=payload, state=NodeState()) for rank in range(ranks))
                        plan = ExecutionPlan(Command("scalar", "update", 0, (), 0),
                            operations, (), (), (), "synthetic")
                        events = []
                        result = backend.execute(plan, on_operation=events.append)
                        self.assertEqual(len(events), 2 * ranks)
                        self.assertTrue(all(end > result.start_ns for _, end in result.per_rank))
                        run = output / f"backend/run_{index:04}"
                        with (run / "ncclFlowModel_detailed_flows.csv").open() as stream:
                            flows = list(csv.DictReader(stream))
                        self.assertTrue(all(row["collective"].endswith(f"_{payload}") for row in flows))
                        self.assertEqual(sum(int(row["flow_size"]) for row in flows), 2 * (ranks - 1) * payload)
                        self.assertTrue(all(int(row["flow_size"]) > 0 for row in flows))
                        self.assertEqual(backend.runs[index]["rank0_streams_injected"], 1)
                        if payload < ranks:
                            ordered = sorted(flows, key=lambda row: int(row["chunk_id"]))
                            self.assertEqual(len(ordered), 2 * (ranks - 1))
                            self.assertTrue(all(int(row["flow_size"]) == payload for row in ordered))
                            self.assertTrue(all(a["dest"] == b["src"] for a, b in zip(ordered, ordered[1:])))

    @unittest.skipUnless(ASTRA.is_file() and importlib.util.find_spec("chakra"), "Requires serving ASTRA/Chakra")
    def test_separate_world_replica_preserves_policy_collectives_and_shared_clock(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs(output, ranks=3)
            (output / "topology.txt").write_text(
                "3 3 0 0 3 H100\n0 1 720Gbps 25ns 0\n0 2 720Gbps 25ns 0\n1 2 720Gbps 25ns 0\n")
            native = SimAIDagBackend(SimAISimulation(BINARY), output / "topology.txt", output / "network.conf",
                output / "training", groups={"policy": (0, 1)}, group_strategies={"policy": "dp"})
            backend = SynchronousBackends(NativeAstraBackend(SERVING, output / "serving", ranks=2),
                                          training_backend=native)
            try:
                self.assertEqual(backend.capabilities.ranks, (0, 1, 2))
                first = ExecutionPlan(Command("first", "score", 0, (), 0),
                    tuple(Operation(f"first/r{r}", "compute", r, 1000) for r in (0, 1)), (), (), (), "synthetic")
                backend.execute(first)
                start = backend.now_ns
                world = ExecutionPlan(Command("world", "world_predict", 0, (), 0),
                    (Operation("world/call", "compute", 2, 100000, state=NodeState()),), (), (), (), "synthetic")
                observed = []
                result = backend.execute(world, on_operation=observed.append)
                self.assertEqual(result.end_ns - start, 100000)
                self.assertEqual([event.time_ns for event in observed], [start, result.end_ns])
                command = Command("actor", "update", 0, (), 0)
                plan = ExecutionPlan(command, tuple(Operation(f"r{r}/gather", "all_gather", r, 0,
                    communication_bytes=65536, state=NodeState()) for r in (0, 1)), (), (), (), "synthetic")
                models = RoleModels({"update": SimpleNamespace(prepare=lambda *args: (plan,))},
                                    default_communication_group="policy")
                mapped, = models.prepare(command, (), {})
                self.assertTrue(all(op.communication_group == "policy" for op in mapped.operations))
                events = []
                completion = backend.execute(mapped, on_operation=events.append)
                self.assertEqual(completion.start_ns, result.end_ns)
                self.assertGreater(completion.end_ns, result.end_ns)
                self.assertEqual({event.rank for event in events}, {0, 1})
                self.assertEqual(native.groups["world"], (0, 1, 2))
            finally:
                backend.close()

    def test_native_payloads_dependencies_and_compute_communication_overlap(self):
        for network in ("ns3", "flowsim"):
            with self.subTest(network=network):
                self._check_native_dag(network)

    def _check_native_dag(self, network):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs(output, ranks=2)
            simulation = SimAISimulation(BINARY) if network == "flowsim" else SimAISimulation(BINARY, network_backend=network)
            backend = SimAIDagBackend(simulation, output / "topology.txt",
                                     output / "network.conf", output / "backend")
            operations = []
            for rank in range(2):
                prefix = f"r{rank}"
                operations.extend((
                    Operation(prefix + "/input", "compute", rank, 1000 * (rank + 1), state=NodeState()),
                    Operation(prefix + "/gather", "all_gather", rank, 0, (prefix + "/input",),
                              communication_bytes=65536, state=NodeState()),
                    Operation(prefix + "/independent", "compute", rank, 20000000, (prefix + "/input",), state=NodeState()),
                    Operation(prefix + "/scatter", "reduce_scatter", rank, 0, (prefix + "/gather",),
                              communication_bytes=131072, state=NodeState()),
                    Operation(prefix + "/norm", "all_reduce", rank, 0, (prefix + "/scatter",),
                              communication_bytes=4, state=NodeState()),
                    Operation(prefix + "/join", "compute", rank, 1000,
                              (prefix + "/norm", prefix + "/independent"), state=NodeState())))
            plan = ExecutionPlan(Command("actor", "update", 0, (), 0), tuple(operations), (), (), (), "synthetic")
            events = []

            def observe(event):
                self.assertEqual(event.time_ns, backend.now_ns)
                events.append(event)

            with patch.dict(os.environ, {"AS_LOG_LEVEL": "0"}):
                completion = backend.execute(plan, on_operation=observe)
            self.assertEqual({rank for rank, _ in completion.per_rank}, {0, 1})
            times = {(e.operation_id, e.phase): e.time_ns for e in events}
            for op in operations:
                for parent in op.depends_on:
                    self.assertGreaterEqual(times[op.operation_id, "start"], times[parent, "complete"])
            for rank in range(2):
                self.assertLess(times[f"r{rank}/gather", "start"], times[f"r{rank}/independent", "complete"])
                self.assertLess(times[f"r{rank}/independent", "start"], times[f"r{rank}/gather", "complete"])
            with (output / "backend/run_0000/ncclFlowModel_detailed_flows.csv").open() as stream:
                flows = list(csv.DictReader(stream))
            for rank in range(2):
                # AG uses local input; native AG/RS both normalize to a 131072-byte full tensor.
                for op, sent_bytes in (("2", 65536), ("1", 65536), ("3", 4)):
                    sent = [f for f in flows if f["op"] == op and int(f["src"]) == rank]
                    self.assertEqual(sum(int(f["flow_size"]) for f in sent), sent_bytes)
                    self.assertTrue(all(f["collective"].startswith("DP_") for f in sent))
            self.assertEqual(backend.runs[0]["rank0_streams_injected"], 3)
            self.assertEqual(backend.runs[0]["network_backend"], network)
            self.assertEqual(len(events), 2 * len(operations))
            work = backend.runs[0]["work"]
            self.assertEqual(work["graphs"], 1)
            for rank in range(2):
                record = work["by_rank"][str(rank)]
                self.assertEqual(record["nodes"], 6)
                self.assertEqual(record["gpu_compute_service_ns"], 20_001_000 + 1000 * (rank + 1))
                self.assertEqual(record["collective_payload_bytes"],
                                 {"all_gather": 65536, "reduce_scatter": 131072, "all_reduce": 4})
            # Packet-mode send completion must not fire once per packet.
            if network == "ns3":
                log = (output / "backend/run_0000/communication.log").read_text()
                completed_sends = re.findall(r"\[Packet sent from NIC\] send finish", log)
                self.assertEqual(len(completed_sends), len(flows))
                fct_rows = (output / "backend/run_0000/fct_output_file.txt").read_text().splitlines()
                self.assertEqual(len(completed_sends), len(fct_rows))
            else:
                self.assertEqual((output / "backend/run_0000/fct_output_file.txt").read_text(), "")
            malformed = replace(plan, operations=tuple(replace(op, communication_bytes=8)
                                if op.operation_id == "r1/norm" else op for op in operations))
            with self.assertRaisesRegex(Unsupported, "matching collectives"):
                backend.execute(malformed, on_operation=observe)
            self.assertEqual(backend.now_ns, completion.end_ns)

    def test_asymmetric_cross_node_groups_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs(output, ranks=4)
            topology = output / "topology.txt"
            topology.write_text(topology.read_text().replace("5 4 1 0 4 H100", "5 2 1 0 4 H100"))
            with self.assertRaisesRegex(Unsupported, "symmetric communicator"):
                SimAIDagBackend(SimAISimulation(BINARY), topology, output / "network.conf",
                    output / "backend", groups={"irregular": (0, 1, 2)},
                    group_strategies={"irregular": "tp"})

    def test_variable_alltoall_preserves_peer_bytes_and_zero_network_participant(self):
        # Rank 3 retains only local work; the other ranks exchange unequal amounts.
        matrices = (((4096, 8192, 16384, 0), (12288, 4096, 4096, 0),
                     (4096, 32768, 8192, 0), (0, 0, 0, 4096)),
                    ((0, 8192), (0, 0)))  # Rank 1 has no output but must receive.
        for network, matrix in ((network, matrix) for network in ("flowsim", "ns3") for matrix in matrices):
            with self.subTest(network=network, ranks=len(matrix)), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary)
                inputs(output, ranks=len(matrix))
                backend = SimAIDagBackend(SimAISimulation(BINARY, network_backend=network),
                    output / "topology.txt", output / "network.conf", output / "backend")
                operations = tuple(Operation(f"exchange/r{rank}", "all_to_all", rank, 0,
                    communication_bytes=sum(matrix[rank]), peer_bytes=matrix, state=NodeState()) for rank in range(len(matrix)))
                plan = ExecutionPlan(Command("variable", "update", 0, (), 0), operations, (), (), (), "synthetic")
                events = []
                completion = backend.execute(plan, on_operation=events.append)
                self.assertEqual(len(events), 2 * len(matrix))
                self.assertGreater(completion.end_ns, 0)
                self.assertGreater(dict(completion.per_rank)[1], completion.start_ns)
                with (output / "backend/run_0000/ncclFlowModel_detailed_flows.csv").open() as stream:
                    flows = list(csv.DictReader(stream))
                actual = {}
                for flow in flows:
                    pair = int(flow["src"]), int(flow["dest"])
                    actual[pair] = actual.get(pair, 0) + int(flow["flow_size"])
                self.assertEqual(actual, {(i, j): count for i, row in enumerate(matrix)
                                          for j, count in enumerate(row) if i != j and count})
                invalid = replace(plan, operations=(replace(operations[0], communication_bytes=1), *operations[1:]))
                with self.assertRaisesRegex(ValueError, "peer matrix"):
                    backend.execute(invalid, on_operation=lambda event: None)

    def test_native_subgroups_have_independent_sequences_and_payloads(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            inputs(output, ranks=4)
            backend = SimAIDagBackend(SimAISimulation(BINARY), output / "topology.txt",
                output / "network.conf", output / "backend",
                groups={"fast": (0, 2), "slow": (1, 3)},
                group_strategies={"fast": "tp", "slow": "dp"})
            operations = []
            for rank in range(4):
                name = f"r{rank}/prepare"
                operations.append(Operation(name, "compute", rank,
                    1000 if rank in (0, 2) else 2_000_000, state=NodeState()))
                kinds = (("all_gather", 65536), ("reduce_scatter", 131072),
                         ("all_to_all", 8192), ("all_reduce", 4096)) if rank in (0, 2) else (("all_reduce", 8192),)
                for kind, payload in kinds:
                    operation_id = f"r{rank}/{kind}"
                    operations.append(Operation(operation_id, kind, rank, 0, (name,),
                        communication_bytes=payload, communication_group="fast" if rank in (0, 2) else "slow",
                        state=NodeState()))
                    name = operation_id
            plan = ExecutionPlan(Command("groups", "update", 0, (), 0), tuple(operations), (), (), (), "synthetic")
            events = []
            backend.execute(plan, on_operation=events.append)
            times = {(event.operation_id, event.phase): event.time_ns for event in events}
            self.assertLess(times["r0/all_reduce", "complete"], times["r1/prepare", "complete"])
            with (output / "backend/run_0000/ncclFlowModel_detailed_flows.csv").open() as stream:
                flows = list(csv.DictReader(stream))
            for flow in flows:
                pair = {int(flow["src"]), int(flow["dest"])}
                self.assertIn(pair, ({0, 2}, {1, 3}))
                self.assertTrue(flow["collective"].startswith("TP_" if pair == {0, 2} else "DP_"))
            for rank in (0, 2):
                # Native op enum: AG=2, RS=1, A2A=4, AR=3.
                for kind, payload in (("2", 65536), ("1", 65536), ("4", 4096), ("3", 4096)):
                    sent = [row for row in flows if int(row["src"]) == rank and row["op"] == kind]
                    self.assertEqual(sum(int(row["flow_size"]) for row in sent), payload)
            # A second invocation can leave physical ranks completely inactive.
            active = tuple(op for op in operations if op.rank in (0, 2))
            completion = backend.execute(replace(plan, operations=active), on_operation=lambda event: None)
            ends = dict(completion.per_rank)
            self.assertEqual(ends[1], completion.start_ns)
            self.assertEqual(ends[3], completion.start_ns)
            self.assertGreater(ends[0], ends[1])
            # Four peers exercise all-to-all, including more than one remote destination.
            exchange = tuple(Operation(f"exchange/r{rank}", "all_to_all", rank, 0,
                                       communication_bytes=16384, state=NodeState()) for rank in range(4))
            backend.execute(replace(plan, operations=exchange), on_operation=lambda event: None)
            with (output / "backend/run_0002/ncclFlowModel_detailed_flows.csv").open() as stream:
                flows = list(csv.DictReader(stream))
            for rank in range(4):
                sent = [row for row in flows if int(row["src"]) == rank]
                self.assertEqual({int(row["dest"]) for row in sent}, set(range(4)) - {rank})
                self.assertEqual(sum(int(row["flow_size"]) for row in sent), 16384 * 3 // 4)


if __name__ == "__main__":
    unittest.main()
