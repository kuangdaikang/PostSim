import importlib.util
from pathlib import Path
import tempfile
import unittest

from postsim.backends.astra import NativeAstraBackend
from postsim.contracts import Command, ExecutionPlan, Operation
from postsim.errors import Unsupported

REPOSITORY = Path(__file__).resolve().parents[2] / "related_work_code/llmservingsim"
BINARY = REPOSITORY / "astra-sim/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware"


@unittest.skipUnless(BINARY.is_file() and importlib.util.find_spec("chakra"),
                     "Requires the built native backend and Chakra environment")
class NativeTests(unittest.TestCase):
    def test_collective_link_config_survives_adapter_copy(self):
        import yaml

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            baseline = NativeAstraBackend(REPOSITORY, output / "source", ranks=2)
            network_path = output / "source/network.yml"
            network = yaml.safe_load(network_path.read_text())
            override = dict(network, latency=[2000.0])
            (network_path.parent / "ar.yml").write_text(yaml.safe_dump(override))
            network["collective_networks"] = {"all_reduce": "ar.yml"}
            network_path.write_text(yaml.safe_dump(network))
            configs = {"system": output / "source/system.json", "network": network_path,
                       "memory": output / "source/memory.json"}
            backend = NativeAstraBackend(REPOSITORY, output / "copied", ranks=2, configs=configs)
            try:
                copied = yaml.safe_load((output / "copied/network.yml").read_text())
                self.assertTrue((output / "copied" / copied["collective_networks"]["all_reduce"]).is_file())
                # Remove the source sidecar to prove the copied run is independent.
                (network_path.parent / "ar.yml").unlink()
                measured = {}
                for kind in ("all_reduce", "all_gather"):
                    plan = ExecutionPlan(Command(kind, "generate", 0, (), 0),
                        tuple(Operation(str(rank), kind, rank, 0, communication_bytes=4096)
                              for rank in range(2)), (), (), (), "synthetic link contract")
                    result = backend.execute(plan)
                    measured[kind] = result.end_ns - result.start_ns
                # AR uses the 2 us override; AG retains the 20 us common link.
                self.assertLess(measured["all_reduce"], measured["all_gather"])
            finally:
                baseline.close()
                backend.close()

    def test_external_collective_mismatch_is_rejected_before_execution(self):
        from chakra.schema.protobuf.et_def_pb2 import ALL_REDUCE, COMM_COLL_NODE, GlobalMetadata, Node
        from chakra.src.third_party.utils.protolib import encodeMessage

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            prefix = output / "external"
            for rank in range(2):
                node = Node(id=1, name="mismatch", type=COMM_COLL_NODE)
                node.attr.add(name="comm_type", int64_val=ALL_REDUCE)
                node.attr.add(name="comm_size", int64_val=1024 * (rank + 1))
                with Path(f"{prefix}.{rank}.et").open("wb") as stream:
                    encodeMessage(stream, GlobalMetadata(version="0.0.4"))
                    encodeMessage(stream, node)
            backend = NativeAstraBackend(REPOSITORY, output / "backend", ranks=2)
            try:
                with self.assertRaisesRegex(Unsupported, "matching world collectives"):
                    backend.execute_graph("invalid", prefix)
                self.assertEqual(backend.now_ns, 0)
                self.assertIsNone(backend.launch_command)
            finally:
                backend.close()

    def test_subgroups_and_world_collective_use_distinct_communicators(self):
        command = Command("groups", "update", 0, (), 0, 1)
        with tempfile.TemporaryDirectory() as directory:
            backend = NativeAstraBackend(REPOSITORY, Path(directory) / "backend", ranks=4,
                                         groups={"left": (0, 1), "right": (2, 3)})
            try:
                operations = []
                for rank in range(4):
                    group = "left" if rank < 2 else "right"
                    operations.extend([
                        Operation(f"{rank}:local", "all_reduce", rank, 0,
                                  communication_bytes=4096 if rank < 2 else 8192,
                                  communication_group=group),
                        Operation(f"{rank}:world", "all_gather", rank, 0, (f"{rank}:local",),
                                  communication_bytes=4096)])
                first = backend.execute(ExecutionPlan(command, tuple(operations), (), (), (), "synthetic_fixture"))
                self.assertEqual({rank for rank, _ in first.per_rank}, {0, 1, 2, 3})
                second = backend.execute(ExecutionPlan(
                    command, tuple(Operation(str(rank), "compute", rank, rank + 1) for rank in range(4)),
                    (), (), (), "synthetic_fixture", "tail"))
                self.assertEqual(second.per_rank,
                                 tuple((rank, first.end_ns + rank + 1) for rank in range(4)))
            finally:
                backend.close()

    def test_all_rank_barrier_and_collectives_in_one_session(self):
        command = Command("native", "update", 0, (), 0, 1)

        def plan(name, operations):
            return ExecutionPlan(command, tuple(operations), (), (), (), "synthetic_fixture", name)

        with tempfile.TemporaryDirectory() as directory:
            backend = NativeAstraBackend(REPOSITORY, Path(directory) / "backend", ranks=2)
            try:
                first = backend.execute(plan("first", [Operation("r0", "compute", 0, 100),
                                                        Operation("r1", "compute", 1, 1000)]))
                self.assertEqual(first.per_rank, ((0, 100), (1, 1000)))
                self.assertEqual(first.end_ns, 1000)
                second = backend.execute(plan("second", [Operation("r0", "compute", 0, 300),
                                                          Operation("r1", "compute", 1, 50)]))
                self.assertEqual(second.start_ns, 1000)
                self.assertEqual(second.per_rank, ((0, 1300), (1, 1050)))
                operations = []
                for rank in range(2):
                    previous = ()
                    for kind in ("all_gather", "reduce_scatter", "all_reduce"):
                        identifier = f"{rank}:{kind}"
                        operations.append(Operation(identifier, kind, rank, 0, previous,
                                                    communication_bytes=4096))
                        previous = (identifier,)
                third = backend.execute(plan("collectives", operations))
                self.assertEqual(third.start_ns, 1300)
                self.assertEqual({r for r, _ in third.per_rank}, {0, 1})
                self.assertGreater(third.end_ns, third.start_ns)
                final = backend.execute(plan("final", [Operation("r0", "compute", 0, 7),
                                                        Operation("r1", "compute", 1, 7)]))
                self.assertEqual(final.start_ns, third.end_ns)
                self.assertEqual(final.per_rank, ((0, third.end_ns + 7), (1, third.end_ns + 7)))
                with self.assertRaises(Unsupported):
                    backend.execute(plan("mismatched", [
                        Operation("r0", "all_reduce", 0, 0, communication_bytes=4096),
                        Operation("r1", "all_reduce", 1, 0, communication_bytes=8192)]))
                self.assertEqual(backend.now_ns, final.end_ns)
            finally:
                backend.close()


if __name__ == "__main__":
    unittest.main()
