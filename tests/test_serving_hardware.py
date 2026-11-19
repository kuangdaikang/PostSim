"""Native hardware defaults must reach the files actually consumed by ASTRA."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from postsim.backends.astra import NativeAstraBackend
from postsim.backends.llmservingsim import _add_host_services
from postsim.configuration import prepare_sync_inputs
from postsim.contracts import Command, ExecutionPlan, Operation
from fixtures import ASTRA, ROOT, SERVING, collective_plan, prepared_task


@unittest.skipUnless(ASTRA.is_file() and importlib.util.find_spec("chakra"),
                     "Requires native LLMServingSim ASTRA/Chakra")
class ServingHardwareTests(unittest.TestCase):
    def test_local_ring_uses_configured_endpoint_service(self):
        with tempfile.TemporaryDirectory() as temporary:
            durations = []
            for endpoint in (10, 2500):
                backend = NativeAstraBackend(SERVING, Path(temporary) / str(endpoint), ranks=2)
                try:
                    path = backend.output / "system.json"
                    system = json.loads(path.read_text())
                    system["endpoint-delay"] = endpoint
                    path.write_text(json.dumps(system))
                    operations = tuple(Operation(f"all_reduce_r{rank}", "all_reduce", rank, 0,
                        communication_bytes=8) for rank in range(2))
                    plan = ExecutionPlan(Command("endpoint", "generate", 0, (), 0),
                        operations, (), (), (), "local ring endpoint regression")
                    durations.append(backend.execute(plan).end_ns)
                finally:
                    backend.close()
            self.assertGreater(durations[1] - durations[0], 2500 - 10)

    def test_target_hbm_reaches_native_system_without_changing_endpoint_defaults(self):
        sys.path.insert(0, str(SERVING))
        self.addCleanup(sys.path.remove, str(SERVING))
        from serving.core.config_builder import build_cluster_config

        hardware = json.loads((ROOT / "configs/hardware/h200_nvl_nv6_2gpu.json").read_text())
        # An explicit device description needs no hardware.yaml entry.
        hardware["gpu"]["name"] = "memory-bandwidth-test-gpu"
        template = json.loads((SERVING / "astra-sim/inputs/system/system.json").read_text())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index, (bandwidth, endpoint) in enumerate(((4800.0, None), (3350.125, 1300))):
                with self.subTest(bandwidth=bandwidth, endpoint=endpoint):
                    hardware["gpu"]["memory_bandwidth_bytes_per_s"] = bandwidth * 1e9
                    output = root / str(index)
                    output.mkdir()
                    _, settings = prepare_sync_inputs(hardware, prepared_task(), output)
                    path = output / "physical_cluster.json"
                    cluster = json.loads(path.read_text())
                    if endpoint is not None:
                        cluster["endpoint_delay_ns"] = endpoint
                        path.write_text(json.dumps(cluster))
                    with patch.dict(os.environ, {
                            "LLMSERVINGSIM_PROFILE_ROOT": str(SERVING / "profiler/perf"),
                            "LLMSERVINGSIM_MODEL_CONFIG_ROOT": settings["model_config_root"]}):
                        built = build_cluster_config(str(SERVING / "astra-sim"), str(path),
                                                     inputs_root=str(output / "native"))
                    system = json.loads(Path(built["system_config_path"]).read_text())
                    self.assertEqual(system["local-mem-bw"], bandwidth)
                    self.assertEqual(system["endpoint-delay"],
                                     template["endpoint-delay"] if endpoint is None else endpoint)

    def test_host_submissions_preserve_graph_capture_and_async_overlap(self):
        names = ("embedding", "attention", "mlp", "final_layernorm", "lm_head", "sampler")
        operations = tuple(Operation(f"COMP_NODE_{name}_{i}", "compute", 0, 50,
            () if i == 0 else (f"COMP_NODE_{names[i - 1]}_{i - 1}",)) for i, name in enumerate(names))
        plan = ExecutionPlan(Command("generation_host", "generate", 0, (), 0), operations,
                             (), (), (), "synthetic CPU/GPU overlap contract")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            for mode, calls, duration in ((0, 6, 850), (1, 5, 750), (2, 3, 600)):
                for overlap in (0, 1000):
                    with self.subTest(mode=mode, overlap=overlap):
                        backend = NativeAstraBackend(SERVING, output / f"{mode}_{overlap}")
                        try:
                            prefix = backend._write_graph(plan)
                            record = _add_host_services(prefix, (0,), mode,
                                {"batch_prepare": 200, "submit": 100}, overlap)[0]
                            completion = backend.execute_graph("host_graph", prefix)
                            self.assertEqual(record["submit_calls"], calls)
                            self.assertEqual(record["service_ns"], 200 + calls * 100)
                            # CPU submits can overlap GPU work. Lookahead work
                            # completed before this graph is not charged again.
                            self.assertEqual(completion.end_ns, 300 if overlap else duration)
                        finally:
                            backend.close()

    def test_h200_yaml_defaults_match_explicit_configs_and_native_execution(self):
        import yaml

        hardware = json.loads((ROOT / "configs/hardware/h200_nvl_nv6_2gpu.json").read_text())
        task = prepared_task()
        sys.path.insert(0, str(SERVING))
        self.addCleanup(sys.path.remove, str(SERVING))
        from serving.core.config_builder import build_cluster_config, _calibrated_physical_edges
        from serving.core.hardware_defaults import apply_hardware_defaults
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(SERVING / "astra-sim")

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            _, settings = prepare_sync_inputs(hardware, task, output)
            path = output / "physical_cluster.json"
            original = json.loads(path.read_text())
            # Retain the upstream dimension-only interface as a regression
            # reference; PostSim's physical graph is checked below.
            original.pop("physical_network", None)
            path.write_text(json.dumps(original))
            links = {"all_reduce": {"link_bw": 108.344965, "link_latency": 338},
                     "all_gather": {"link_bw": 42.318491, "link_latency": 5368}}
            with patch.dict(os.environ, {
                    "LLMSERVINGSIM_PROFILE_ROOT": str(SERVING / "profiler/perf"),
                    "LLMSERVINGSIM_MODEL_CONFIG_ROOT": settings["model_config_root"]}):
                resolved = apply_hardware_defaults(deepcopy(original))
                self.assertEqual(resolved["collective_links"], links)
                self.assertEqual(apply_hardware_defaults(deepcopy(resolved)), resolved)
                native = build_cluster_config(str(SERVING / "astra-sim"), str(path),
                                              inputs_root=str(output / "inherited"))
                configs = {key: Path(native[f"{key}_config_path"])
                           for key in ("network", "system", "memory")}
                network = yaml.safe_load(configs["network"].read_text())
                self.assertEqual(network["bandwidth"], [90e9 / 2**30])
                self.assertEqual(network["latency"], [25])
                self.assertEqual(json.loads(configs["system"].read_text())["endpoint-delay"], 1300)
                for operation, expected in links.items():
                    sidecar = configs["network"].parent / network["collective_networks"][operation]
                    actual = yaml.safe_load(sidecar.read_text())
                    self.assertEqual(actual["bandwidth"], [expected["link_bw"]])
                    self.assertEqual(actual["latency"], [expected["link_latency"]])

                # Compare native execution against the previous explicit settings.
                explicit = deepcopy(original)
                explicit.update(link_bw=90e9 / 2**30, link_latency=25,
                                collective_links=links, endpoint_delay_ns=1300)
                path.write_text(json.dumps(explicit))
                previous = build_cluster_config(str(SERVING / "astra-sim"), str(path),
                                                inputs_root=str(output / "explicit"))
                completions = []
                for label, cluster in (("inherited", native), ("explicit", previous)):
                    backend = NativeAstraBackend(SERVING, output / (label + "_run"), ranks=2,
                        configs={key: Path(cluster[f"{key}_config_path"])
                                 for key in ("network", "system", "memory")})
                    try:
                        completions.append(backend.execute(collective_plan(2)).per_rank)
                    finally:
                        backend.close()
                self.assertEqual(completions[0], completions[1])

                physical = deepcopy(original)
                physical["physical_network"] = {
                    "nodes": [{"id": 7, "kind": "gpu"}, {"id": 5, "kind": "gpu"}],
                    "rank_to_node": [7, 5],
                    "links": [{"source": 7, "target": 5,
                               "bandwidth_bytes_per_s": 90e9, "latency_ns": 25}],
                }
                path.write_text(json.dumps(physical))
                mapped = build_cluster_config(str(SERVING / "astra-sim"), str(path),
                                              inputs_root=str(output / "mapped"))
                mapped_network = yaml.safe_load(Path(mapped["network_config_path"]).read_text())
                self.assertNotIn("collective_networks", mapped_network)
                self.assertEqual(mapped_network["physical_network"]["rank_to_node"], [7, 5])
                overrides = mapped_network["physical_network"]["links"][0]["collective_overrides"]
                for operation, expected in links.items():
                    self.assertEqual(overrides[operation], {
                        "bandwidth_bytes_per_s": expected["link_bw"] * 2**30,
                        "latency_ns": expected["link_latency"],
                    })
                backend = NativeAstraBackend(SERVING, output / "mapped_run", ranks=2,
                    configs={key: Path(mapped[f"{key}_config_path"])
                             for key in ("network", "system", "memory")})
                try:
                    self.assertEqual(backend.execute(collective_plan(2)).per_rank, completions[0])
                finally:
                    backend.close()

                # TP2 fits remain valid for each independent DP replica; the
                # four-rank world is not a four-rank generation collective.
                replicas = deepcopy(original)
                replicas["nodes"][0]["num_instances"] = 2
                replicas["nodes"][0]["instances"].append(
                    deepcopy(replicas["nodes"][0]["instances"][0]))
                path.write_text(json.dumps(replicas))
                parallel = build_cluster_config(str(SERVING / "astra-sim"), str(path),
                                                inputs_root=str(output / "replicas"))
                self.assertEqual(parallel["total_npu"], 4)
                self.assertEqual([i["tp_dim"] for i in parallel["instances"]],
                                 [[True, False], [True, False]])
                network_path = Path(parallel["network_config_path"])
                parallel_network = yaml.safe_load(network_path.read_text())
                self.assertEqual(parallel_network["npus_count"], [2, 2])
                for operation, expected in links.items():
                    sidecar = network_path.parent / parallel_network["collective_networks"][operation]
                    actual = yaml.safe_load(sidecar.read_text())
                    self.assertEqual(actual["bandwidth"], [expected["link_bw"]] * 2)
                    self.assertEqual(actual["latency"], [expected["link_latency"]] * 2)

                mapped_replicas = deepcopy(replicas)
                mapping = [7, 5, 1, 3]
                mapped_replicas["physical_network"] = {
                    "nodes": [{"id": node, "kind": "gpu"} for node in mapping],
                    "rank_to_node": mapping,
                    "links": [{"source": source, "target": target,
                               "bandwidth_bytes_per_s": 90e9, "latency_ns": 25}
                              for i, source in enumerate(mapping) for target in mapping[i + 1:]],
                }
                path.write_text(json.dumps(mapped_replicas))
                mapped_parallel = build_cluster_config(str(SERVING / "astra-sim"), str(path),
                    inputs_root=str(output / "mapped_replicas"))
                physical_network = mapped_parallel["physical_network"]
                self.assertEqual(_calibrated_physical_edges(physical_network,
                    mapped_parallel["instances"], mapped_parallel["collective_scope"],
                    mapped_parallel["link_bw"], mapped_parallel["link_latency"]), [0, 5])
                for i, edge in enumerate(physical_network["links"]):
                    self.assertEqual("collective_overrides" in edge, i in (0, 5))
                for mismatch in ("bandwidth", "latency", "missing"):
                    invalid = deepcopy(mapped_replicas)
                    edges = invalid["physical_network"]["links"]
                    if mismatch == "missing":
                        del edges[0]
                    else:
                        edges[0]["bandwidth_bytes_per_s" if mismatch == "bandwidth" else "latency_ns"] *= 2
                    path.write_text(json.dumps(invalid))
                    with self.subTest(physical_scope=mismatch), self.assertRaisesRegex(ValueError, "collective_scope"):
                        build_cluster_config(str(SERVING / "astra-sim"), str(path),
                            inputs_root=str(output / ("bad_link_" + mismatch)))

                for override in ({"collective_links": {}}, {"link_bw": 30, "link_latency": 50}):
                    with self.subTest(override=override):
                        selected = apply_hardware_defaults(deepcopy(original) | override)
                        self.assertFalse(selected.get("collective_links"))
                        self.assertNotIn("collective_scope", selected)
                for mismatch in ("ranks", "replica_ranks", "endpoint"):
                    invalid = deepcopy(replicas if mismatch == "replica_ranks" else original)
                    if mismatch == "ranks":
                        invalid["nodes"][0]["instances"][0].update(num_npus=4, tp_size=4)
                    elif mismatch == "replica_ranks":
                        invalid["nodes"][0]["instances"][1].update(num_npus=4, tp_size=4)
                    else:
                        invalid["endpoint_delay_ns"] = 10
                    path.write_text(json.dumps(invalid))
                    with self.subTest(mismatch=mismatch), self.assertRaisesRegex(ValueError, "collective_scope"):
                        build_cluster_config(str(SERVING / "astra-sim"), str(path),
                                             inputs_root=str(output / mismatch))
                unknown = deepcopy(original)
                unknown["nodes"][0]["instances"][0]["hardware"] = "unknown test hardware"
                with self.assertRaisesRegex(KeyError, "cannot be inherited"):
                    apply_hardware_defaults(unknown)

    def test_native_physical_route_uses_bottleneck_and_preserves_endpoint(self):
        import yaml

        sys.path.insert(0, str(SERVING))
        self.addCleanup(sys.path.remove, str(SERVING))
        from serving.core.config_builder import _create_network_config, build_cluster_config

        instances = [{"num_npus": 2, "tp_size": 2, "pp_size": 1, "dp_group": None}]
        physical = {
            "nodes": [{"id": 7, "kind": "gpu"}, {"id": 5, "kind": "gpu"},
                      {"id": 8, "kind": "switch"}, {"id": 9, "kind": "switch"}],
            "rank_to_node": [7, 5],
            "links": [
                {"source": 7, "target": 8, "bandwidth_bytes_per_s": 50e9, "latency_ns": 25},
                {"source": 8, "target": 9, "bandwidth_bytes_per_s": 20e9, "latency_ns": 60},
                {"source": 9, "target": 5, "bandwidth_bytes_per_s": 50e9, "latency_ns": 25},
            ],
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            completions = []
            for name, graph, bandwidth, latency in (("physical", physical, None, None),
                                                    ("equivalent", None, 20e9, 110)):
                backend = NativeAstraBackend(SERVING, output / name, ranks=2)
                try:
                    _create_network_config(str(backend.output / "network.yml"), instances,
                                           None if bandwidth is None else bandwidth / 2**30,
                                           latency, physical_network=graph)
                    network = yaml.safe_load((backend.output / "network.yml").read_text())
                    self.assertEqual(network["npus_count"], [2])
                    if graph is not None:
                        self.assertEqual(network["physical_network"], graph)
                        self.assertEqual(network["bandwidth"], [1.0])
                        self.assertEqual(network["latency"], [0.0])
                    system_path = backend.output / "system.json"
                    system = json.loads(system_path.read_text())
                    system["endpoint-delay"] = 1300
                    system_path.write_text(json.dumps(system))
                    completions.append(backend.execute(collective_plan(2)).per_rank)
                finally:
                    backend.close()
            self.assertEqual(completions[0], completions[1])

            # No hardware.yaml or uniform-link placeholders are required for
            # a graph with explicit edge and device-memory specifications.
            cluster = {
                "num_nodes": 1,
                "nodes": [{"num_instances": 1,
                           "cpu_mem": {"mem_size": 1024, "mem_bw": 64, "mem_latency": 0},
                           "instances": [{"model_name": "meta-llama/Llama-3.1-8B",
                                          "hardware": "physical-link-test-gpu",
                                          "num_npus": 2, "tp_size": 2, "pd_type": None,
                                          "npu_mem": {"mem_size": 140, "mem_bw": 1597,
                                                      "mem_latency": 0}}]}],
                "physical_network": physical,
                "endpoint_delay_ns": 1300,
            }
            path = output / "unknown_hardware.json"
            path.write_text(json.dumps(cluster))
            with patch.dict(os.environ, {
                    "LLMSERVINGSIM_PROFILE_ROOT": str(SERVING / "profiler/perf"),
                    "LLMSERVINGSIM_MODEL_CONFIG_ROOT": str(SERVING / "configs/model")}):
                built = build_cluster_config(str(SERVING / "astra-sim"), str(path),
                                             inputs_root=str(output / "unknown_config"))
                self.assertIsNone(built["link_bw"])
                self.assertIsNone(built["link_latency"])
                backend = NativeAstraBackend(SERVING, output / "unknown_run", ranks=2,
                    configs={key: Path(built[f"{key}_config_path"])
                             for key in ("network", "system", "memory")})
                try:
                    self.assertEqual(backend.execute(collective_plan(2)).per_rank, completions[0])
                finally:
                    backend.close()
                del cluster["physical_network"]
                path.write_text(json.dumps(cluster))
                with self.assertRaisesRegex(KeyError, "link_bw"):
                    build_cluster_config(str(SERVING / "astra-sim"), str(path),
                                         inputs_root=str(output / "missing_link"))


if __name__ == "__main__":
    unittest.main()
