import csv
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from postsim.backends.astra import NativeAstraBackend
from postsim.backends.llmservingsim import LLMServingSimGeneration
from postsim.contracts import ExecutionPlan, Operation
from postsim.runner import Simulator
from postsim.workload import Workload

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parent / "related_work_code/llmservingsim"
BINARY = REPOSITORY / "astra-sim/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware"


@unittest.skipUnless(BINARY.is_file() and importlib.util.find_spec("chakra"), "Requires native ASTRA and Chakra")
class GenerationTests(unittest.TestCase):
    def test_tp2_matches_native_serving_and_shares_rank_clock_and_capacity(self):
        class AuxiliaryRoles:
            def prepare(self, command, outcomes, samples):
                indices = range(len(command.steps)) if command.role == "update" else (None,)
                return tuple(ExecutionPlan(
                    command, tuple(Operation(f"{command.command_id}:{index}:r{rank}", "compute", rank,
                                             2000 if index is not None else 1000) for rank in range(2)),
                    (), (), (), "synthetic_auxiliary_roles", fragment_id=str(index), optimizer_step=index)
                    for index in indices)

        workload = Workload.from_path(ROOT / "examples/sync_workload.json")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            cluster = json.loads((REPOSITORY / "configs/cluster/single_node_single_instance.json").read_text())
            cluster["nodes"][0]["instances"][0].update(num_npus=2, tp_size=2)
            cluster_path = output / "cluster.json"
            cluster_path.write_text(json.dumps(cluster))
            generation = LLMServingSimGeneration(REPOSITORY, {
                "cluster_config": str(cluster_path), "max_num_seqs": 4, "max_num_batched_tokens": 32},
                output / "generation")
            memory = generation.scheduler.memory
            config = {"scope": "TP2 generation with synthetic score/update/publish",
                      "storage": {"capacities": {f"gpu:{rank}": memory.npu_mem for rank in range(2)},
                                  "allocations": [{"id": view, "device": f"gpu:{rank}", "bytes": memory.weight,
                                                   "views": [view]}
                                                  for rank, view in enumerate(generation.weight_views)]},
                      "limitations": ["Bundled Llama/RTX profiles, not Qwen3/H200 accuracy"]}
            backend = NativeAstraBackend(REPOSITORY, output / "backend", configs=generation.configs, ranks=2)
            generation.backend = backend
            simulator = Simulator(config, backend, workload, AuxiliaryRoles(), generation)
            summary = simulator.run(output)
            self.assertEqual(summary["status"], "completed", summary["diagnosis"])
            self.assertEqual(summary["versions"]["published_version"], 2)
            self.assertEqual(summary["generation"]["generated_tokens"], 14)
            self.assertEqual(summary["generation"]["memory"]["final_kv_used_blocks"], 0)
            for rank in range(2):
                self.assertEqual(summary["storage"]["used_bytes"][f"gpu:{rank}"], memory.weight)
                self.assertEqual(summary["storage"]["peak_bytes"][f"gpu:{rank}"],
                                 memory.weight + generation.kv_pool_bytes)
            for batch in generation.batches:
                self.assertEqual({rank for rank, _ in batch["completion"]["per_rank"]}, {0, 1})
            inputs = output / "requests.jsonl"
            inputs.write_text("".join(json.dumps({"input_toks": sample.prompt_tokens,
                "output_toks": sample.output_tokens, "arrival_time_ns": 0}) + "\n"
                for sample in workload.rounds[0].samples))
            command = ["nice", "-n", "10", sys.executable, "-m", "serving", "--cluster-config", str(cluster_path),
                       "--block-size", "16", "--no-enable-prefix-caching", "--max-num-seqs", "4",
                       "--max-num-batched-tokens", "32", "--num-reqs", "4", "--dataset", os.path.relpath(inputs, REPOSITORY),
                       "--inputs-root", str(output / "native_inputs"), "--output", str(output / "native.csv"),
                       "--log-level", "INFO"]
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
            with (output / "native.log").open("w") as stream:
                native = subprocess.run(command, cwd=REPOSITORY, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, timeout=30)
            self.assertEqual(native.returncode, 0, (output / "native.log").read_text()[-2000:])
            native_ns = int(re.search(r"Total clocks \(ns\)\s*:\s*(\d+)",
                                     (output / "native.log").read_text()).group(1))
            with (output / "native.csv").open() as stream:
                rows = {int(row["request id"]): row for row in csv.DictReader(stream)}
            work_end_ns = max(int(row["end_time"]) for row in rows.values())
            # The vendor's process-exit clock can include a final idle polling quantum.
            self.assertGreaterEqual(native_ns, work_end_ns)
            self.assertEqual(summary["total_ns"], work_end_ns + 6000)
            reports = re.findall(r"NPU\[(\d+)\] iteration (\d+) finished, (\d+) cycles",
                                 (output / "native.log").read_text())
            first_reports = {}
            for rank, iteration, tick in reports:
                first_reports.setdefault((int(iteration), int(rank)), int(tick))
            for index, batch in enumerate(generation.batches, 1):
                for rank, end_ns in batch["completion"]["per_rank"]:
                    self.assertEqual(end_ns, first_reports[index, rank])
            by_id = {request["request"]["sample_id"]: request for request in generation.requests}
            for index, sample in enumerate(workload.rounds[0].samples):
                request = by_id[sample.sample_id]
                for field, native_field in (("end_ns", "end_time"), ("ttft_ns", "TTFT"), ("tpot_ns", "TPOT")):
                    self.assertEqual(request[field], int(rows[index][native_field]))


if __name__ == "__main__":
    unittest.main()
