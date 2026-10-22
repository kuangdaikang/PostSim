"""Native SimAI training, preserving its scheduler, SimCCL and network execution."""
import csv
from dataclasses import dataclass, asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import queue
import subprocess
import sys
import threading
import time

from ..contracts import Completion, ExecutionPlan
from ..errors import BackendFailure, CoverageMissing, StateConflict, Unsupported


@dataclass(frozen=True)
class TrainingShape:
    sequence_length: int
    hidden_size: int = 128
    layers: int = 1
    attention_heads: int = 4
    vocab_size: int = 128
    virtual_ranks: int = 2
    tensor_parallel: int = 2
    global_batch: int = 1
    microbatch: int = 1


class AICBWorkloadSource:
    def __init__(self, repository: Path):
        self.repository = repository.resolve()
        self.aicb = self.repository / "aicb"
        if not (self.aicb / "workload_generator/SimAI_training_workload_generator.py").is_file():
            raise Unsupported("Initialize the pinned SimAI aicb submodule first")

    def generate_fixture(self, shape: TrainingShape, output: Path) -> dict:
        values = asdict(shape)
        if any(type(x) is not int or x < 1 for x in values.values()):
            raise ValueError("Fixture shape fields must be positive integers")
        if shape.virtual_ranks % shape.tensor_parallel or shape.hidden_size % shape.attention_heads:
            raise ValueError("Invalid parallel group or attention shape")
        dp = shape.virtual_ranks // shape.tensor_parallel
        if shape.global_batch % (dp * shape.microbatch):
            raise ValueError("Global batch must preserve a whole number of microbatches")
        output.mkdir(parents=True, exist_ok=False)
        env = os.environ.copy()
        env.update(PYTHONPATH=str(self.aicb), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        mapping = {"sequence_length": "seq_length", "layers": "num_layers",
                   "attention_heads": "num_attention_heads", "virtual_ranks": "world_size",
                   "tensor_parallel": "tensor_model_parallel_size", "microbatch": "micro_batch"}
        command = ["nice", "-n", "10", sys.executable, "-m", "workload_generator.SimAI_training_workload_generator",
                   "--frame", "Megatron", "--pipeline_model_parallel", "1", "--model_name", "postsim_fixture",
                   "--gpu_type", "CPU_FIXTURE"]
        for field, value in values.items():
            command.extend(["--" + mapping.get(field, field), str(value)])
        proc = subprocess.run(command, cwd=output, env=env, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=30)
        (output / "generator.log").write_text(proc.stdout)
        if proc.returncode:
            raise BackendFailure(f"AICB generation failed; see {output / 'generator.log'}")
        paths = list((output / "results/workload").glob("*.txt"))
        if len(paths) != 1:
            raise BackendFailure("Expected one AICB workload")
        path = paths[0]
        lines = path.read_text().splitlines()
        if len(lines) < 3 or int(lines[1]) != len(lines) - 2:
            raise BackendFailure("AICB declared and actual row counts differ")
        fields = ("name", "placeholder", "forward_compute", "forward_comm", "forward_bytes",
                  "backward_compute", "backward_comm", "backward_bytes", "dp_compute", "dp_comm", "dp_bytes", "process_time")
        rows = []
        for index, line in enumerate(lines[2:], 3):
            tokens = line.split()
            if len(tokens) != len(fields):
                raise Unsupported(f"Unexpected pinned AICB schema at line {index}")
            rows.append({"line": index, **dict(zip(fields, tokens))})
        result = {"shape": values, "command": command, "source_path": str(path),
                  "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "policy_header": lines[0], "rows": rows, "compute_provenance": "fixed_placeholder",
                  "scope": "CPU workload generation; header and iterate schedule are not expanded"}
        (output / "workload.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        return result


class SimAIAnalytical:
    """Run the whole supplied workload with SimAI's scheduler and analytical model."""
    def __init__(self, repository: Path, binary: Path):
        self.repository, self.binary = repository.resolve(), binary.resolve()
        if not self.binary.is_file():
            raise Unsupported(f"Build the native SimAI-Analytical executable first: {self.binary}")

    def run(self, workload: Path, output: Path, *, ranks: int, gpus_per_server: int,
            nvlink_bw: float, nic_bw: float, nics_per_server: int, gpu_type: str) -> dict:
        if (any(type(n) is not int or n < 1 for n in (ranks, gpus_per_server, nics_per_server))
                or ranks % gpus_per_server):
            raise ValueError("Virtual GPU counts must be positive and contain whole servers")
        if any(not math.isfinite(value) or value <= 0 for value in (nvlink_bw, nic_bw)):
            raise ValueError("SimAI bandwidths must be finite and positive")
        if gpu_type not in ("A100", "A800", "H100", "H800", "H20"):
            raise Unsupported(f"GPU type is not defined by the pinned SimAI model: {gpu_type}")
        output = output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        (output / "workload.txt").write_bytes(workload.read_bytes())
        # Native ratio-table paths are relative to the SimAI repository root.
        (output / "astra-sim-alibabacloud").symlink_to(self.repository / "astra-sim-alibabacloud",
                                                    target_is_directory=True)
        (output / "results").mkdir()
        command = ["nice", "-n", "10", str(self.binary), "-w", str(output / "workload.txt"),
                   "-g", str(ranks), "-g_p_s", str(gpus_per_server), "-nv", str(nvlink_bw),
                   "-nic", str(nic_bw), "-n_p_s", str(nics_per_server), "-g_type", gpu_type, "-r", "training-"]
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        env.pop("POSTSIM_NATIVE_EVENTS", None)
        log = output / "native.log"
        with log.open("w") as stream:
            try:
                process = subprocess.run(command, cwd=output, env=env, stdout=stream,
                                         stderr=subprocess.STDOUT, timeout=60)
            except subprocess.TimeoutExpired as exc:
                raise BackendFailure(f"Native SimAI training timed out; see {log}") from exc
        report = output / "results/training-EndToEnd.csv"
        if process.returncode or not report.is_file():
            raise BackendFailure(f"Native SimAI training failed ({process.returncode}); see {log}")
        with report.open() as stream:
            rows = list(csv.reader(stream))
        if len(rows) < 3:
            raise BackendFailure(f"Native SimAI produced an incomplete report: {report}")
        fields = {name.strip(): value.strip() for name, value in zip(rows[0], rows[1])}
        try:
            total_us = float(fields["Total time"])
            scheduler_ticks = int(re.search(r"all passes finished at time: (\d+)", log.read_text()).group(1))
        except (KeyError, ValueError, AttributeError) as exc:
            raise BackendFailure(f"Cannot read native SimAI completion/report: {report}") from exc
        if not math.isfinite(total_us) or total_us < 0:
            raise BackendFailure(f"Native SimAI reported an invalid total time: {report}")
        result = {"mode": "SimAI-Analytical", "scope": "Complete supplied native training workload; independent reference",
                  "gpu_used": False, "virtual_ranks": ranks, "command": command,
                  "policy_header": (output / "workload.txt").read_text().splitlines()[0],
                  "reported_layer_rows": len(rows) - 3, "native_summary": fields,
                  "reported_total_us": total_us, "report_precision": "Upstream rounded CSV; FREQ=1000 converts ns to us",
                  "scheduler_ticks": scheduler_ticks, "scheduler_clock_includes_communication": False,
                  "shared_clock_connected": False, "node_state_callbacks": False,
                  "limitations": ["Communication is estimated in Layer::report using bus bandwidth and overlap ratios",
                                  "The internal scheduler counter is not end-to-end training completion",
                                  "Native Megatron-style work does not automatically represent verl FSDP2",
                                  "No joint post-training state or H200 calibration is implied"]}
        (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        return result


class SimAISimulation:
    """Execute the complete supplied workload with native SimCCL and ns-3.

    Accepts the original workload or the explicit DAG frontend. Input paths in
    the network config are relative to that file; outputs stay in output.
    """
    def __init__(self, binary: Path, timeout_s: float = 60):
        self.binary = binary.resolve()
        self.timeout_s = timeout_s
        if not self.binary.is_file():
            raise Unsupported(f"Build the native SimAI-Simulation executable first: {self.binary}")

    def run(self, workload: Path, topology: Path, network_config: Path, output: Path, *, on_event=None) -> dict:
        workload, topology, network_config = workload.resolve(), topology.resolve(), network_config.resolve()
        for path in (workload, topology, network_config):
            if not path.is_file():
                raise FileNotFoundError(path)
        output = output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        (output / "workload.txt").write_bytes(workload.read_bytes())
        (output / "topology.txt").write_bytes(topology.read_bytes())
        lines = []
        for line in network_config.read_text().splitlines():
            fields = line.split()
            if fields and fields[0] in ("FLOW_FILE", "TRACE_FILE"):
                source = network_config.parent / fields[1]
                target = output / (fields[0].lower() + ".txt")
                target.write_bytes(source.read_bytes())
                line = f"{fields[0]} {target}"
            elif fields and fields[0] in ("TRACE_OUTPUT_FILE", "FCT_OUTPUT_FILE", "PFC_OUTPUT_FILE"):
                line = f"{fields[0]} {output / (fields[0].lower() + '.txt')}"
            lines.append(line)
        (output / "network.conf").write_text("\n".join(lines) + "\n")
        command = ["nice", "-n", "10", str(self.binary), "-t", "1", "-w", str(output / "workload.txt"),
                   "-n", str(output / "topology.txt"), "-c", str(output / "network.conf")]
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        env.pop("POSTSIM_NATIVE_EVENTS", None)
        log = output / "native.log"
        # A single wall thread can still have several out-of-order LPs in MTP.
        env["POSTSIM_NATIVE_SINGLE_LP"] = "1"
        env["AS_LOG_NAME"] = str(output / "communication.log")
        header = topology.read_text().splitlines()[0].split()
        ranks = int(header[0]) - int(header[2]) - int(header[3])
        workload_header = workload.read_text().splitlines()[0].split()
        dag = workload_header[0] in ("POSTSIM_DAG_V1", "POSTSIM_DAG_V2")
        rank_times, task_events = {}, 0
        if on_event is None:
            with log.open("w") as stream:
                try:
                    process = subprocess.run(command, cwd=output, env=env, stdout=stream,
                                             stderr=subprocess.STDOUT, timeout=self.timeout_s)
                except subprocess.TimeoutExpired as exc:
                    raise BackendFailure(f"Native SimAI-Simulation timed out; see {log}") from exc
            returncode = process.returncode
        else:
            env["POSTSIM_NATIVE_EVENTS"] = "1"
            returncode, rank_times, task_events = self._interact(command, output, env, ranks, on_event, self.timeout_s)
        text = log.read_text()
        completed = re.search(r"^PostSimNative complete (\d+)\s*$", text, re.MULTILINE)
        injected = re.search(r"Total streams injected: (\d+)", text)
        finished = re.search(r"Total streams finished: (\d+)", text)
        report = output / "ncclFlowModel_EndToEnd.csv"
        if (returncode or completed is None or (not dag and not report.is_file()) or injected is None
                or finished is None or injected[1] != finished[1]):
            raise BackendFailure(f"Native SimAI-Simulation did not finish all work ({returncode}); see {log}")
        if not dag:
            with report.open() as stream:
                rows = list(csv.reader(stream))
            if len(rows) < 5 or rows[2][0] != "layer_name" or rows[-2][0] != "SUM":
                raise BackendFailure(f"Incomplete native SimAI-Simulation report: {report}")
        result = {"mode": "SimAI-Simulation", "scope": "Complete supplied native workload; independent reference",
                  "gpu_used": False, "cpu_simulation_threads": 1, "command": command,
                  "native_event_order": "Original MTP engine with one logical partition",
                  "virtual_ranks": ranks, "per_rank_completion_ns": rank_times, "task_event_count": task_events,
                  "native_completion_ns": int(completed[1]), "scheduler_clock_includes_communication": True,
                  "native_communication": "Original SimCCL algorithm/protocol/flow model and ns-3 execution",
                  "workload_format": workload_header[0] if dag else "native_training",
                  "rank0_streams_injected": int(injected[1]),
                  "rank0_streams_finished": int(finished[1]), "shared_clock_connected": False,
                  "limitations": ["Preserves native model behavior; no cross-kernel resource sharing yet",
                                  "No automatic verl FSDP2 mapping, post-training states or H200 calibration"]}
        result.update({"dag_nodes": int(workload_header[2])} if dag else {"reported_layer_rows": len(rows) - 5})
        (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        return result

    @staticmethod
    def _interact(command, output, env, ranks, on_event, timeout_s):
        process = subprocess.Popen(command, cwd=output, env=env, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        lines = queue.Queue()

        def read():
            with (output / "native.log").open("w") as log:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    lines.put(line)
            lines.put(None)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        active, finished, rank_times = {}, set(), {}
        count, tick = 0, 0
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                try:
                    line = lines.get(timeout=max(0, deadline - time.monotonic()))
                except queue.Empty as exc:
                    raise BackendFailure(f"Native SimAI event timeout; see {output / 'native.log'}") from exc
                if line is None:
                    break
                fields = line.split()
                if not fields or fields[0] not in ("PostSimTask", "PostSimRank"):
                    continue
                rank = int(fields[2])
                if fields[:2] == ["PostSimTask", "start"] and len(fields) == 11:
                    identifier, current = int(fields[3]), int(fields[4])
                    key = rank, identifier
                    if key in active or key in finished:
                        raise BackendFailure(f"Duplicate native task: {line.strip()}")
                    event = {"rank": rank, "task_id": identifier, "time_ns": current, "phase": "start",
                             "layer": int(fields[5]), "name": fields[6], "stage": fields[7], "kind": fields[8],
                             "communication_bytes": int(fields[9]), "duration_ns": int(fields[10])}
                    active[key] = event
                elif fields[:2] == ["PostSimTask", "complete"] and len(fields) == 5:
                    key, current = (rank, int(fields[3])), int(fields[4])
                    if key not in active:
                        raise BackendFailure(f"Completion without native task start: {line.strip()}")
                    event = {**active.pop(key), "phase": "complete", "time_ns": current}
                    finished.add(key)
                elif fields[:2] == ["PostSimRank", "complete"] and len(fields) == 4:
                    current = int(fields[3])
                    if rank in rank_times or any(key[0] == rank for key in active):
                        raise BackendFailure(f"Invalid native rank completion: {line.strip()}")
                    rank_times[rank] = current
                    event = {"phase": "rank_complete", "rank": rank, "time_ns": current}
                else:
                    raise BackendFailure(f"Unexpected native event: {line.strip()}")
                if rank not in range(ranks) or current < tick:
                    raise BackendFailure(f"Native rank/time mismatch: {line.strip()}")
                tick, count = current, count + 1
                on_event(event)
                process.stdin.write("continue\n")
                process.stdin.flush()
            returncode = process.wait(timeout=max(0.1, deadline - time.monotonic()))
            if active or set(rank_times) != set(range(ranks)):
                raise BackendFailure("Native SimAI did not complete every task and GPU rank")
            return returncode, rank_times, count
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            process.stdin.close()
            reader.join(timeout=3)
            process.stdout.close()


class SimAITrainingExecutor:
    """Execute explicitly mapped native workloads, preserving native training and networking.

    One supplied native iteration currently completes one outer update. FSDP2
    input generation and tensor state semantics are separate runtime models.
    """
    def __init__(self, simulation, backend, workloads, topology, network_config, output,
                 *, workload_provenance, state_for_task=None):
        self.simulation, self.backend = simulation, backend
        self.workloads = dict(workloads)
        self.topology, self.network_config = Path(topology), Path(network_config)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        header = self.topology.read_text().splitlines()[0].split()
        self.ranks = tuple(range(int(header[0]) - int(header[2]) - int(header[3])))
        if self.backend.capabilities.ranks != self.ranks:
            raise Unsupported("Native SimAI GPU ranks must match the post-training placement")
        self.workload_provenance, self.state_for_task = workload_provenance, state_for_task
        self.storage = None
        self.runs, self.events = [], []

    def attach_storage(self, storage):
        self.storage = storage

    def prepare(self, command, outcomes, samples):
        if command.role != "update" or len(command.steps) != 1:
            raise Unsupported("The native SimAI executor currently maps one supplied iteration to one update")
        if command.command_id not in self.workloads:
            raise CoverageMissing(f"No native SimAI workload for {command.command_id}")
        if self.storage is None:
            raise StateConflict("Native training needs the shared state ledger")
        return (ExecutionPlan(command, (), (), (), (), self.workload_provenance, optimizer_step=0),)

    def execute(self, plan, outcomes):
        active = {}
        start = self.backend.now_ns
        try:
            with self.backend.external_phase() as advance:
                def observe(event):
                    advance(event["time_ns"])
                    entry = {**event, "time_ns": self.backend.now_ns, "command_id": plan.command.command_id}
                    if event["phase"] != "rank_complete":
                        key = event["rank"], event["task_id"]
                        if event["phase"] == "start":
                            state = self.state_for_task(entry) if self.state_for_task is not None else None
                            if state is not None:
                                owner = f"{plan.execution_id}:native:r{key[0]}:task{key[1]}"
                                admission = self.storage.admit(
                                    owner, state.memory, state.read_views, state.write_views, state.completed_bindings,
                                    state.required_devices, state.completed_aliases, state.released_views)
                                active[key] = admission
                        elif key in active:
                            self.storage.finish(active.pop(key), completed=True)
                    self.events.append(entry)

                result = self.simulation.run(Path(self.workloads[plan.command.command_id]), self.topology,
                                             self.network_config, self.output / plan.command.command_id, on_event=observe)
                advance(result["native_completion_ns"])
                result.update(scope="Native actor iteration in synchronous co-simulation", shared_clock_connected=True,
                              global_start_ns=start, global_end_ns=self.backend.now_ns)
                self.runs.append(result)
                if active:
                    raise BackendFailure("Native training left unfinished state actions")
                return Completion(plan.execution_id, start, self.backend.now_ns,
                                  tuple((rank, start + result["per_rank_completion_ns"][rank]) for rank in self.ranks))
        finally:
            for admission in active.values():
                self.storage.finish(admission, completed=False)

    def report(self):
        return {"model": "Native SimAI/SimCCL/ns-3", "timeline": "Synchronous isolated phases",
                "shared_timeline": True, "cross_backend_contention": False,
                "state_actions_provided": self.state_for_task is not None, "runs": self.runs, "events": self.events}
