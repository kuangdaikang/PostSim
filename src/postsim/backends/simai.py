"""Native SimAI execution, preserving SimCCL and network event handling."""
import csv
import json
import os
from pathlib import Path
import re
import queue
import shutil
import subprocess
import threading
import time

from ..errors import BackendFailure, Unsupported


class SimAISimulation:
    """Execute native SimCCL with packet or flow-level network events.

    Accepts the original workload or the explicit DAG frontend. Input paths in
    the network config are relative to that file; outputs stay in output.
    """
    def __init__(self, binary: Path, timeout_s: float = 60, *, environment=None, network_backend="flowsim"):
        if network_backend not in ("ns3", "flowsim"):
            raise Unsupported(f"Unknown SimAI network backend: {network_backend}")
        self.binary = binary.resolve()
        self.timeout_s = timeout_s
        self.environment = environment
        self.network_backend = network_backend
        if not self.binary.is_file():
            raise Unsupported(f"Build the native SimAI-Simulation executable first: {self.binary}")

    def run(self, workload: Path, topology: Path, network_config: Path, output: Path, *, on_event=None) -> dict:
        workload, topology, network_config = workload.resolve(), topology.resolve(), network_config.resolve()
        for path in (workload, topology, network_config):
            if not path.is_file():
                raise FileNotFoundError(path)
        output = output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(workload, output / "workload.txt")
        shutil.copyfile(topology, output / "topology.txt")
        lines = []
        for line in network_config.read_text().splitlines():
            fields = line.split()
            if fields and fields[0] in ("FLOW_FILE", "TRACE_FILE"):
                source = network_config.parent / fields[1]
                target = output / (fields[0].lower() + ".txt")
                shutil.copyfile(source, target)
                line = f"{fields[0]} {target}"
            elif fields and fields[0] in ("TRACE_OUTPUT_FILE", "FCT_OUTPUT_FILE", "PFC_OUTPUT_FILE"):
                line = f"{fields[0]} {output / (fields[0].lower() + '.txt')}"
            lines.append(line)
        (output / "network.conf").write_text("\n".join(lines) + "\n")
        command = ["nice", "-n", "10", str(self.binary), "-t", "1", "-w", str(output / "workload.txt"),
                   "-n", str(output / "topology.txt"), "-c", str(output / "network.conf")]
        env = os.environ.copy()
        if self.environment is not None:
            # Formal runs take model controls only from the machine description.
            for name in list(env):
                if name.startswith(("AS_", "SIMAI_", "NCCL_")):
                    del env[name]
            env.update({name: str(value) for name, value in self.environment.items()})
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        env["POSTSIM_NETWORK_BACKEND"] = self.network_backend
        env.pop("POSTSIM_NATIVE_EVENTS", None)
        log = output / "native.log"
        # A single wall thread can still have several out-of-order LPs in MTP.
        env["POSTSIM_NATIVE_SINGLE_LP"] = "1"
        env["AS_LOG_NAME"] = str(output / "communication.log")
        with topology.open() as stream:
            header = stream.readline().split()
        ranks = int(header[0]) - int(header[2]) - int(header[3])
        with workload.open() as stream:
            workload_header = stream.readline().split()
        dag = workload_header[0] == "POSTSIM_DAG_V4"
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
        selected = re.search(r"^PostSimNetworkBackend (\w+)\s*$", text, re.MULTILINE)
        if selected is None or selected[1] != self.network_backend:
            raise BackendFailure(f"Native SimAI did not select {self.network_backend}; rebuild the backend; see {log}")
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
                  "network_backend": self.network_backend,
                  "native_communication": "Original SimCCL algorithm/protocol/flow model and " + (
                      "ns-3 packet execution" if self.network_backend == "ns3" else
                      "FlowSim max-min link sharing on the ns-3 event clock"),
                  "workload_format": workload_header[0] if dag else "native_training",
                  "rank0_streams_injected": int(injected[1]),
                  "rank0_streams_finished": int(finished[1]), "shared_clock_connected": False,
                  "limitations": ["Preserves native model behavior; no cross-kernel resource sharing yet",
                                  "No automatic verl FSDP2 mapping, post-training states or H200 calibration"]}
        if self.network_backend == "flowsim":
            result["limitations"].append(
                "Flow-level execution omits packet headers, queues, PFC/ECN and retransmissions; accuracy is unvalidated")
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
                deadline = time.monotonic() + timeout_s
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
