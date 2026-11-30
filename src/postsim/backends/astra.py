"""Persistent IPC adapter for the pinned LLMServingSim ASTRA fork."""
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import threading
import time

from ..contracts import Capabilities, Completion, ExecutionPlan, OperationEvent
from ..errors import BackendFailure, Unsupported

_REPORT = re.compile(r"sys\[(\d+)\] iteration (\d+) finished, (\d+) cycles,")
_NODE_EVENT = re.compile(r"^PostSimNode (start|complete) (\d+) (\d+) (\d+)\s*$")
_TRANSFER_EVENT = re.compile(r"^PostSimTransfer (\d+) (\d+)\s*$")
_MEDIA_EVENT = re.compile(r"^PostSimMedia (uploaded|cast|complete) (\d+) (\d+)\s*$")


class NativeAstraBackend:
    def __init__(self, repository: Path, output: Path, timeout_s: float = 1800, configs=None,
                 ranks: int = 1, groups: dict[str, tuple[int, ...]] | None = None):
        if type(ranks) is not int or ranks < 1:
            raise ValueError("ranks must be a positive integer")
        kinds = ("compute", "memory_load", "memory_store")
        if ranks > 1:
            kinds += ("all_reduce", "all_gather", "reduce_scatter")
        self.capabilities = Capabilities(tuple(range(ranks)), kinds, "whole_graph", False,
                                         kinds, node_state_events=True)
        self.groups = {name: tuple(members) for name, members in (groups or {}).items()}
        if "world" in self.groups:
            raise ValueError("world is the built-in group of all configured ranks")
        self.groups["world"] = self.capabilities.ranks
        for name, members in self.groups.items():
            if (not name or not members or len(set(members)) != len(members)
                    or any(type(rank) is not int or rank not in self.capabilities.ranks for rank in members)):
                raise ValueError(f"Invalid communicator group: {name}/{members}")
        self.repository = repository.resolve()
        self.astra = self.repository / "astra-sim"
        self.binary = self.astra / "build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware"
        if not self.binary.is_file():
            raise Unsupported(f"Pinned native backend is not built: {self.binary}")
        self.output = output
        output.mkdir(parents=True, exist_ok=False)
        (output / "groups.json").write_text(json.dumps(self.groups, indent=2))
        # CPU wall-clock watchdog, independent of modeled execution time.
        # A large generation wave can spend over a minute in native execution
        # before producing its next completion; match the training backend.
        self.timeout_s = timeout_s
        self._now_ns = 0
        self._iteration = 0
        self._rank_iterations = {rank: -1 for rank in self.capabilities.ranks}
        self._stream_groups = None
        self._process = None
        self._thread = None
        self._lines = queue.Queue()
        self._transcript = []
        self._closed = False
        self._waiting = False
        self.launch_command = None
        self._transfer_callbacks = {}
        self._media_callbacks = {}
        self._next_transfer_id = 0
        self._in_stream_callback = False
        if configs is not None:
            for name, filename in (("system", "system.json"), ("network", "network.yml"), ("memory", "memory.json")):
                shutil.copyfile(configs[name], output / filename)
            import yaml

            network = yaml.safe_load(Path(configs["network"]).read_text())
            for operation, sidecar in network.get("collective_networks", {}).items():
                filename = f"network.{operation}.yml"
                shutil.copyfile(Path(configs["network"]).parent / sidecar, output / filename)
                network["collective_networks"][operation] = filename
            if network.get("collective_networks"):
                (output / "network.yml").write_text(yaml.safe_dump(network, sort_keys=False))
            return
        system = {"scheduling-policy": "LIFO", "endpoint-delay": 10,
                  "active-chunks-per-dimension": 1, "preferred-dataset-splits": 1,
                  "all-reduce-implementation": ["ring"], "all-gather-implementation": ["ring"],
                  "reduce-scatter-implementation": ["ring"], "all-to-all-implementation": ["ring"],
                  "collective-optimization": "localBWAware", "local-mem-bw": 1597, "boost-mode": 0}
        (output / "system.json").write_text(json.dumps(system, indent=2))
        (output / "network.yml").write_text(
            f"topology: [FullyConnected]\nnpus_count: [{ranks}]\nbandwidth: [16.0]\nlatency: [20000.0]\n")
        (output / "memory.json").write_text(json.dumps({"remote_mem": {
            "memory-type": "PER_NODE_MEMORY_EXPANSION", "mem-bw": 256,
            "mem-latency": 0, "num-devices": ranks}}, indent=2))

    @property
    def now_ns(self) -> int:
        return self._now_ns

    def _validate(self, plan: ExecutionPlan) -> None:
        if not plan.operations:
            raise Unsupported("Empty graph has no checked completion contract")
        by_id = {op.operation_id: op for op in plan.operations}
        if len(by_id) != len(plan.operations):
            raise ValueError("Duplicate operation ids")
        if {op.rank for op in plan.operations} != set(self.capabilities.ranks):
            raise Unsupported("A synchronous phase needs a graph for every configured rank")
        done, visiting = set(), set()

        def visit(identifier):
            if identifier in visiting:
                raise ValueError("Cyclic execution dependencies")
            if identifier in done:
                return
            if identifier not in by_id:
                raise ValueError(f"Unknown operation dependency: {identifier}")
            visiting.add(identifier)
            for parent in by_id[identifier].depends_on:
                if parent in by_id and by_id[parent].rank != by_id[identifier].rank:
                    raise Unsupported("ET dependencies must stay within a rank; collectives synchronize ranks")
                visit(parent)
            visiting.remove(identifier)
            done.add(identifier)

        for op in plan.operations:
            if op.rank not in self.capabilities.ranks or op.kind not in self.capabilities.operation_kinds:
                raise Unsupported(f"Unimplemented native capability: rank={op.rank}, kind={op.kind}")
            if any(type(v) is not int for v in (op.duration_ns, op.memory_bytes, op.communication_bytes)):
                raise ValueError("Native operation durations and byte counts must be integers")
            if op.kind == "compute":
                if op.duration_ns < 0 or op.memory_bytes or op.communication_bytes:
                    raise Unsupported("Compute/control requires nonnegative duration and no memory transfer payload")
            elif op.kind.startswith("memory_"):
                if op.duration_ns != 0 or op.memory_bytes < 1 or op.communication_bytes:
                    raise Unsupported("Memory transfer requires positive bytes and a native-owned duration")
            elif op.duration_ns != 0 or op.communication_bytes < 1 or op.memory_bytes:
                raise Unsupported("Collective requires positive bytes and a native-owned duration")
            if op.communication_bytes:
                members = self.groups.get(op.communication_group, ())
                if op.rank not in members or len(members) < 2:
                    raise Unsupported(f"Collective rank is not in a supported group: {op.communication_group}")
            visit(op.operation_id)
        for name, members in self.groups.items():
            collectives = [[(op.kind, op.communication_bytes) for op in plan.operations
                            if op.rank == rank and op.communication_bytes and op.communication_group == name]
                           for rank in members]
            if any(items != collectives[0] for items in collectives[1:]):
                raise Unsupported(f"Group {name} must issue matching collectives in the same order")

    def _write_graph(self, plan: ExecutionPlan) -> Path:
        try:
            from chakra.schema.protobuf.et_def_pb2 import (
                ALL_GATHER, ALL_REDUCE, REDUCE_SCATTER, COMM_COLL_NODE,
                COMP_NODE, MEM_LOAD_NODE, MEM_STORE_NODE, GlobalMetadata, Node)
            from chakra.src.third_party.utils.protolib import encodeMessage
        except ImportError as exc:
            raise Unsupported("Use the existing .venvs/llmservingsim Python environment for Chakra") from exc
        prefix = self.output / f"graph_{self._iteration:04d}"
        ids = {op.operation_id: i + 1 for i, op in enumerate(plan.operations)}
        node_types = {"compute": COMP_NODE, "memory_load": MEM_LOAD_NODE, "memory_store": MEM_STORE_NODE,
                      "all_reduce": COMM_COLL_NODE, "all_gather": COMM_COLL_NODE,
                      "reduce_scatter": COMM_COLL_NODE}
        collective_types = {"all_reduce": ALL_REDUCE, "all_gather": ALL_GATHER, "reduce_scatter": REDUCE_SCATTER}
        for rank in self.capabilities.ranks:
            with Path(f"{prefix}.{rank}.et").open("wb") as stream:
                encodeMessage(stream, GlobalMetadata(version="0.0.4"))
                for op in (op for op in plan.operations if op.rank == rank):
                    # This fork consumes duration_micros as ns; readiness uses data_deps.
                    node = Node(id=ids[op.operation_id], name=op.operation_id, type=node_types[op.kind],
                                duration_micros=op.duration_ns,
                                data_deps=[ids[parent] for parent in op.depends_on])
                    node.attr.add(name="is_cpu_op", bool_val=False)
                    if op.state is not None or op.optimizer_step is not None:
                        node.attr.add(name="postsim_state", bool_val=True)
                    if op.kind == "compute":
                        node.attr.add(name="num_ops", int64_val=0)
                    elif op.kind in collective_types:
                        node.attr.add(name="comm_type", int64_val=collective_types[op.kind])
                        node.attr.add(name="comm_size", int64_val=op.communication_bytes)
                        node.attr.add(name="comm_priority", int32_val=0)
                        node.attr.add(name="pg_name", string_val=op.communication_group)
                        node.attr.add(name="involved_dim").bool_list.values.append(True)
                    else:
                        # Fixture local/remote memory; this is not an H200 transfer profile.
                        node.attr.add(name="tensor_size", uint64_val=op.memory_bytes)
                        node.attr.add(name="tensor_loc", uint32_val=2)
                        node.attr.add(name="tensor_device", uint32_val=rank)
                    encodeMessage(stream, node)
        return prefix

    def _start(self, prefix: Path) -> None:
        leaders = (sorted(group[0] for group in self._stream_groups) if self._stream_groups else self.capabilities.ranks)
        ends = [rank for rank in self.capabilities.ranks if rank not in leaders]
        controllers = ",".join(map(str, leaders))
        end_controllers = ",".join(map(str, ends)) if ends else "-1"
        self.launch_command = ["nice", "-n", "10", str(self.binary),
                               f"--start-npu-ids={controllers}", f"--end-npu-ids={end_controllers}",
                               f"--workload-configuration={prefix}",
                               f"--comm-group-configuration={self.output / 'groups.json'}",
                               f"--system-configuration={self.output / 'system.json'}",
                               f"--network-configuration={self.output / 'network.yml'}",
                               f"--memory-configuration={self.output / 'memory.json'}"]
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self._process = subprocess.Popen(self.launch_command, cwd=self.astra, env=env, text=True,
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, bufsize=1)

        def read():
            try:
                for line in self._process.stdout:
                    self._transcript.append(line)
                    self._lines.put(line)
            finally:
                self._lines.put(None)

        self._thread = threading.Thread(target=read, daemon=True)
        self._thread.start()
        self._rank_iterations = {rank: 0 for rank in self.capabilities.ranks}

    def execute(self, plan: ExecutionPlan, *, on_operation=None) -> Completion:
        if self._closed:
            raise BackendFailure("Backend is closed")
        self._validate(plan)
        marked = {index + 1: op for index, op in enumerate(plan.operations)
                  if op.state is not None or op.optimizer_step is not None}
        if marked and on_operation is None:
            raise Unsupported("Stateful nodes need an operation-event handler")
        prefix = self._write_graph(plan)
        try:
            return self._submit(plan.execution_id, prefix, marked, on_operation)
        except Exception:
            self.close()
            raise

    def execute_graph(self, command_id: str, prefix: Path) -> Completion:
        """Submit vendor compute/memory and world-collective graphs without rewriting their dependencies."""
        from chakra.schema.protobuf.et_def_pb2 import (
            ALL_GATHER, ALL_REDUCE, REDUCE_SCATTER, COMM_COLL_NODE,
            COMP_NODE, MEM_LOAD_NODE, MEM_STORE_NODE, GlobalMetadata, Node)
        from chakra.src.third_party.utils.protolib import decodeMessage

        prefix = prefix.resolve()
        files = set(prefix.parent.glob(f"{prefix.name}.*.et"))
        expected = {Path(f"{prefix}.{rank}.et") for rank in self.capabilities.ranks}
        if files != expected:
            raise Unsupported("External graph needs exactly the configured rank files")
        collectives = []
        for graph in sorted(files):
            count = 0
            rank_collectives = []
            with graph.open("rb") as stream:
                if not decodeMessage(stream, GlobalMetadata()):
                    raise Unsupported("External graph has no Chakra metadata")
                node = Node()
                while decodeMessage(stream, node):
                    attrs = {a.name: a for a in node.attr}
                    if "postsim_state" in attrs and attrs["postsim_state"].bool_val:
                        raise Unsupported("External stateful graphs need named operation-event bindings")
                    if node.type == COMM_COLL_NODE:
                        if (len(self.capabilities.ranks) < 2 or "comm_type" not in attrs or "comm_size" not in attrs
                                or attrs["comm_type"].int64_val not in (ALL_REDUCE, ALL_GATHER, REDUCE_SCATTER)
                                or attrs["comm_size"].int64_val < 1):
                            raise Unsupported("External graph has an unsupported collective")
                        if "pg_name" in attrs and attrs["pg_name"].string_val not in ("", "world"):
                            raise Unsupported("External collectives currently require the world group")
                        if len(self.groups) > 1 and ("pg_name" not in attrs or not attrs["pg_name"].string_val):
                            raise Unsupported("External collectives must name world when subgroups are configured")
                        dimensions = tuple(attrs["involved_dim"].bool_list.values) if "involved_dim" in attrs else ()
                        if dimensions and dimensions != (True,):
                            raise Unsupported("External TP collectives require one world topology dimension")
                        rank_collectives.append((attrs["comm_type"].int64_val, attrs["comm_size"].int64_val))
                    elif node.type not in (COMP_NODE, MEM_LOAD_NODE, MEM_STORE_NODE):
                        raise Unsupported(f"Unchecked external graph node type: {node.type}")
                    count += 1
            if not count:
                raise Unsupported("Empty external graph has no checked completion contract")
            collectives.append(rank_collectives)
        if any(items != collectives[0] for items in collectives[1:]):
            raise Unsupported("External ranks must issue matching world collectives in the same order")
        return self._submit(command_id, prefix)

    def _submit(self, command_id: str, prefix: Path, marked=None, on_operation=None) -> Completion:
        if self._closed:
            raise BackendFailure("Backend is closed")
        start_ns = self.now_ns
        if self._process is None:
            self._start(prefix)
        else:
            if not self._waiting or self._process.poll() is not None:
                raise BackendFailure("Native backend is not waiting for a new graph")
            message = f"phase {prefix}" if len(self.capabilities.ranks) > 1 else str(prefix)
            self._rank_iterations = {rank: iteration + 1 for rank, iteration in self._rank_iterations.items()}
            self._process.stdin.write(message + "\n")
            self._process.stdin.flush()
        self._waiting = False
        deadline = time.monotonic() + self.timeout_s
        report = None
        reports = {}
        started, finished = set(), set()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise BackendFailure("Native graph completion timed out")
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty as exc:
                raise BackendFailure("Native graph completion timed out") from exc
            if line is None:
                raise BackendFailure("Native backend exited before graph completion; see backend.log")
            node_event = _NODE_EVENT.match(line)
            if node_event:
                phase, rank, node_id, tick = node_event.groups()
                rank, node_id, tick = int(rank), int(node_id), int(tick)
                op = (marked or {}).get(node_id)
                if op is None or op.rank != rank or tick < self.now_ns:
                    raise BackendFailure(f"Unexpected native node event: {line.strip()}")
                if ((phase == "start" and node_id in started)
                        or (phase == "complete" and (node_id not in started or node_id in finished))):
                    raise BackendFailure(f"Invalid native node lifecycle: {line.strip()}")
                (started if phase == "start" else finished).add(node_id)
                self._now_ns = tick
                on_operation(OperationEvent(op.operation_id, rank, phase, tick))
                self._process.stdin.write("continue\n")
                self._process.stdin.flush()
                continue
            match = _REPORT.search(line)
            if match:
                report = tuple(int(x) for x in match.groups())
            if "Waiting" in line:
                if (report is None or report[0] not in self.capabilities.ranks
                        or report[1] != self._rank_iterations[report[0]] or report[2] < start_ns):
                    raise BackendFailure(f"Unexpected native completion report: {report}")
                rank, _, end_ns = report
                # The fork may re-report a finished rank at a later global
                # tick after a peer changes state. Preserve its first report.
                reports.setdefault(rank, end_ns)
                if len(reports) == len(self.capabilities.ranks):
                    break
                self._process.stdin.write("pass\n")
                self._process.stdin.flush()
                report = None
        if finished != set(marked or {}):
            raise BackendFailure("Native backend did not report every stateful node completion; rebuild ASTRA")
        self._now_ns = max(reports.values())
        self._iteration += 1
        self._waiting = True
        return Completion(command_id, start_ns, self.now_ns, tuple(sorted(reports.items())))

    def transfer(self, messages, on_complete):
        """Issue P2P work while a rank-ready callback holds the native clock."""
        if not self._in_stream_callback:
            raise BackendFailure("KV transfers must be submitted from a rank-ready callback")
        if not messages or any(src == dst or src not in self.capabilities.ranks
                or dst not in self.capabilities.ranks or type(size) is not int or size < 1
                for src, dst, size in messages):
            raise ValueError("KV transfer requires physical endpoints and positive byte counts")
        identifier = self._next_transfer_id
        self._next_transfer_id += 1
        self._transfer_callbacks[identifier] = on_complete
        self._process.stdin.write("transfer " + json.dumps({"id": identifier, "messages": messages}) + "\n")
        return identifier

    def execute_stream(self, command_id, bootstrap_prefix, on_ready, *, rank_groups):
        """Drive native rank-ready IPC without joining independent instances.

        The callback returns a graph prefix, native ``pass``/``done``, or None
        once all rank workloads have completed. We leave the process at Waiting
        so the next synchronous role can resume the same native clock.
        """
        if self._closed:
            raise BackendFailure("Backend is closed")
        groups = tuple(tuple(group) for group in rank_groups)
        if tuple(sorted(rank for group in groups for rank in group)) != self.capabilities.ranks:
            raise Unsupported("Instance rank groups must partition the native ranks")
        if self._stream_groups is not None and self._stream_groups != groups:
            raise Unsupported("Native instance placement cannot change inside a session")
        self._stream_groups = groups
        start_ns = self.now_ns
        if self._process is None:
            self._start(bootstrap_prefix)
        else:
            if not self._waiting or self._process.poll() is not None:
                raise BackendFailure("Native backend is not waiting for a new phase")
            self._rank_iterations = {rank: iteration + 1 for rank, iteration in self._rank_iterations.items()}
            self._process.stdin.write(f"phase {bootstrap_prefix}\n")
            self._process.stdin.flush()
        self._waiting = False
        ready, completed = set(), {}
        report = None
        try:
            while True:
                try:
                    line = self._lines.get(timeout=self.timeout_s)
                except queue.Empty as exc:
                    raise BackendFailure("Native rank-ready event timed out") from exc
                if line is None:
                    raise BackendFailure("Native backend exited during generation")
                media = _MEDIA_EVENT.match(line)
                if media:
                    phase, identifier, tick = media.groups()
                    identifier, tick = int(identifier), int(tick)
                    callback = self._media_callbacks.get(identifier)
                    if callback is None or tick < self.now_ns:
                        raise BackendFailure(f"Unexpected media completion: {line.strip()}")
                    self._now_ns = tick
                    callback(phase, tick)
                    if phase == "complete":
                        del self._media_callbacks[identifier]
                    continue
                transferred = _TRANSFER_EVENT.match(line)
                if transferred:
                    identifier, tick = map(int, transferred.groups())
                    callback = self._transfer_callbacks.pop(identifier, None)
                    if callback is None or tick < self.now_ns:
                        raise BackendFailure(f"Unexpected KV transfer completion: {line.strip()}")
                    self._now_ns = tick
                    callback(tick)
                    continue
                if _NODE_EVENT.match(line):
                    raise Unsupported("Rank-ready vendor graphs cannot contain unnamed storage callbacks")
                match = _REPORT.search(line)
                if match:
                    report = tuple(int(value) for value in match.groups())
                if "Waiting" not in line:
                    continue
                if (report is None or report[0] not in self._rank_iterations
                        or report[1] != self._rank_iterations[report[0]] or report[2] < self.now_ns):
                    raise BackendFailure(f"Unexpected native rank-ready report: {report}")
                rank, iteration, tick = report
                self._now_ns = tick
                ready.add(rank)
                completed.setdefault((rank, iteration), tick)
                self._in_stream_callback = True
                try:
                    response = on_ready(rank, iteration, tick)
                finally:
                    self._in_stream_callback = False
                if response is None:
                    if ready != set(self.capabilities.ranks) or self._transfer_callbacks or self._media_callbacks:
                        raise BackendFailure("Generation cannot finish while native rank graphs are still running")
                    self._waiting = True
                    self._iteration += 1
                    return Completion(command_id, start_ns, self.now_ns, tuple(
                        (r, completed[r, self._rank_iterations[r]]) for r in self.capabilities.ranks))
                if isinstance(response, Path):
                    if not Path(f"{response}.{rank}.et").is_file():
                        raise BackendFailure(f"Missing native rank graph: {response}.{rank}.et")
                    ready.remove(rank)
                    self._rank_iterations[rank] += 1
                elif response not in ("pass", "pass -1", "done"):
                    raise ValueError(f"Invalid rank-ready response: {response}")
                self._process.stdin.write(str(response) + "\n")
                self._process.stdin.flush()
                report = None
        except Exception:
            self.close()
            raise

    def prepare_media(self, rank, size, path, resources, cast_ns, on_event):
        """Upload on shared host links, then cast on this idle rank's GPU slot.

        The frontend holds this rank's model graph until the completion event;
        independent ranks continue executing on the same native clock.
        """
        if not self._in_stream_callback:
            raise BackendFailure("Media preparation requires a rank-ready callback")
        if (rank not in self.capabilities.ranks or type(size) is not int or size < 1
                or type(cast_ns) is not int or cast_ns < 0 or not path
                or len(set(path)) != len(path) or any(link not in resources for link in path)):
            raise ValueError("Media preparation needs bytes, a host path and a GPU cast cost")
        identifier = self._next_transfer_id
        self._next_transfer_id += 1
        self._media_callbacks[identifier] = on_event
        self._process.stdin.write("media " + json.dumps(dict(id=identifier, rank=rank, bytes=size,
            path=path, resources={name: resources[name] for name in path}, cast_ns=cast_ns)) + "\n")
        return identifier

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        process = self._process
        if process is not None:
            if process.poll() is None and self._waiting:
                try:
                    process.stdin.write("exit\n")
                    process.stdin.flush()
                    process.stdin.close()
                    process.wait(timeout=5)
                except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                    pass
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
            if self._thread:
                self._thread.join(timeout=2)
            if not process.stdin.closed:
                process.stdin.close()
            process.stdout.close()
        (self.output / "backend.log").write_text("".join(self._transcript))
