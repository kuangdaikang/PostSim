"""Run explicit operator graphs in native SimAI, SimCCL and ns-3."""
import json
import math
from pathlib import Path

from ..contracts import Capabilities, Completion, OperationEvent
from ..errors import BackendFailure, Unsupported


class SimAIDagBackend:
    def __init__(self, simulation, topology, network_config, output, *, transfer_resources=None):
        self.simulation = simulation
        self.topology, self.network_config = Path(topology), Path(network_config)
        header = self.topology.read_text().splitlines()[0].split()
        ranks = int(header[0]) - int(header[2]) - int(header[3])
        if ranks < 1:
            raise ValueError("The native topology must contain GPU ranks")
        self.transfer_resources = dict(transfer_resources or {})
        for name, resource in self.transfer_resources.items():
            bandwidth, latency = resource["bandwidth_bytes_per_s"], resource["latency_ns"]
            if (not isinstance(name, str) or not name or not math.isfinite(bandwidth) or bandwidth <= 0
                    or type(latency) is not int or latency < 0):
                raise ValueError("Transfer resources need a name, positive bandwidth and nonnegative integer latency")
        kinds = ("compute", "host", "transfer") + (("all_reduce", "all_gather", "reduce_scatter") if ranks > 1 else ())
        self.capabilities = Capabilities(tuple(range(ranks)), kinds, "whole_graph", False, node_state_events=True)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self._now_ns, self._iteration = 0, 0
        self.runs = []

    @property
    def now_ns(self):
        return self._now_ns

    def _write_workload(self, plan, path):
        operations = plan.operations
        by_id = {op.operation_id: op for op in operations}
        if len(by_id) != len(operations):
            raise ValueError("Duplicate operation ids")
        if {op.rank for op in operations} != set(self.capabilities.ranks):
            raise Unsupported("The native DAG needs a graph for every GPU rank")
        identifiers = {op.operation_id: i for i, op in enumerate(operations, 1)}
        children = {name: [] for name in by_id}
        remaining = {op.operation_id: len(op.depends_on) for op in operations}
        collectives = {rank: [] for rank in self.capabilities.ranks}
        resources = {name: index for index, name in enumerate(self.transfer_resources)}
        rows, marked = [], {}
        for op in operations:
            if op.kind not in self.capabilities.operation_kinds:
                raise Unsupported(f"Native SimAI DAG does not implement {op.kind}")
            if any(type(v) is not int for v in (op.duration_ns, op.communication_bytes, op.memory_bytes)):
                raise ValueError("Native operation durations and byte counts must be integers")
            if op.kind in ("compute", "host"):
                if op.duration_ns < 0 or op.communication_bytes or op.memory_bytes or op.transfer_path:
                    raise Unsupported("Compute/host needs nonnegative duration and no transfer payload")
                collective = -1
            elif op.kind == "transfer":
                if (op.duration_ns or op.communication_bytes or op.memory_bytes < 1 or not op.transfer_path
                        or len(set(op.transfer_path)) != len(op.transfer_path)
                        or any(name not in resources for name in op.transfer_path)):
                    raise Unsupported("Transfers need positive memory bytes and a path of configured resources")
                collective = -1
            else:
                if (op.duration_ns or op.memory_bytes or op.transfer_path or op.communication_bytes < 1
                        or op.communication_group != "world"):
                    raise Unsupported("Collectives require positive bytes, native time and the FSDP2 world group")
                if op.kind == "all_reduce" and op.communication_bytes < len(self.capabilities.ranks):
                    raise Unsupported("Native SimCCL Ring needs at least one byte per rank; extend its small-message model")
                collective = len(collectives[op.rank])
                collectives[op.rank].append((op.kind, op.communication_bytes))
            for parent in op.depends_on:
                if parent not in by_id:
                    raise ValueError(f"Unknown operation dependency: {parent}")
                if by_id[parent].rank != op.rank:
                    raise Unsupported("DAG edges stay within a rank; collectives synchronize ranks")
                children[parent].append(op.operation_id)
            identifier = identifiers[op.operation_id]
            notify = op.state is not None or op.optimizer_step is not None
            if notify:
                marked[identifier] = op
            fields = [identifier, op.rank, op.kind, op.duration_ns,
                      op.memory_bytes if op.kind == "transfer" else op.communication_bytes,
                      collective, int(notify), len(op.depends_on), *(identifiers[p] for p in op.depends_on)]
            if resources:
                fields.extend((len(op.transfer_path), *(resources[name] for name in op.transfer_path)))
            rows.append(" ".join(map(str, fields)))
        expected = collectives[self.capabilities.ranks[0]]
        if any(items != expected for items in collectives.values()):
            raise Unsupported("World ranks must issue matching collectives in the same order")
        ready = [name for name, count in remaining.items() if count == 0]
        completed = 0
        while ready:
            parent = ready.pop()
            completed += 1
            for child in children[parent]:
                remaining[child] -= 1
                if remaining[child] == 0:
                    ready.append(child)
        if completed != len(operations):
            raise ValueError("Cyclic execution dependencies")
        header = f"POSTSIM_DAG_V1 {len(self.capabilities.ranks)} {len(rows)}\n"
        if resources:
            header = f"POSTSIM_DAG_V2 {len(self.capabilities.ranks)} {len(rows)} {len(resources)}\n"
            header += "".join(f"{index} {self.transfer_resources[name]['bandwidth_bytes_per_s'] / 1e9:.17g} "
                              f"{self.transfer_resources[name]['latency_ns']}\n"
                              for name, index in resources.items())
        path.write_text(header + "\n".join(rows) + "\n")
        return marked

    def execute(self, plan, *, on_operation=None):
        index = self._iteration
        workload = self.output / f"graph_{index:04d}.txt"
        marked = self._write_workload(plan, workload)
        if marked and on_operation is None:
            raise Unsupported("Stateful nodes need an operation event consumer")
        self._iteration += 1
        start = self.now_ns
        finished = set()

        def observe(event):
            self._now_ns = start + event["time_ns"]
            if event["phase"] == "rank_complete":
                return
            op = marked.get(event["layer"])
            if op is None or op.rank != event["rank"] or event["stage"] != "dag":
                raise BackendFailure("Native DAG reported an unknown operation")
            if event["phase"] == "complete":
                finished.add(event["layer"])
            on_operation(OperationEvent(op.operation_id, op.rank, event["phase"], self.now_ns))

        result = self.simulation.run(workload, self.topology, self.network_config,
                                     self.output / f"run_{index:04d}", on_event=observe)
        if finished != set(marked):
            raise BackendFailure("Native DAG did not complete every stateful operation")
        self._now_ns = start + result["native_completion_ns"]
        result.update(scope="Explicit operator DAG executed by native SimAI/SimCCL/ns-3",
                      compute_cost_source=plan.cost_provenance,
                      transfer_resources=self.transfer_resources,
                      limitations=["World FSDP2 communicator; one compute, host, copy and communication slot per rank",
                                   "Copies share configured paths using fluid max-min fairness; no HBM/compute contention or CPU submission cost",
                                   "Compute costs and tensor states come from the supplied role model",
                                   "No H200 calibration or cross-backend concurrent contention is implied"])
        (self.output / f"run_{index:04d}/summary.json").write_text(json.dumps(result, indent=2) + "\n")
        self.runs.append(result)
        return Completion(plan.execution_id, start, self.now_ns,
                          tuple((rank, start + result["per_rank_completion_ns"][rank])
                                for rank in self.capabilities.ranks))

    def close(self):
        # Each call's native process is already joined by SimAISimulation.
        pass
