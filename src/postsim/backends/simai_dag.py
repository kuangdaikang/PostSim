"""Run explicit operator graphs in native SimAI, SimCCL and its network backend."""
import json
import math
from collections import defaultdict
from pathlib import Path

from ..contracts import Capabilities, Completion, OperationEvent
from ..errors import BackendFailure, Unsupported
from ..report import _add_work, _work_record


class SimAIDagBackend:
    def __init__(self, simulation, topology, network_config, output, *, transfer_resources=None,
                 groups=None, group_strategies=None):
        self.simulation = simulation
        self.topology, self.network_config = Path(topology), Path(network_config)
        with self.topology.open() as stream:
            header = stream.readline().split()
        ranks = int(header[0]) - int(header[2]) - int(header[3])
        if ranks < 1:
            raise ValueError("The native topology must contain GPU ranks")
        self.transfer_resources = dict(transfer_resources or {})
        for name, resource in self.transfer_resources.items():
            bandwidth, latency = resource["bandwidth_bytes_per_s"], resource["latency_ns"]
            if (not isinstance(name, str) or not name or not math.isfinite(bandwidth) or bandwidth <= 0
                    or type(latency) is not int or latency < 0):
                raise ValueError("Transfer resources need a name, positive bandwidth and nonnegative integer latency")
        kinds = ("compute", "host", "transfer") + (("all_reduce", "all_gather", "reduce_scatter", "all_to_all") if ranks > 1 else ())
        self.capabilities = Capabilities(tuple(range(ranks)), kinds, "whole_graph", False, node_state_events=True)
        self.groups = {name: tuple(members) for name, members in (groups or {}).items()}
        if "world" in self.groups:
            raise ValueError("world is the built-in group of all configured ranks")
        self.groups["world"] = self.capabilities.ranks
        self.group_strategies = {"world": "dp", **dict(group_strategies or {})}
        if (set(self.group_strategies) != set(self.groups)
                or any(value not in ("tp", "dp", "ep", "dp_ep") for value in self.group_strategies.values())):
            raise ValueError("Every explicit group needs its native tp/dp/ep/dp_ep strategy")
        for name, members in self.groups.items():
            if (not name or not members or len(set(members)) != len(members)
                    or any(type(rank) is not int or rank not in self.capabilities.ranks for rank in members)):
                raise ValueError(f"Invalid communicator group: {name}/{members}")
            per_node = {}
            for rank in sorted(members):
                per_node.setdefault(rank // int(header[1]), []).append(rank)
            node_members = list(per_node.values())
            if len(node_members) > 1:
                first, second = node_members[:2]
                stride = second[0] - first[0]
                if any(group != [rank + index * stride for rank in first]
                       for index, group in enumerate(node_members)):
                    raise Unsupported("Native SimCCL needs symmetric communicator membership across nodes")
            # Native ring generation uses physical rank order within each node.
            self.groups[name] = tuple(sorted(members))
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self._now_ns, self._iteration = 0, 0
        self.runs = []

    @property
    def now_ns(self):
        return self._now_ns

    def _write_workload(self, plan, path):
        operations = plan.operations
        identifiers = {op.operation_id: i for i, op in enumerate(operations, 1)}
        if len(identifiers) != len(operations):
            raise ValueError("Duplicate operation ids")
        if not operations or any(op.rank not in self.capabilities.ranks for op in operations):
            raise Unsupported("The native DAG needs operations on configured GPU ranks")
        children = {name: [] for name in identifiers}
        remaining = {op.operation_id: len(op.depends_on) for op in operations}
        collectives = {name: {rank: [] for rank in members} for name, members in self.groups.items()}
        group_ids = {name: index for index, name in enumerate(self.groups)}
        collective_ids = {}
        resources = {name: index for index, name in enumerate(self.transfer_resources)}
        marked = {}
        by_rank = defaultdict(_work_record)
        with path.open("w") as stream:
            stream.write(f"POSTSIM_DAG_V4 {len(self.capabilities.ranks)} {len(operations)} "
                         f"{len(resources)} {len(self.groups)}\n")
            for name, index in resources.items():
                stream.write(f"{index} {self.transfer_resources[name]['bandwidth_bytes_per_s'] / 1e9:.17g} "
                             f"{self.transfer_resources[name]['latency_ns']}\n")
            strategies = {"tp": 0, "dp": 1, "ep": 3, "dp_ep": 4}
            for name, members in self.groups.items():
                stream.write(f"{group_ids[name]} {strategies[self.group_strategies[name]]} {len(members)} {' '.join(map(str, members))}\n")
            for op in operations:
                if op.kind not in self.capabilities.operation_kinds:
                    raise Unsupported(f"Native SimAI DAG does not implement {op.kind}")
                if any(type(v) is not int for v in (op.duration_ns, op.communication_bytes, op.memory_bytes)):
                    raise ValueError("Native operation durations and byte counts must be integers")
                group_id, sequence = -1, -1
                matrix = op.peer_bytes
                if matrix and op.kind != "all_to_all":
                    raise Unsupported("Peer byte matrices belong to AllToAll")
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
                    if (op.duration_ns or op.memory_bytes or op.transfer_path
                            or op.communication_bytes < (0 if matrix else 1)
                            or op.communication_group not in self.groups
                            or op.rank not in self.groups[op.communication_group]):
                        raise Unsupported("Collectives require positive bytes and membership in their configured group")
                    members = self.groups[op.communication_group]
                    if len(members) < 2:
                        raise Unsupported("A singleton collective must be removed when expanding the runtime workload")
                    if matrix:
                        if (len(matrix) != len(members) or any(len(row) != len(members) for row in matrix)
                                or any(type(value) is not int or value < 0 for row in matrix for value in row)
                                or sum(matrix[members.index(op.rank)]) != op.communication_bytes):
                            raise ValueError("AllToAll peer matrix must match the group and each rank's input byte count")
                    if op.kind in ("reduce_scatter", "all_to_all") and not matrix and op.communication_bytes % len(members):
                        raise Unsupported("Uniform ReduceScatter/AllToAll input bytes must divide the group size")
                    group_id = group_ids[op.communication_group]
                    rank_collectives = collectives[op.communication_group][op.rank]
                    sequence = len(rank_collectives)
                    key = (group_id, sequence)
                    collective = collective_ids.setdefault(key, len(collective_ids))
                    rank_collectives.append((op.kind, matrix if matrix else op.communication_bytes))
                for parent in op.depends_on:
                    if parent not in identifiers:
                        raise ValueError(f"Unknown operation dependency: {parent}")
                    if operations[identifiers[parent] - 1].rank != op.rank:
                        raise Unsupported("DAG edges stay within a rank; collectives synchronize ranks")
                    children[parent].append(op.operation_id)
                identifier = identifiers[op.operation_id]
                notify = op.state is not None or op.optimizer_step is not None
                if notify:
                    marked[identifier] = op
                fields = [identifier, op.rank, op.kind, op.duration_ns,
                          op.memory_bytes if op.kind == "transfer" else op.communication_bytes,
                          group_id, sequence, collective, int(notify), len(op.depends_on), *(identifiers[p] for p in op.depends_on)]
                fields.extend((len(op.transfer_path), *(resources[name] for name in op.transfer_path)))
                fields.extend((len(matrix), *(value for row in matrix for value in row)))
                stream.write(" ".join(map(str, fields)) + "\n")
                _add_work(by_rank[str(op.rank)], op.kind, op.duration_ns,
                          op.memory_bytes if op.kind == "transfer" else op.communication_bytes)
        for name, rank_collectives in collectives.items():
            expected = next(iter(rank_collectives.values()))
            if any(items != expected for items in rank_collectives.values()):
                raise Unsupported(f"Group {name} members must issue matching collectives in the same order")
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
        return marked, {"status": "available", "graphs": 1, "by_rank": dict(by_rank)}

    def execute(self, plan, *, on_operation=None):
        index = self._iteration
        workload = self.output / f"graph_{index:04d}.txt"
        marked, work = self._write_workload(plan, workload)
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
        result.update(scope="Explicit operator DAG executed by native SimAI/SimCCL",
                      work=work,
                      compute_cost_source=plan.cost_provenance,
                      transfer_resources=self.transfer_resources, communication_groups=self.groups,
                      communication_group_strategies=self.group_strategies,
                      limitations=["Explicit communication groups; one compute, host, copy and communication slot per rank",
                                   "Copies share configured paths using fluid max-min fairness; no HBM/compute contention or CPU submission cost",
                                   "Compute costs and tensor states come from the supplied role model",
                                   "No H200 calibration or cross-backend concurrent contention is implied"])
        summary = self.output / f"run_{index:04d}/summary.json"
        temporary = summary.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(summary)
        self.runs.append(result)
        return Completion(plan.execution_id, start, self.now_ns,
                          tuple((rank, start + result["per_rank_completion_ns"][rank])
                                for rank in self.capabilities.ranks))

    def close(self):
        # Each call's native process is already joined by SimAISimulation.
        pass
