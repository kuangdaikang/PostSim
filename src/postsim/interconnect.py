"""Validate one physical link graph and write the native SimAI topology."""
import math


def interconnect_inputs(*, ranks: int, interconnect: dict) -> tuple[str, dict]:
    """Keep physical links intact; each edge is symmetric full duplex.

    Link bandwidth is bytes/s in each direction and propagation delay is ns.
    GPU IDs are physical ranks. Native SimAI requires GPU, NVSwitch, then
    ordinary-switch IDs, with equal contiguous GPU groups per physical server.
    No logical dimensions, routes or effective path bandwidths are inferred.
    """
    if type(ranks) is not int or ranks < 1:
        raise ValueError("The topology needs a positive GPU count")
    fields = {"simccl_preset", "gpus_per_server", "nodes", "links"}
    if set(interconnect) != fields:
        raise ValueError(f"Interconnect fields must be exactly {sorted(fields)}")
    preset = interconnect["simccl_preset"]
    if preset not in ("A100", "A800", "H100", "H800"):
        raise ValueError("Choose an explicitly supported SimCCL communication preset")
    per_server = interconnect["gpus_per_server"]
    if type(per_server) is not int or per_server < 1 or ranks % per_server:
        raise ValueError("gpus_per_server must divide the GPU count into physical servers")
    nodes = interconnect["nodes"]
    if not isinstance(nodes, list) or any(
            not isinstance(node, dict) or set(node) != {"id", "kind"}
            or type(node["id"]) is not int
            or node["kind"] not in ("gpu", "nvswitch", "switch") for node in nodes):
        raise ValueError("Each topology node needs an integer id and gpu/nvswitch/switch kind")
    nodes = sorted((dict(node) for node in nodes), key=lambda node: node["id"])
    if [node["id"] for node in nodes] != list(range(len(nodes))):
        raise ValueError("Topology node IDs must be unique and contiguous from zero")
    nv_count = sum(node["kind"] == "nvswitch" for node in nodes)
    switch_count = sum(node["kind"] == "switch" for node in nodes)
    if [node["kind"] for node in nodes] != ["gpu"] * ranks + ["nvswitch"] * nv_count + ["switch"] * switch_count:
        raise ValueError("Node IDs must order GPU ranks first, then NVSwitches, then ordinary switches")
    # Native SimCCL maps rank to NVSwitch as ranks + rank // gpus_per_server.
    if nv_count and nv_count != ranks // per_server:
        raise ValueError("Native SimAI requires exactly one NVSwitch per physical server when present")
    links, seen = [], set()
    neighbors = {node["id"]: set() for node in nodes}
    for edge in interconnect["links"]:
        if set(edge) != {"source", "target", "bandwidth_bytes_per_s", "latency_ns"}:
            raise ValueError("Each link needs source, target, bandwidth_bytes_per_s and latency_ns")
        source, target = edge["source"], edge["target"]
        if (type(source) is not int or type(target) is not int
                or source not in neighbors or target not in neighbors or source == target):
            raise ValueError("Each link must join two distinct existing node IDs")
        source, target = sorted((source, target))
        if (source, target) in seen:
            raise ValueError("Parallel or duplicate physical links must be represented by one aggregate edge")
        bandwidth, latency = edge["bandwidth_bytes_per_s"], edge["latency_ns"]
        if (type(bandwidth) not in (int, float) or not math.isfinite(bandwidth) or bandwidth <= 0
                or type(latency) is not int or latency < 0):
            raise ValueError("Link bandwidth must be positive finite bytes/s and latency nonnegative integer ns")
        seen.add((source, target))
        neighbors[source].add(target)
        neighbors[target].add(source)
        links.append({"source": source, "target": target,
                      "bandwidth_bytes_per_s": float(bandwidth), "latency_ns": latency})
    visited, pending = set(), [0]
    while pending:
        node = pending.pop()
        if node not in visited:
            visited.add(node)
            pending.extend(neighbors[node] - visited)
    if visited != set(neighbors):
        raise ValueError("Physical topology must be connected")
    links.sort(key=lambda edge: (edge["source"], edge["target"]))
    graph = {"simccl_preset": preset, "gpus_per_server": per_server,
             "nodes": nodes, "links": links}
    lines = [f"{len(nodes)} {per_server} {nv_count} {switch_count} {len(links)} {preset}"]
    if nv_count + switch_count:
        lines.append(" ".join(str(node["id"]) for node in nodes[ranks:]))
    lines.extend(f"{edge['source']} {edge['target']} {edge['bandwidth_bytes_per_s'] * 8 / 1e9:.17g}Gbps "
                 f"{edge['latency_ns']}ns 0" for edge in links)
    return "\n".join(lines) + "\n", graph


def two_gpu_direct_link(hardware: dict) -> dict:
    """Read the single physical link supported by the existing baseline adapters."""
    _, graph = interconnect_inputs(ranks=hardware["gpu_count"], interconnect=hardware["interconnect"])
    if (hardware["gpu_count"] != 2 or graph["gpus_per_server"] != 2
            or len(graph["nodes"]) != 2 or len(graph["links"]) != 1):
        raise ValueError("This baseline requires two GPUs in one physical server with one direct 0-1 link")
    return graph["links"][0]
