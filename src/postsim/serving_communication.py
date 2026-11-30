"""Choose native LLMServingSim link parameters without replacing its network."""
from copy import deepcopy
import math

from .errors import CoverageMissing, Unsupported


def prepare_communication(cluster, *, profile=None, source=None):
    """Resolve one deployment to calibrated links or explicit Ring estimates.

    LLMServingSim selects operation-specific link weights for every native
    send. It cannot choose a different curve for TP and EP uses of the same
    operation, so a deployment with cross-instance collectives uses estimates
    throughout. Independent TP2 replicas can retain the calibrated curves.
    """
    from serving.core.config_builder import (
        _calibrated_physical_edges, _compute_network_dims, _resolve_dp_groups, _resolve_parallelism)
    from serving.core.hardware_defaults import apply_hardware_defaults
    from serving.core.utils import get_config

    resolved = apply_hardware_defaults(deepcopy(cluster))
    instances = [instance for node in resolved["nodes"] for instance in node["instances"]]
    for instance in instances:
        _resolve_parallelism(instance, get_config(instance["model_name"]))
    _resolve_dp_groups(instances)
    dims = _compute_network_dims(instances)
    domain_sizes = sorted({instance["tp_size"] * instance["dp_group_size"] for instance in instances})
    scope = resolved.get("collective_scope")
    calibrated = scope is not None and resolved["num_nodes"] == 1 and all(
        instance["tp_size"] == scope["ranks"]
        and instance["num_npus"] == scope["ranks"]
        and instance["ep_total"] <= scope["ranks"]
        and instance["dp_group_size"] == 1
        and instance["pd_type"] is None for instance in instances)
    graph = resolved.get("physical_network")
    if calibrated and graph is not None:
        calibrated = _calibrated_physical_edges(
            graph, instances, scope, resolved["link_bw"], resolved["link_latency"]) is not None
    metadata = {"rank_dimensions": dims, "collective_domain_sizes": domain_sizes,
                "endpoint_delay_ns": resolved.get("endpoint_delay_ns"),
                "native_model": "LLMServingSim ASTRA analytical Ring",
                "topology_scope": "physical_links" if graph is not None else "native_dimensions"}
    if calibrated:
        # Endpoint is part of the fit; retain the native builder's mismatch
        # error rather than silently using another coefficient family.
        metadata.update(kind="calibrated_parameters", source="LLMServingSim hardware.yaml",
                        scope=scope, collective_links=resolved["collective_links"])
        return resolved, metadata
    if max(domain_sizes) == 1:
        resolved.pop("collective_scope", None)
        resolved["collective_links"] = {}
        metadata.update(kind="no_collectives", source=None)
        return resolved, metadata
    if profile is None:
        if scope is not None and any(instance["pd_type"] is not None for instance in instances):
            resolved.pop("collective_scope", None)
            resolved["collective_links"] = {}
        elif scope is not None:
            raise CoverageMissing("Generation group or physical link differs from the calibrated hardware scope; "
                                  "select an explicit communication estimate database")
        metadata.update(kind="native_parameters", source="explicit cluster or hardware.yaml",
                        collective_links=resolved.get("collective_links", {}),
                        validation="No matched communication calibration asserted")
        return resolved, metadata
    if (profile["kind"] != "estimated" or profile["model"] != "llmservingsim_ring"
            or resolved["num_nodes"] != 1
            or any(size not in profile["domain_sizes"] for size in domain_sizes)
            or any(instance["pp_size"] != 1 for instance in instances)):
        raise Unsupported("Communication estimates cover only the declared collective rank counts without PP")
    # The library changes edge weights, never physical paths or logical groups.
    def adjusted(bandwidth, latency, rule):
        bw = bandwidth * rule["bandwidth_multiplier"]
        delay = latency * rule["latency_multiplier"] + rule["extra_link_latency_ns"]
        if not math.isfinite(bw) or bw <= 0 or not math.isfinite(delay) or delay < 0:
            raise ValueError("Communication estimate coefficients must yield valid native links")
        return bw, delay

    allowed = {"all_reduce", "all_gather", "reduce_scatter"}
    if set(profile["operations"]) - allowed:
        raise Unsupported("Communication estimate operation has no native Ring implementation")
    resolved.pop("collective_scope", None)
    links = {}
    if graph is not None:
        for edge in graph["links"]:
            edge["collective_overrides"] = {}
            for operation, rule in profile["operations"].items():
                bw, delay = adjusted(edge["bandwidth_bytes_per_s"], edge["latency_ns"], rule)
                edge["collective_overrides"][operation] = {
                    "bandwidth_bytes_per_s": bw, "latency_ns": delay}
    else:
        # Native LLMServingSim callers may use its original dimension model.
        for operation, rule in profile["operations"].items():
            bw, delay = adjusted(resolved["link_bw"], resolved["link_latency"], rule)
            links[operation] = {"link_bw": [bw] * len(dims), "link_latency": [delay] * len(dims)}
    resolved["collective_links"] = links
    metadata.update(kind="estimated", source=source, coefficients=profile["operations"],
                    validation="Engineering link coefficients; not matched communication calibration")
    return resolved, metadata
