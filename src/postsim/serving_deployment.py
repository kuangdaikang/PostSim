"""Resolve generation engines and their physical publication destinations."""
from copy import deepcopy


def deployment_engines(generation, publication, ranks, *, moe):
    deployment = generation.get("deployment")
    if "deployment" in generation and not isinstance(deployment, dict):
        raise ValueError("Generation deployment must be an explicit PD description")
    common = {key: value for key, value in generation.items() if key != "deployment"}
    if deployment is None:
        tp, dp, ep = (publication[key] for key in (
            "tensor_parallel_size", "data_parallel_size", "expert_parallel_size"))
        stages = [(None, {"replica_groups": [list(range(start, start + tp * dp))
                    for start in range(0, ranks, tp * dp)],
                    "tensor_parallel_size": tp, "expert_parallel_size": ep})]
    else:
        if set(deployment) != {"mode", "prefill", "decode"} or deployment["mode"] != "pd":
            raise ValueError("Generation deployment requires mode=pd, prefill and decode")
        stages = [(stage, deployment[stage]) for stage in ("prefill", "decode")]
    engines, used = [], []
    for stage, spec in stages:
        required = {"replica_groups", "tensor_parallel_size", "expert_parallel_size"}
        if not isinstance(spec, dict) or not required <= spec.keys() or set(spec) - required - common.keys():
            raise ValueError("Each generation pool needs replica_groups, TP/EP and only supported runtime overrides")
        tp, ep = spec["tensor_parallel_size"], spec["expert_parallel_size"]
        if any(type(n) is not int or n < 1 for n in (tp, ep)):
            raise ValueError("Generation TP/EP must be positive integers")
        groups = spec["replica_groups"]
        if not isinstance(groups, list) or not groups:
            raise ValueError("Each generation pool needs at least one replica group")
        for group in groups:
            if (not isinstance(group, list) or not group or len(group) % tp
                    or any(type(rank) is not int or not 0 <= rank < ranks for rank in group)):
                raise ValueError("Generation replica groups must contain valid ranks and complete TP replicas")
            if ep not in (1, len(group)) or (ep > 1 and not moe):
                raise ValueError("MoE EP must be disabled or cover the engine's full TP x DP group")
            settings = deepcopy(common)
            settings.update({key: value for key, value in spec.items() if key not in required})
            if settings["dtype"] != common["dtype"]:
                raise ValueError("P/D parameter dtypes must match publication")
            if deployment and (settings["kv_cache_dtype"] != common["kv_cache_dtype"]
                               or settings["block_size"] != common["block_size"]):
                raise ValueError("PD handoff requires matching KV dtype and block size")
            engines.append({"stage": stage, "ranks": tuple(group), "tp": tp,
                            "ep": ep, "settings": settings})
            used.extend(group)
    if sorted(used) != list(range(ranks)):
        raise ValueError("Generation pools must partition all policy ranks without overlap")
    return engines


def publication_target(source, rank):
    """One destination per training GPU, with the engine-local expert index."""
    publication = source["publication"]
    if "destinations" in publication:
        return publication["destinations"][str(rank)]
    tp, dp, ep = (publication[key] for key in (
        "tensor_parallel_size", "data_parallel_size", "expert_parallel_size"))
    return {"tp": tp, "ep": ep, "expert_rank": rank % ep,
            "tp_leader": rank % tp == 0, "engine_leader": rank % (tp * dp) == 0}
