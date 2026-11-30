"""Translate one machine description and one training task into backend inputs."""
from copy import deepcopy
import json
from pathlib import Path

from .backends.fsdp2 import VerlFSDP2Source
from .hardware import GPUHardware
from .interconnect import interconnect_inputs
from .serving_deployment import deployment_engines


def policy_rank_count(task, total_ranks):
    """The policy pool is a prefix; dedicated world-model replicas follow it."""
    if type(total_ranks) is not int or total_ranks < 1:
        raise ValueError("The hardware needs a positive GPU count")
    if "planning" not in task:
        return total_ranks
    world = task["planning"]["world_model_ranks"]
    if not isinstance(world, list) or not world or any(type(rank) is not int for rank in world):
        raise ValueError("Planning needs an explicit nonempty world_model_ranks list")
    count = total_ranks - len(world)
    if count < 1 or world != list(range(count, total_ranks)):
        raise ValueError("Policy ranks must be a nonempty prefix followed by all world-model ranks")
    return count


def prepare_task(path, total_ranks, output, *, verl_repository, verl_python):
    """Resolve task structures and ask real verl for layout and microbatches."""
    path = Path(path).resolve()
    task = json.loads(path.read_text())
    ranks = policy_rank_count(task, total_ranks)
    if "training" in task or "critic_training" in task:
        raise ValueError("Use verl overrides; training layout/steps/forwards are generated at runtime")
    for field in ("model_config", "workload", *(key for key in ("critic_model_config", "reward_model_config") if key in task)):
        if isinstance(task[field], str):
            task[field] = json.loads((path.parent / task[field]).read_text())
    if "planning" in task:
        planning = task["planning"]
        if "world_model" not in planning:
            raise ValueError("Planning requires an explicit world_model architecture")
        world = planning["world_model"]
        if isinstance(world, str):
            world = planning["world_model"] = json.loads((path.parent / world).read_text())
        fields = {"model_type", "checkpoint", "transformer_config", "tokenizer_config",
                  "parameter_dtype", "compute_dtype", "action_dimensions", "generation"}
        if not isinstance(world, dict) or fields - world.keys():
            raise ValueError("Planning world_model requires its architecture, checkpoint, dtypes, action dimensions and generation settings")
    if "processor" in task and task["processor"].startswith(("./", "../")):
        task["processor"] = str((path.parent / task["processor"]).resolve())
    engine = task["verl"].get("actor_rollout_ref.actor.strategy", "fsdp2")
    if engine == "fsdp2":
        source_class, environment = VerlFSDP2Source, "verl_probe"
    elif engine == "megatron":
        from .backends.megatron import VerlMegatronSource
        source_class, environment = VerlMegatronSource, "verl_megatron_prepare"
    else:
        raise ValueError("Training requires the supported verl fsdp2 or megatron engine")
    if verl_python is None:
        verl_python = Path(__file__).resolve().parents[3] / ".venvs" / environment / "bin/python"
    task["training"] = source_class(verl_repository, verl_python).generate_task(task, ranks, output / "verl")
    task["algorithm"] = task["training"]["algorithm"]
    if task["algorithm"] == "ppo":
        actor_visual = "vision_config" in task["model_config"]
        critic_visual = "vision_config" in task["critic_model_config"]
        if actor_visual != critic_visual:
            raise ValueError("Visual PPO requires an independent visual critic; text-only critics cannot consume media")
        task["critic_training"] = task["training"].pop("critic")
    return task


def training_source(task, component="actor"):
    """Return the prepared verl source with PostSim's portable execution settings."""
    source = deepcopy(task["training" if component == "actor" else "critic_training"])
    source["settings"].update(portable_costs=True, analytic_transfers=True)
    return source


def _memory(device):
    return {"mem_size": device["memory_capacity_bytes"] / 2**30,
            "mem_bw": device["memory_bandwidth_bytes_per_s"] / 1e9,
            "mem_latency": device["memory_latency_ns"]}


def _serving_instance(hardware, model_name, generation, tp):
    gpu = hardware["gpu"]
    instance = {key: value for key, value in generation.items() if key != "gpu_memory_utilization"}
    return instance | {"model_name": model_name, "hardware": GPUHardware.from_dict(gpu).name,
        "compute_capability": gpu["compute_capability"], "npu_mem": _memory(gpu),
        "num_npus": tp, "tp_size": tp, "pd_type": None}


def _serving_cluster(hardware, graph, ranks, instances):
    return {"num_nodes": 1, "nodes": [{"num_instances": len(instances),
        "cpu_mem": _memory(hardware["cpu"]), "instances": instances}],
        "physical_network": {"nodes": graph["nodes"], "links": graph["links"],
                             "rank_to_node": list(range(ranks))}}


def _write_serving_model(root, name, architecture):
    model_file = root / (name + ".json")
    model_file.parent.mkdir(parents=True, exist_ok=True)
    language = architecture["text_config"] if architecture.get("model_type") == "qwen3_vl" else architecture
    model_file.write_text(json.dumps(language, indent=2) + "\n")


def prepare_reward_inputs(hardware, task, output):
    """Build the colocated vLLM pooling inputs from the resolved verl reward role."""
    reward = task["training"]["controller"].get("reward_model")
    if reward is None:
        return None
    rollout, architecture = reward["rollout"], deepcopy(reward["model_config"])
    engine = rollout["engine_kwargs"].get("vllm", {}) or {}
    tp, engine_dp = rollout["tensor_model_parallel_size"], rollout["data_parallel_size"]
    ranks = policy_rank_count(task, hardware["gpu_count"])
    generation = {"max_num_seqs": rollout["max_num_seqs"],
        "max_num_batched_tokens": rollout["max_num_batched_tokens"],
        "gpu_memory_utilization": rollout["gpu_memory_utilization"],
        "enable_chunked_prefill": rollout["enable_chunked_prefill"],
        "block_size": engine.get("block_size", 16),
        "long_prefill_token_threshold": engine.get("long_prefill_token_threshold", 0),
        "reserve_full_isl": engine.get("scheduler_reserve_full_isl", True),
        "async_scheduling": engine.get("async_scheduling", False),
        "dtype": rollout["dtype"], "kv_cache_dtype": engine.get("kv_cache_dtype", rollout["dtype"]),
        "cudagraph": {"mode": "NONE", "capture_sizes": [], "enable_sp": False}}
    model_alias = "reward/" + reward["model_name"]
    instance = _serving_instance(hardware, model_alias, generation, tp)
    instances = []
    for index in range(ranks // tp):
        entry = deepcopy(instance)
        if engine_dp > 1:
            entry["dp_group"] = f"reward_server{index // engine_dp}"
        instances.append(entry)
    _, graph = interconnect_inputs(ranks=hardware["gpu_count"], interconnect=hardware["interconnect"])
    directory = output / "reward_inputs"
    directory.mkdir(parents=True, exist_ok=True)
    cluster_path = directory / "physical_cluster.json"
    cluster_path.write_text(json.dumps(_serving_cluster(hardware, graph, ranks, instances), indent=2) + "\n")
    model_root = directory / "models"
    language = architecture.get("text_config", architecture)
    language.update(postsim_task="classify", num_labels=1, head_pooling="LAST", head_dtype="float32")
    _write_serving_model(model_root, model_alias, architecture)
    settings = {"task": "classify", "cluster_config": str(cluster_path),
        "model_config_root": str(model_root), "managed_residency": True,
        "routing_seed": rollout["seed"], "serving_data_parallel_size": engine_dp,
        "serving_expert_parallel_size": 1, "moe": None, **generation}
    if architecture["model_type"] == "qwen3_vl":
        settings.update(vision_config=architecture["vision_config"],
                        vision_encoder_budget=reward["vision_encoder_budget"])
    return settings


def prepare_sync_inputs(hardware, task, output):
    """Write derived backend files; none is an additional user configuration."""
    if "serving_communication" in hardware:
        raise ValueError("Serving communication belongs in LLMServingSim hardware.yaml defaults, not serving_communication")
    if any(task["training"].get(key) for key in ("transition_costs", "buffer_costs", "forward_host_costs")):
        raise ValueError("Formal synchronous RL cannot use hardware/model-specific transition, buffer or host timing tables")
    source = training_source(task)
    has_steps = any(round_.get('planning') for round_ in task['workload']['rounds'])
    if has_steps != ('planning' in task):
        raise ValueError('Planning workload steps and dedicated world-model placement must be specified together')
    if has_steps and task['model_config'].get('model_type') != 'qwen3_vl':
        raise ValueError('The fixed decoded-pixel planning path requires Qwen3-VL')
    ranks = source["ranks"]
    tp = source["publication"]["tensor_parallel_size"]
    engine_dp = source["publication"]["data_parallel_size"]
    ep = source["publication"]["expert_parallel_size"]
    moe = source["controller"]["rollout_moe"]
    total_ranks = hardware["gpu_count"]
    if (ranks != policy_rank_count(task, total_ranks)
            or any(type(n) is not int or n < 1 for n in (tp, engine_dp, ep))
            or ranks % (tp * engine_dp)):
        raise ValueError("The policy pool must match training ranks and divide into complete serving TP/DP engines")
    if (ep > 1 and (moe is None or ep != tp * engine_dp)):
        raise ValueError("verl vLLM EP must cover a complete TP x engine-DP group of a supported MoE model")
    paths = hardware["transfer_paths"]
    if set(paths) != {str(rank) for rank in range(total_ranks)} or any(
            not path or any(name not in hardware["transfer_resources"] for name in path)
            for path in paths.values()):
        raise ValueError("Every rank needs a transfer path using the machine's transfer resources")
    source["transfer_paths"] = {str(rank): paths[str(rank)] for rank in range(ranks)}
    topology, graph = interconnect_inputs(ranks=total_ranks, interconnect=hardware["interconnect"])

    # These runtime choices belong to the task, never to an inherited cluster/profile.
    generation = task["generation"]
    fields = {"max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization", "cudagraph",
              "block_size", "enable_chunked_prefill", "long_prefill_token_threshold",
              "reserve_full_isl", "async_scheduling", "dtype", "kv_cache_dtype"}
    if set(generation) - {"deployment"} != fields:
        raise ValueError(f"Task generation fields must be {sorted(fields)} plus optional deployment")
    if generation["dtype"] != source["publication"]["dtype"] or generation["dtype"] != "bfloat16":
        raise ValueError("The current training/publication path requires BF16 generation")

    engines = deployment_engines(generation, source["publication"], ranks, moe=moe is not None)
    disaggregated = "deployment" in generation
    # Physical edges are shared; native hardware.yaml supplies endpoint and scoped calibration.
    instances = []
    destinations = {}
    for engine_id, engine in enumerate(engines):
        local_tp, local_ep, members = engine["tp"], engine["ep"], engine["ranks"]
        for start in range(0, len(members), local_tp):
            entry = _serving_instance(hardware, task["model_name"], engine["settings"], local_tp)
            entry["replica_group"] = f"rollout_server{engine_id}"
            if moe is not None:
                entry["ep_size"] = local_ep
                if len(members) > local_tp:
                    entry["dp_group"] = f"rollout_server{engine_id}"
            if disaggregated:
                entry.update(pd_type=engine["stage"], ranks=list(members[start:start + local_tp]),
                             pd_handoff="request")
                # The native scheduler resolves mem_util from the instance.
                entry["npu_mem"]["mem_util"] = engine["settings"]["gpu_memory_utilization"]
            instances.append(entry)
        for offset, rank in enumerate(members):
            destinations[str(rank)] = {"tp": local_tp, "ep": local_ep,
                "expert_rank": offset % local_ep, "tp_leader": offset % local_tp == 0,
                "engine_leader": offset == 0}
    if disaggregated:
        source["publication"]["destinations"] = destinations
    cluster = _serving_cluster(hardware, graph, ranks, instances)
    (output / "physical_cluster.json").write_text(json.dumps(cluster, indent=2) + "\n")
    (output / "physical_topology.txt").write_text(topology)
    model_root = output / "models"
    architecture = task["model_config"]
    _write_serving_model(model_root, task["model_name"], architecture)

    # All ns-3 model settings come from the machine; only I/O names are generated.
    network = hardware["simai"]["network"]
    if any(key.endswith("_FILE") for key in network):
        raise ValueError("SimAI file paths are generated, not hardware parameters")
    (output / "empty.txt").write_text("0\n")
    lines = [f"{key} {value}" for key, value in network.items()]
    lines += ["FLOW_FILE empty.txt", "TRACE_FILE empty.txt"]
    lines += [f"{key} {key.lower()}.txt" for key in (
        "TRACE_OUTPUT_FILE", "FCT_OUTPUT_FILE", "PFC_OUTPUT_FILE", "QLEN_MON_FILE",
        "BW_MON_FILE", "RATE_MON_FILE", "CNP_MON_FILE")]
    (output / "network.conf").write_text("\n".join(lines) + "\n")
    settings = {"cluster_config": str(output / "physical_cluster.json"),
                "model_config_root": str(model_root), "managed_residency": True,
                "routing_seed": source["controller"]["routing_seed"],
                "serving_data_parallel_size": engine_dp, "serving_expert_parallel_size": ep,
                "moe": moe,
                **generation}
    if architecture.get("model_type") == "qwen3_vl":
        settings["vision_config"] = architecture["vision_config"]
        settings["vision_encoder_budget"] = source["controller"]["vision_encoder_budget"]
    return source, settings
