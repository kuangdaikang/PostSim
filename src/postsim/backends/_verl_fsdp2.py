"""CPU-only worker run in the separate verl environment, not the native backend."""
import json
import math
from pathlib import Path
import sys

from .reward_config import reward_model_source, scalar_reward_config


def task_config(request):
    """Compose upstream defaults; PostSim supplies only fields owned by its inputs."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    import verl

    task, ranks = request["task"], request["ranks"]
    model_dir = Path(request["output"]) / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(task["model_config"]))
    request["model"] = str(model_dir)
    generation, sampling = task["generation"], task["sampling"]
    derived = {
        "actor_rollout_ref.model.path": str(model_dir),
        "trainer.n_gpus_per_node": ranks, "trainer.nnodes": 1,
        **{f"actor_rollout_ref.rollout.{key}": generation[key] for key in (
            "dtype", "max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization",
            "enable_chunked_prefill")},
        **{f"actor_rollout_ref.rollout.{key}": sampling[key] for key in (
            "temperature", "top_k", "top_p")},
        "actor_rollout_ref.rollout.enforce_eager": generation["cudagraph"]["mode"] == "NONE",
        "actor_rollout_ref.rollout.cudagraph_capture_sizes": generation["cudagraph"].get("capture_sizes"),
        "actor_rollout_ref.rollout.logprobs_mode": sampling["logprobs_mode"],
    }
    if task["verl"].get("algorithm.adv_estimator", "gae") == "gae":
        critic_dir = Path(request["output"]) / "critic_model"
        critic_dir.mkdir()
        (critic_dir / "config.json").write_text(json.dumps(task["critic_model_config"]))
        request["critic_model"] = str(critic_dir)
        derived["critic.model.path"] = str(critic_dir)
    if task["verl"].get("reward.reward_model.enable", False):
        reward_dir = Path(request["output"]) / "reward_model"
        reward_dir.mkdir()
        (reward_dir / "config.json").write_text(json.dumps(scalar_reward_config(task["reward_model_config"])))
        request["reward_model"] = str(reward_dir)
        derived.update({"reward.reward_model.model_path": str(reward_dir),
            "reward.reward_model.rollout.engine_kwargs.vllm.runner": "pooling",
            "reward.reward_model.rollout.engine_kwargs.vllm.convert": "classify"})
    overrides = task["verl"]
    if any(key == owned or owned.startswith(key + ".") for key in overrides for owned in derived):
        raise ValueError("verl overrides duplicate fields supplied by hardware/model/generation/sampling")
    with initialize_config_dir(config_dir=str(Path(verl.__file__).parent / "trainer/config"),
                               version_base=None):
        config = compose(config_name="ppo_trainer")
    for key, value in {**overrides, **derived}.items():
        engine_fields = {"critic.fsdp.use_dynamic_bsz", "critic.fsdp.micro_batch_size_per_gpu",
                         "critic.fsdp.infer_micro_batch_size_per_gpu"}
        OmegaConf.update(config, key, value, merge=True, force_add=key in engine_fields
            or key.startswith("reward.reward_model.rollout.engine_kwargs.vllm."))
    OmegaConf.resolve(config)
    OmegaConf.save(config, Path(request["output"]) / "resolved_config.yaml")
    config = OmegaConf.to_container(config)
    actor, rollout = (config["actor_rollout_ref"][key] for key in ("actor", "rollout"))
    if task["logprob_kernel"] not in ("flash_cross_entropy", "log_softmax_gather"):
        raise ValueError("logprob_kernel must be flash_cross_entropy or log_softmax_gather")
    if (not config["trainer"]["use_v1"] or config["trainer"]["v1"]["trainer_mode"] != "sync"
            or not config["actor_rollout_ref"]["hybrid_engine"]
            or config["algorithm"]["adv_estimator"] not in ("grpo", "gae")
            or config["algorithm"]["filter_groups"]["enable"]
            or config["algorithm"]["rollout_correction"]["bypass_mode"]
            or config["distillation"]["enabled"]
            or config["trainer"]["v1"]["sync"].get("parameter_sync_step", 1) != 1):
        raise ValueError("Simulation requires ordinary colocated V1 sync GRPO/PPO, without "
                         "distillation, filtering, old-logprob bypass or decoupled updates")
    if type(config["trainer"]["critic_warmup"]) is not int or config["trainer"]["critic_warmup"] < 0:
        raise ValueError("critic_warmup must be a nonnegative integer")
    ppo = config["algorithm"]["adv_estimator"] == "gae"
    if (ppo and config["critic"]["enable"] is False) or (not ppo and config["critic"]["enable"] is True):
        raise ValueError("PPO requires an independent critic; GRPO has no critic")
    for role in ("actor", "ref"):
        engine = config["actor_rollout_ref"][role]["fsdp_config"]
        if engine["strategy"] != "fsdp2" or engine["dtype"] != "bfloat16" or engine["pad_to_length"]:
            raise ValueError("Current source requires packed FSDP2 with BF16 computation")
    if config["actor_rollout_ref"]["model"]["enable_activation_offload"] or actor["entropy_coeff"]:
        raise ValueError("Activation offload and training entropy are not expanded yet")
    if (rollout["name"] != "vllm" or any(rollout[key] != 1 for key in (
            "pipeline_model_parallel_size", "expert_parallel_size"))):
        raise ValueError("Dense generation requires vLLM DP/TP without PP or EP")
    if rollout["full_determinism"]:
        raise ValueError("Hash-based deterministic replica routing is not supported; use ordinary least-inflight routing")
    if actor["shuffle"]:
        raise ValueError("Workload supplies explicit minibatch order; set actor.shuffle=false")
    batch_size = actor["ppo_mini_batch_size"] * rollout["n"]
    for entry in request["rounds"]:
        if (len(entry["epochs"]) != actor["ppo_epochs"]
                or any(len(batch) != batch_size for epoch in entry["epochs"] for batch in epoch)):
            raise ValueError("Workload epochs/minibatches must match ppo_epochs and ppo_mini_batch_size * rollout.n")
    return config


def inspect_model(model_path, config, ranks, *, component="actor"):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForTokenClassification, AutoModelForImageTextToText
    from verl.utils.fsdp_utils import _select_fsdp2_wrap_targets

    hf = AutoConfig.from_pretrained(model_path, local_files_only=True)
    vision = hf.model_type == "qwen3_vl"
    text = hf.text_config if vision else hf
    if text.model_type not in ("qwen3", "llama", "qwen3_vl_text"):
        raise ValueError("FSDP2 expansion supports dense Qwen3/Llama and frozen Qwen3-VL")
    if vision:
        freeze_vision = (config["critic"]["fsdp"]["freeze_vision_tower"] if component == "critic"
                         else config["actor_rollout_ref"]["actor"]["freeze_vision_tower"])
        if not freeze_vision:
            raise ValueError(f"Qwen3-VL FSDP2 requires frozen vision for {component}")
    if hf.tie_word_embeddings:
        raise ValueError("Tied embeddings require shared root-unit gradient and publication rules")
    if (getattr(text, "use_sliding_window", False) or getattr(text, "sliding_window", None)
            or any(kind != "full_attention" for kind in (getattr(text, "layer_types", None) or []))
            or getattr(text, "attention_bias", False) or getattr(text, "mlp_bias", False)
            or text.hidden_act != "silu" or getattr(text, "attention_dropout", 0)):
        raise ValueError("Operator expansion requires full attention, bias-free SwiGLU and zero attention dropout")
    # Meta tensors contain shapes only: no checkpoint tensor or GPU allocation is read.
    if component == "critic":
        hf.num_labels, hf.classifier_dropout, hf.hidden_dropout, hf.summary_dropout_prob = 1, 0.0, 0.0, 0.0
    with torch.device("meta"):
        if vision and component == "critic":
            from verl.models.transformers.qwen3_vl_value import Qwen3VLForTokenClassification
            hf._attn_implementation = "eager"
            model = Qwen3VLForTokenClassification(hf)
        else:
            model_class = AutoModelForTokenClassification if component == "critic" else AutoModelForImageTextToText if vision else AutoModelForCausalLM
            model = model_class.from_config(hf, torch_dtype=torch.float32, attn_implementation="eager")
    if vision:
        from verl.workers.engine.fsdp.utils import freeze_vision_tower
        freeze_vision_tower(model)
    language = model.model.language_model if vision else model.model
    canonical = lambda name: name.replace("model.language_model.", "model.") if vision else name
    qk_norm = []
    for layer in language.layers:
        q_norm, k_norm = hasattr(layer.self_attn, "q_norm"), hasattr(layer.self_attn, "k_norm")
        if q_norm != k_norm:
            raise ValueError("Q and K normalization must use the same expanded operator path")
        qk_norm.append(q_norm)
    if len(set(qk_norm)) != 1:
        raise ValueError("Mixed decoder normalization layouts are not expanded")
    engine = config["critic"]["fsdp"] if component == "critic" else config["actor_rollout_ref"]["actor"]["fsdp_config"]
    wrap = engine.get("wrap_policy", {})
    names = wrap.get("transformer_layer_cls_to_wrap", model._no_split_modules)
    if isinstance(names, str):
        names = [names]
    modules = _select_fsdp2_wrap_targets(model, names)
    module_names = {id(module): name for name, module in model.named_modules()}
    parameter_names = {id(parameter): canonical(name) for name, parameter in model.named_parameters()}
    claimed = set()
    units = []
    for module in [*modules, model]:
        parameters = [p for p in module.parameters() if id(p) not in claimed]
        if not parameters:
            continue
        claimed.update(id(p) for p in parameters)
        numel = sum(p.numel() for p in parameters)
        tensors = []
        for parameter in parameters:
            size = math.ceil(parameter.shape[0] / ranks)
            tensors.append({"name": parameter_names[id(parameter)], "trainable": parameter.requires_grad, "shape": list(parameter.shape),
                            "shard_shape": [size, *parameter.shape[1:]],
                            "local_shapes": [[max(0, min(size, parameter.shape[0] - rank * size)),
                                              *parameter.shape[1:]] for rank in range(ranks)]})
        units.append({"name": canonical(module_names[id(module)]) or "root", "parameters": len(parameters),
                      "numel": numel, "shard_numel": sum(math.prod(t["shard_shape"]) for t in tensors),
                      "local_numel": [sum(math.prod(t["local_shapes"][rank]) for t in tensors) for rank in range(ranks)],
                      "tensors": tensors})
    head_name = "score" if component == "critic" else "lm_head"
    head = getattr(model, head_name)
    head_unit = next(unit["name"] for unit in units if any(t["name"] == head_name + ".weight" for t in unit["tensors"]))
    return {"model_type": hf.model_type, "qk_norm": qk_norm[0], "tie_word_embeddings": False,
            "hidden_size": text.hidden_size, "intermediate_size": text.intermediate_size,
            "layers": text.num_hidden_layers, "attention_heads": text.num_attention_heads,
            "kv_heads": text.num_key_value_heads,
            "head_dim": getattr(text, "head_dim", None) or text.hidden_size // text.num_attention_heads,
            "vocab_size": text.vocab_size,
            "head": {"kind": "value" if component == "critic" else "language", "name": head_name,
                     "unit": head_unit, "out_features": head.out_features, "bias": head.bias is not None},
            "units": units, "parameters": sum(p.numel() for p in model.parameters()),
            "parameter_order": [canonical(name) for name in model.state_dict()],
            "vision_config": hf.vision_config.to_dict() if vision else None,
            "native_parameter_names": {canonical(name): name for name in model.state_dict()} if vision else {}}


def rank_batches(rank, root, request, actor):
    import datetime
    import torch
    import torch.distributed as dist
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu
    from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions
    from verl.workers.engine.utils import prepare_micro_batches

    ranks = request["ranks"]
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(),
                            rank=rank, world_size=ranks, timeout=datetime.timedelta(seconds=60))
    def prepare(local_ids, samples, options, *, training):
        lengths = [samples[s]["prompt_tokens"] + samples[s]["output_tokens"] for s in local_ids]
        data = TensorDict({"input_ids": tu.nested_tensor_from_tensor_list(
            [torch.zeros(n, dtype=torch.long) for n in lengths]),
            "sample_index": torch.arange(len(local_ids))}, batch_size=[len(local_ids)])
        tu.assign_non_tensor(data, use_dynamic_bsz=options["use_dynamic_bsz"], sp_size=1,
                             max_token_len_per_gpu=options["max_tokens"],
                             micro_batch_size_per_gpu=options["micro_batch_size"])
        micro_batches, _ = prepare_micro_batches(data, dp_group=dist.group.WORLD)
        batches = []
        for index, batch in enumerate(micro_batches):
            ids = [local_ids[i] for i in batch["sample_index"].tolist()]
            lens = [samples[s]["prompt_tokens"] + samples[s]["output_tokens"] for s in ids]
            batches.append({"sample_ids": ids, "media": [media for sid in ids for media in samples[sid].get("media", [])], "sequence_lengths": lens,
                            "tokens": sum(lens), "max_sequence_length": max(lens),
                            "sum_squared_lengths": sum(n * n for n in lens),
                            "response_tokens": sum(samples[s]["output_tokens"] for s in ids),
                            "max_response_length": max(samples[s]["output_tokens"] for s in ids),
                            "sync_gradients": training and (not actor["fsdp_config"][
                                "use_no_sync_for_gradient_accumulation"] or index == len(micro_batches) - 1)})
        return batches

    training_options = {"use_dynamic_bsz": actor["use_dynamic_bsz"],
                        "max_tokens": actor["ppo_max_token_len_per_gpu"],
                        "micro_batch_size": actor["ppo_micro_batch_size_per_gpu"]}
    steps, forwards = [], []
    try:
        for round_id, round_input in enumerate(request["rounds"]):
            samples = {sample["sample_id"]: sample for sample in round_input["samples"]}
            ordered = list(samples)
            if len(ordered) % ranks:
                raise ValueError("Forward-only batches must divide evenly across DP ranks")
            if request["balance_batch"]:
                lengths = torch.tensor([samples[s]["prompt_tokens"] + samples[s]["output_tokens"] for s in ordered])
                work = calculate_workload(lengths).tolist()
                partitions = get_seqlen_balanced_partitions(work, k_partitions=ranks, equal_size=True)
                ordered = [ordered[i] for part in partitions for i in part]
            count = len(ordered) // ranks
            local_ids = ordered[rank * count:(rank + 1) * count]
            if request["component"] == "critic":
                mini = actor["ppo_mini_batch_size"] // ranks
                if actor["ppo_mini_batch_size"] % ranks or not mini or count % mini:
                    raise ValueError("Critic minibatches must divide the actual DP partition")
                local_epochs = [[local_ids[i:i + mini] for i in range(0, count, mini)]
                                for _ in range(actor["ppo_epochs"])]
            else:
                local_epochs = [[batch[rank * (len(batch) // ranks):(rank + 1) * (len(batch) // ranks)]
                                 for batch in epoch] for epoch in round_input["epochs"]]
                if round_id + 1 < request["critic_warmup"]:
                    local_epochs = []
            for epoch_id, epoch in enumerate(local_epochs):
                for minibatch_id, batch_ids in enumerate(epoch):
                    steps.append({"round_id": round_id, "epoch_id": epoch_id,
                                  "minibatch_id": minibatch_id, "sample_ids": batch_ids,
                                  "micro_batches": prepare(batch_ids, samples, training_options, training=True)})
            for role, options in request["inference"].items():
                forwards.append({"round_id": round_id, "role": role, "sample_ids": local_ids,
                                 "micro_batches": prepare(local_ids, samples, options, training=False)})
    finally:
        dist.destroy_process_group()
    (root / f"rank{rank}.json").write_text(json.dumps({"steps": steps, "forwards": forwards}))


def collect_rank_batches(directory, ranks):
    by_rank = [json.loads((directory / f"rank{rank}.json").read_text()) for rank in range(ranks)]
    groups = {}
    for kind, keys in (("steps", ("round_id", "epoch_id", "minibatch_id")),
                       ("forwards", ("round_id", "role"))):
        groups[kind] = []
        for index, first in enumerate(by_rank[0][kind]):
            entries = [{"rank": rank, "sample_ids": data[kind][index]["sample_ids"],
                        "micro_batches": data[kind][index]["micro_batches"]}
                       for rank, data in enumerate(by_rank)]
            if len({len(entry["micro_batches"]) for entry in entries}) != 1:
                raise ValueError("FSDP2 DP ranks must execute the same number of micro-batches")
            for micro in range(len(entries[0]["micro_batches"])):
                calls = {max(1, len({m["kind"] for m in entry["micro_batches"][micro].get("media", [])})) for entry in entries}
                if len(calls) != 1:
                    raise ValueError("FSDP2 ranks must make the same number of frozen frontend calls per microbatch")
            groups[kind].append({key: first[key] for key in keys} | {"ranks": entries})
    return groups


def prepare_critic(request, config, root):
    import torch.multiprocessing as mp
    from verl.workers.config.engine import FSDPEngineConfig

    critic = config["critic"]
    engine_fields = {key: value for key, value in critic["fsdp"].items() if key != "_target_"}
    # Match PPOTrainer._setup before constructing the frozen engine config.
    engine_fields.update(strategy=critic["strategy"],
        max_token_len_per_gpu=critic.get("ppo_infer_max_token_len_per_gpu", 32768),
        infer_max_token_len_per_gpu=critic.get("ppo_infer_max_token_len_per_gpu", 32768))
    engine = FSDPEngineConfig(**engine_fields)
    model_config = critic["model"]
    if (engine.strategy != "fsdp2" or engine.dtype != "bfloat16" or engine.model_dtype != "fp32"
            or engine.fsdp_size not in (-1, request["ranks"]) or engine.ulysses_sequence_parallel_size != 1
            or engine.pad_to_length or engine.use_torch_compile or engine.offload_policy
            or engine.param_offload or engine.optimizer_offload or not engine.reshard_after_forward
            or engine.mixed_precision is not None or engine.forward_only):
        raise ValueError("Critic requires packed resident FSDP2, FP32 master/BF16 compute, without compilation or offload")
    if (critic["shuffle"] or critic["loss_agg_mode"] != "token-mean"
            or critic["optim"]["optimizer"] != "AdamW" or critic["optim"]["optimizer_impl"] != "torch.optim"):
        raise ValueError("Critic currently uses deterministic minibatches, token-mean value loss and torch AdamW")
    if (not model_config["use_remove_padding"] or model_config["enable_activation_offload"]
            or model_config.get("lora_rank", 0) or model_config["use_fused_kernels"]
            or model_config["override_config"] or model_config["use_liger"]):
        raise ValueError("Critic requires unfused packed full-parameter training")
    if not engine.use_dynamic_bsz and (not engine.micro_batch_size_per_gpu or not engine.infer_micro_batch_size_per_gpu):
        raise ValueError("Fixed critic batches require critic.fsdp.micro_batch_size_per_gpu and infer_micro_batch_size_per_gpu")
    options = {"use_dynamic_bsz": engine.use_dynamic_bsz, "max_tokens": engine.infer_max_token_len_per_gpu,
               "micro_batch_size": engine.infer_micro_batch_size_per_gpu}
    critic_request = request | {"component": "critic", "inference": {"values": options}}
    training = {"use_dynamic_bsz": engine.use_dynamic_bsz, "ppo_max_token_len_per_gpu": engine.max_token_len_per_gpu,
                "ppo_micro_batch_size_per_gpu": engine.micro_batch_size_per_gpu,
                "ppo_mini_batch_size": critic["ppo_mini_batch_size"] * config["actor_rollout_ref"]["rollout"]["n"],
                "ppo_epochs": critic["ppo_epochs"],
                "fsdp_config": {"use_no_sync_for_gradient_accumulation": engine.use_no_sync_for_gradient_accumulation}}
    directory = root / "critic"
    directory.mkdir()
    mp.start_processes(rank_batches, args=(directory, critic_request, training), nprocs=request["ranks"],
                       join=True, start_method="fork")
    model_path = request.get("critic_model", model_config["path"])
    return {"engine": "fsdp2", "component": "critic", "ranks": request["ranks"],
            "model": inspect_model(model_path, config, request["ranks"], component="critic"),
            **collect_rank_batches(directory, request["ranks"]),
            "settings": {"use_dynamic_bsz": engine.use_dynamic_bsz, "reshard_after_forward": engine.reshard_after_forward,
                         "defer_gradient_sync": engine.use_no_sync_for_gradient_accumulation,
                         "gradient_checkpointing": model_config["enable_gradient_checkpointing"],
                         "parameter_offload": False, "optimizer_offload": False,
                         "optimizer_foreach": (critic["optim"].get("override_optimizer_config") or {}).get("foreach") is not False,
                         "forward_prefetch": engine.forward_prefetch, "use_kl_loss": False,
                         "temperature": 1.0, "logprob_kernel": None}}


def main():
    import os
    import torch.multiprocessing as mp
    from omegaconf import OmegaConf
    from verl.utils.torch_functional import FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE

    root = Path(sys.argv[1]).resolve()
    request = json.loads((root / "input.json").read_text())
    config = (task_config(request) if "task" in request else
              OmegaConf.to_container(OmegaConf.load(request["runtime_config"]), resolve=True))
    actor = config["actor_rollout_ref"]["actor"]
    request["component"] = "actor"
    fsdp = actor["fsdp_config"]
    model_config = config["actor_rollout_ref"]["model"]
    if (actor["strategy"] != "fsdp2" or fsdp["fsdp_size"] not in (-1, request["ranks"])
            or fsdp["ulysses_sequence_parallel_size"] != 1):
        raise ValueError("Current source requires FSDP2 with one full DP/shard group and no sequence parallelism")
    if (not model_config["use_remove_padding"] or model_config.get("lora_rank", 0)
            or model_config.get("use_fused_kernels", False) or fsdp["offload_policy"]):
        raise ValueError("Current source requires packed full-parameter training without fused LM head or CPUOffloadPolicy")
    if model_config["override_config"] or model_config.get("use_liger", False):
        raise ValueError("Model overrides and Liger kernels require a corresponding operator expansion")
    if fsdp.get("mixed_precision") is not None or fsdp["model_dtype"] != "fp32":
        raise ValueError("Current source describes FP32 master parameters, BF16 compute and FP32 gradient reduction")
    if actor["calculate_entropy"] or actor.get("calculate_sum_pi_squared", False):
        raise ValueError("Entropy and sum-pi-squared operator paths are not expanded yet")
    if actor["policy_loss"]["loss_mode"] != "vanilla":
        raise ValueError("Current source expands the vanilla clipped policy loss")
    if actor["optim"]["optimizer"] != "AdamW" or actor["optim"]["optimizer_impl"] != "torch.optim":
        raise ValueError("Current source expands the torch.optim AdamW update")
    if actor["use_torch_compile"] or fsdp["use_torch_compile"]:
        raise ValueError("Compiled kernels require a corresponding operator/cost mapping")
    model = inspect_model(request["model"], config, request["ranks"])
    if model["vision_config"]:
        merge = model["vision_config"]["spatial_merge_size"]
        for entry in request["rounds"]:
            for sample in entry["samples"]:
                for media in sample.get("media", []):
                    t, h, w = media["grid_thw"]
                    if h % merge or w % merge or sum(count for _, count in media["token_spans"]) != t * h * w // (merge * merge):
                        raise ValueError("Media spans must match Qwen3-VL processor grid and spatial merge")
    rollout, ref = config["actor_rollout_ref"]["rollout"], config["actor_rollout_ref"]["ref"]
    use_reference = bool(actor["use_kl_loss"] or config["algorithm"]["use_kl_in_reward"])
    if use_reference and (ref["strategy"] != "fsdp2" or ref["fsdp_config"]["model_dtype"] != "fp32"
            or not ref["fsdp_config"]["reshard_after_forward"]):
        raise ValueError("Reference expansion currently requires resharded FSDP2 with FP32 CPU master shards")
    forward_roles = [("old_log_prob", rollout)] + ([("reference", ref)] if use_reference else [])
    request["inference"] = {role: {"use_dynamic_bsz": options["log_prob_use_dynamic_bsz"],
                                    "max_tokens": options["log_prob_max_token_len_per_gpu"],
                                    "micro_batch_size": options["log_prob_micro_batch_size_per_gpu"]}
                            for role, options in forward_roles}
    request["balance_batch"] = config["trainer"]["balance_batch"]
    request["critic_warmup"] = config["trainer"]["critic_warmup"]
    # Fork after imports so the children share CPU library pages. No CUDA context is created.
    mp.start_processes(rank_batches, args=(root, request, actor), nprocs=request["ranks"], join=True,
                       start_method="fork")
    result = {"scope": "Real verl CPU batching and meta layout; operator expansion has no calibrated compute costs",
              "engine": "fsdp2", "component": "actor", "algorithm": "ppo" if config["algorithm"]["adv_estimator"] == "gae" else "grpo",
              "reference": bool(actor["use_kl_loss"] or config["algorithm"]["use_kl_in_reward"]),
              "ranks": request["ranks"], "model": model, **collect_rank_batches(root, request["ranks"]),
              "controller": {"balance_batch": request["balance_batch"], "training_order": "explicit_global_minibatches",
                             "routing_seed": int(rollout["seed"]), "rollout_moe": None,
                             "critic_warmup": config["trainer"]["critic_warmup"]},
              "publication": {"backend": rollout["checkpoint_engine"]["backend"],
                              "bucket_bytes": rollout["checkpoint_engine"]["update_weights_bucket_megabytes"] << 20,
                              "free_cache_engine": rollout["free_cache_engine"],
                              "dtype": rollout["dtype"], "layered_summon": rollout["layered_summon"],
                              "tensor_parallel_size": rollout["tensor_model_parallel_size"],
                              "data_parallel_size": rollout["data_parallel_size"],
                              "expert_parallel_size": rollout["expert_parallel_size"]},
              "settings": {"use_dynamic_bsz": actor["use_dynamic_bsz"],
                           "reshard_after_forward": fsdp["reshard_after_forward"],
                           "defer_gradient_sync": fsdp["use_no_sync_for_gradient_accumulation"],
                           "gradient_checkpointing": model_config["enable_gradient_checkpointing"],
                           "parameter_offload": fsdp["param_offload"],
                           "optimizer_offload": fsdp["optimizer_offload"],
                           "optimizer_foreach": (actor["optim"].get("override_optimizer_config") or {}).get("foreach") is not False,
                           "forward_prefetch": fsdp["forward_prefetch"],
                           "use_kl_loss": actor["use_kl_loss"],
                           "logprob_kernel": "flash_cross_entropy" if FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE
                           and os.environ.get("VERL_DISABLE_FLASH_ATTN_CE", "0") != "1" else "log_softmax_gather",
                           "temperature": config["actor_rollout_ref"]["rollout"]["temperature"]}}
    if model["vision_config"] and "task" in request:
        from .vision_config import prepare_vision_budget
        result["controller"]["vision_encoder_budget"] = prepare_vision_budget(request["task"], config, request["model"])
    result["controller"]["reward_model"] = reward_model_source(request.get("task", {}), config,
        request["ranks"], request.get("reward_model"))
    if "task" in request and "input_order" in request["task"]:
        result["controller"]["input_order"] = request["task"]["input_order"]
    if "task" in request:
        result["settings"]["logprob_kernel"] = request["task"]["logprob_kernel"]
    if result["algorithm"] == "ppo":
        result["critic"] = prepare_critic(request, config, root)
    (root / "output.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
