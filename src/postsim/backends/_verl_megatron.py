"""Real Bridge/Core configuration and verl microbatch preparation; no GPU model."""
import json
import math
from pathlib import Path
import sys

from ..publication import qwen3_visual_tp_axis
from .reward_config import reward_model_source, scalar_reward_config


def compose_task(task, ranks, root):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    import verl
    with initialize_config_dir(config_dir=str(Path(verl.__file__).parent / "trainer/config"), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=["model_engine=megatron"])
    for key, value in task["verl"].items():
        if key != "model_engine":
            engine_fields = {"critic.megatron.use_dynamic_bsz", "critic.megatron.micro_batch_size_per_gpu",
                             "critic.megatron.infer_micro_batch_size_per_gpu", "actor_rollout_ref.rollout.limit_images"}
            overrides = any(key.startswith(role + ".megatron." + field + ".") for role in (
                "actor_rollout_ref.actor", "actor_rollout_ref.ref", "critic")
                for field in ("override_transformer_config", "override_ddp_config"))
            overrides = overrides or key.startswith((
                "actor_rollout_ref.actor.optim.override_optimizer_config.",
                "critic.optim.override_optimizer_config."))
            OmegaConf.update(config, key, value, merge=True, force_add=key in engine_fields or overrides
                or key.startswith(("actor_rollout_ref.rollout.engine_kwargs.vllm.",
                                   "reward.reward_model.rollout.engine_kwargs.vllm.")))
        elif value != "megatron":
            raise ValueError("Megatron preparation requires model_engine=megatron")
    per_node = task["verl"].get("trainer.n_gpus_per_node", ranks)
    nodes = task["verl"].get("trainer.nnodes", 1)
    if (type(per_node) is not int or type(nodes) is not int
            or per_node < 1 or nodes < 1 or per_node * nodes != ranks):
        raise ValueError("Megatron node count and GPUs per node must match the physical rank count")
    derived = {"trainer.n_gpus_per_node": per_node, "trainer.nnodes": nodes,
        "actor_rollout_ref.model.path": str(root / "model"),
        **{f"actor_rollout_ref.rollout.{k}": task["generation"][k] for k in (
            "dtype", "max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization", "enable_chunked_prefill")},
        **{f"actor_rollout_ref.rollout.{k}": task["sampling"][k] for k in ("temperature", "top_k", "top_p")},
        "actor_rollout_ref.rollout.enforce_eager": task["generation"]["cudagraph"]["mode"] == "NONE"}
    if "critic_model_config" in task:
        derived["critic.model.path"] = str(root / "critic_model")
    if task["verl"].get("reward.reward_model.enable", False):
        derived.update({"reward.reward_model.model_path": str(root / "reward_model"),
            "reward.reward_model.rollout.engine_kwargs.vllm.runner": "pooling",
            "reward.reward_model.rollout.engine_kwargs.vllm.convert": "classify"})
    for key, value in derived.items():
        OmegaConf.update(config, key, value, merge=True,
            force_add=key.startswith("reward.reward_model.rollout.engine_kwargs.vllm."))
    OmegaConf.resolve(config)
    OmegaConf.save(config, root / "resolved_config.yaml")
    config = OmegaConf.to_container(config)
    if (not config["trainer"]["use_v1"] or config["trainer"]["v1"]["trainer_mode"] != "sync"
            or not config["actor_rollout_ref"]["hybrid_engine"]
            or config["algorithm"]["adv_estimator"] not in ("grpo", "gae")
            or config["algorithm"]["filter_groups"]["enable"] or config["distillation"]["enabled"]
            or config["algorithm"]["rollout_correction"]["bypass_mode"]
            or config["trainer"]["v1"]["sync"].get("parameter_sync_step", 1) != 1):
        raise ValueError("Megatron source requires ordinary synchronous GRPO/PPO")
    if type(config["trainer"]["critic_warmup"]) is not int or config["trainer"]["critic_warmup"] < 0:
        raise ValueError("critic_warmup must be a nonnegative integer")
    rollout = config["actor_rollout_ref"]["rollout"]
    if rollout["checkpoint_engine"]["backend"] != "naive" or rollout["full_determinism"]:
        raise ValueError("Megatron source requires naive publication and ordinary replica routing")
    return config


def parallel_layout(engine, ranks, component):
    from megatron.core.parallel_state import RankGenerator
    tp, ep = engine.tensor_model_parallel_size, engine.expert_model_parallel_size
    etp = engine.expert_tensor_parallel_size or tp
    if (engine.pipeline_model_parallel_size != 1 or engine.virtual_pipeline_model_parallel_size is not None
            or engine.context_parallel_size != 1 or engine.dynamic_context_parallel
            or etp != tp or ranks % (tp * ep)):
        raise ValueError("Megatron currently needs PP=CP=1, expert TP=TP and complete DP/TP/EP groups")
    dense = RankGenerator(tp=tp, ep=1, dp=ranks // tp, pp=1, cp=1, order="tp-cp-ep-dp-pp")
    expert = RankGenerator(tp=etp, ep=ep, dp=ranks // (etp * ep), pp=1, cp=1, order="tp-cp-ep-dp-pp")
    groups, strategies, by_rank = {}, {}, {str(r): {} for r in range(ranks)}
    for kind, values, strategy in (("tp", dense.get_ranks("tp"), "tp"),
            ("dp", dense.get_ranks("dp"), "dp"), ("ep", expert.get_ranks("ep"), "ep"),
            ("expert_dp", expert.get_ranks("dp"), "dp_ep"),
            ("tp_ep", expert.get_ranks("tp-ep"), "tp")):
        for index, members in enumerate(values):
            name = f"{component}.{kind}{index}"
            groups[name], strategies[name] = members, strategy
            for rank in members:
                by_rank[str(rank)][kind] = name
    return {"tp": tp, "ep": ep, "dp": ranks // tp, "expert_dp": ranks // (tp * ep),
            "sequence_parallel": engine.sequence_parallel and tp > 1,
            "groups": groups, "group_strategies": strategies, "by_rank": by_rank,
            "replicas": dense.get_ranks("tp")}


def optimizer_settings(optim, engine):
    from verl.utils.torch_dtypes import PrecisionType
    from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig

    override = optim.get("override_optimizer_config") or {}
    precision = override.get("use_precision_aware_optimizer", optim["use_precision_aware_optimizer"])
    if override.get("optimizer", optim["optimizer"]) != "adam":
        raise ValueError("Megatron supports Adam optimization")
    if precision != optim["use_precision_aware_optimizer"]:
        raise ValueError("Set use_precision_aware_optimizer through the verl optimizer field")
    names = {"gradient": "main_grads_dtype", "master": "main_params_dtype",
             "exp_avg": "exp_avg_dtype", "exp_avg_sq": "exp_avg_sq_dtype"}
    dtypes = {"parameter": "bf16"}
    for kind, field in names.items():
        value = override.get(field, optim.get(field, "fp32"))
        dtype = PrecisionType.to_str(PrecisionType.to_dtype(value))
        if dtype not in ("bf16", "fp32") or kind == "master" and dtype != "fp32":
            raise ValueError("Megatron state uses BF16/FP32 gradients and moments with FP32 master weights")
        dtypes[kind] = dtype
    if not precision and any(dtype != "fp32" for kind, dtype in dtypes.items() if kind != "parameter"):
        raise ValueError("BF16 gradients or moments require the precision-aware optimizer")
    if precision and (not engine.use_distributed_optimizer or override.get("store_param_remainders", True)):
        raise ValueError("Precision-aware Megatron requires distributed Adam and store_param_remainders=False")
    ddp = DistributedDataParallelConfig(use_distributed_optimizer=engine.use_distributed_optimizer,
        **({"grad_reduce_in_fp32": dtypes["gradient"] == "fp32"} | engine.override_ddp_config))
    if ddp.overlap_grad_reduce or ddp.overlap_param_gather:
        raise ValueError("This frontend implements non-overlapped Megatron gradient and parameter synchronization")
    if ddp.grad_reduce_in_fp32 != (dtypes["gradient"] == "fp32"):
        raise ValueError("Megatron gradient synchronization dtype must match its gradient buffer")
    return dict(state_dtypes=dtypes, grad_reduce_in_fp32=ddp.grad_reduce_in_fp32,
                precision_aware_optimizer=precision, store_param_remainders=False)


def model_description(hf_data, engine, parallel, component):
    import torch
    from transformers import AutoConfig
    from megatron.bridge import AutoBridge
    from megatron.core.transformer.enums import AttnBackend
    from ..megatron_state import parameter_layout

    data = dict(hf_data)
    kind = data.pop("model_type")
    if kind not in ("qwen3", "llama", "qwen3_moe", "qwen3_vl"):
        raise ValueError("Megatron operators expand Qwen3, Llama, Qwen3 MoE and Qwen3-VL")
    hf = AutoConfig.for_model(kind, **data)
    if component == "critic":
        # verl replaces the vocabulary head with an independent scalar value head.
        hf.tie_word_embeddings = False
    text = hf.text_config if kind == "qwen3_vl" else hf
    if (hf.tie_word_embeddings or getattr(text, "attention_bias", False)
            or getattr(text, "mlp_bias", False) or text.hidden_act != "silu"
            or getattr(text, "sliding_window", None) or getattr(text, "attention_dropout", 0)):
        raise ValueError("Megatron operators require untied, bias-free, full-attention SwiGLU decoders")
    provider = AutoBridge.from_hf_config(hf).to_megatron_provider(load_weights=False)
    overrides = dict(tensor_model_parallel_size=parallel["tp"], pipeline_model_parallel_size=1,
        expert_model_parallel_size=parallel["ep"], expert_tensor_parallel_size=parallel["tp"],
        context_parallel_size=1, sequence_parallel=parallel["sequence_parallel"], variable_seq_lengths=True,
        attention_backend=AttnBackend.flash, moe_token_dispatcher_type="alltoall",
        moe_router_load_balancing_type="none", gradient_accumulation_fusion=True)
    overrides.update(engine.override_transformer_config)
    if isinstance(overrides.get("attention_backend"), str):
        overrides["attention_backend"] = AttnBackend[overrides["attention_backend"]]
    provider.apply_overrides_and_finalize(dtype=torch.bfloat16, overrides=overrides, configuration_only=True)
    if not provider.gradient_accumulation_fusion:
        raise ValueError("Megatron operators use the TransformerEngine fused weight-gradient accumulation reference")
    if (provider.recompute_granularity not in (None, "full")
            or provider.recompute_granularity == "full" and (
                provider.recompute_method != "uniform" or provider.recompute_num_layers != 1)):
        raise ValueError("Supported recompute is none or full uniform one-layer checkpoints")
    experts = provider.num_moe_experts or 0
    hidden, heads, kv, dim = provider.hidden_size, provider.num_attention_heads, provider.num_query_groups, provider.kv_channels
    ffn = provider.moe_ffn_hidden_size if experts else provider.ffn_hidden_size
    tp, ep = parallel["tp"], parallel["ep"]
    if any(n % tp for n in (heads, kv, ffn)) or experts and experts % ep:
        raise ValueError("Heads, KV groups, FFN and expert count must divide their actual groups")
    if experts and (not parallel["sequence_parallel"] and tp > 1):
        raise ValueError("Megatron TP+EP requires its internal sequence-parallel execution")
    if experts and (getattr(text, "shared_expert_intermediate_size", 0)
            or getattr(text, "decoder_sparse_step", 1) != 1 or getattr(text, "mlp_only_layers", [])):
        raise ValueError("Shared-expert model structures are not expanded by the Qwen3 MoE path")
    if experts and not 1 <= provider.moe_router_topk <= experts:
        raise ValueError("MoE top-k must select distinct available experts")
    if experts and (provider.moe_token_dispatcher_type != "alltoall"
            or provider.moe_router_load_balancing_type != "none"
            or not provider.moe_grouped_gemm or not provider.moe_permute_fusion
            or provider.moe_expert_capacity_factor is not None):
        raise ValueError("MoE uses grouped experts, fused permutation and dropless alltoall with fixed uniform routing")
    padded_vocab = math.ceil(text.vocab_size / (provider.make_vocab_size_divisible_by * tp)) * provider.make_vocab_size_divisible_by * tp
    head = {"kind": "language", "bias": False}
    if component == "critic":
        from verl.models.mcore.bridge import LinearForLastLayer
        with torch.device("meta"):
            value_head = LinearForLastLayer(hidden, 1, sequence_parallel=parallel["sequence_parallel"])
        head = {"kind": "value", "bias": value_head.bias is not None,
                "out_features": value_head.out_features, "native_path":
                    "language_model.output_layer" if kind == "qwen3_vl" else "output_layer"}
    model = dict(model_type=kind, layers=provider.num_layers, hidden_size=hidden, intermediate_size=ffn,
        attention_heads=heads, kv_heads=kv, head_dim=dim, vocab_size=text.vocab_size,
        padded_vocab_size=padded_vocab, experts=experts, top_k=getattr(provider, "moe_router_topk", 1),
        qk_norm=bool(provider.qk_layernorm), tie_word_embeddings=False,
        head=head,
        gradient_checkpointing=provider.recompute_granularity == "full",
        gradient_accumulation_fusion=provider.gradient_accumulation_fusion,
        moe_grouped_gemm=bool(provider.moe_grouped_gemm) if experts else False,
        moe_permute_fusion=bool(provider.moe_permute_fusion) if experts else False,
        calculate_per_token_loss=bool(provider.calculate_per_token_loss),
        provider=type(provider).__name__)
    if kind == "qwen3_vl":
        if (provider.freeze_language_model or not provider.freeze_vision_model
                or not provider.freeze_vision_projection or provider.dist_train.use_dist_train
                or provider.use_hf_vision_model):
            raise ValueError("Qwen3-VL uses resident TP vision/projection frozen, trainable language, without disaggregated vision")
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        with torch.device("meta"):
            vision = Qwen3VLVisionModel._from_config(hf.vision_config, attn_implementation="sdpa", dtype=torch.bfloat16)
        vision.requires_grad_(False)
        tensors = []
        for name, parameter in vision.named_parameters():
            # Native Bridge maps qkv/fc1 to TE column, output/fc2 weights to
            # row parallel; patch, position, norms and output biases replicate.
            axis = qwen3_visual_tp_axis("model.visual." + name)
            if axis is not None and parameter.shape[axis] % tp:
                raise ValueError("Vision TP must divide its actual parameter dimensions")
            tensors.append(dict(name="model.visual." + name, shape=list(parameter.shape), tp_axis=axis))
        if hf.vision_config.out_hidden_size != hidden or len(hf.vision_config.deepstack_visual_indexes) > model["layers"]:
            raise ValueError("Visual outputs and DeepStack levels must match the language model")
        model.update(vision_config=hf.vision_config.to_dict(), vision_parameters=tensors,
            frozen_vision=True, frozen_projection=True)
    model.update(parameter_layout(model, parallel))
    return model


def batches_worker(rank, directory, rounds, options, parallel, balance, distributed):
    import datetime
    import torch
    import torch.distributed as dist
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu
    from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions
    from verl.workers.engine.utils import prepare_micro_batches
    dp = parallel["dp"]
    torch.set_num_threads(1)
    if distributed:
        dist.init_process_group("gloo", init_method=(directory / "rendezvous").as_uri(),
            rank=rank, world_size=dp, timeout=datetime.timedelta(seconds=120))

    def micro(ids, sample, setting):
        lengths = [sample[s]["prompt_tokens"] + sample[s]["output_tokens"] for s in ids]
        data = TensorDict({"input_ids": tu.nested_tensor_from_tensor_list(
            [torch.zeros(n, dtype=torch.long) for n in lengths]), "sample_index": torch.arange(len(ids))}, batch_size=[len(ids)])
        tu.assign_non_tensor(data, use_dynamic_bsz=setting["dynamic"], sp_size=1,
            max_token_len_per_gpu=setting["max_tokens"], micro_batch_size_per_gpu=setting["microbatch"])
        pieces, _ = prepare_micro_batches(data, dp_group=dist.group.WORLD if distributed else None)
        rows = []
        for piece in pieces:
            selected = [ids[i] for i in piece["sample_index"].tolist()]
            lens = [sample[s]["prompt_tokens"] + sample[s]["output_tokens"] for s in selected]
            # Match verl.models.mcore.util.preprocess_thd_engine: each sequence
            # is independently aligned to TP, including when SP is disabled.
            execution_lengths = [math.ceil(n / parallel["tp"]) * parallel["tp"] for n in lens]
            visual_spans, offset = [], 0
            for identity, length in zip(selected, execution_lengths):
                visual_spans.extend([offset + start, count]
                    for media in sample[identity].get("media", []) for start, count in media["token_spans"])
                offset += length
            rows.append(dict(sample_ids=selected, sequence_lengths=lens, execution_lengths=execution_lengths,
                tokens=sum(lens), execution_tokens=sum(execution_lengths),
                response_tokens=sum(sample[s]["output_tokens"] for s in selected),
                max_response_length=max(sample[s]["output_tokens"] for s in selected),
                media=[m for s in selected for m in sample[s].get("media", [])], visual_token_spans=visual_spans))
        return rows

    steps, forwards = [], []
    try:
        for round_id, entry in enumerate(rounds):
            samples = {s["sample_id"]: s for s in entry["samples"]}
            ordered = list(samples)
            if len(ordered) % dp:
                raise ValueError("Samples must divide the actual Megatron DP group")
            if balance:
                lens = torch.tensor([samples[s]["prompt_tokens"] + samples[s]["output_tokens"] for s in ordered])
                parts = get_seqlen_balanced_partitions(calculate_workload(lens).tolist(), k_partitions=dp, equal_size=True)
                ordered = [ordered[i] for p in parts for i in p]
            count = len(ordered) // dp
            local = ordered[rank * count:(rank + 1) * count]
            if options["component"] == "actor":
                epochs = entry["training"]["epochs"]
                if len(epochs) != options["epochs"] or any(len(b) != options["minibatch"] for e in epochs for b in e):
                    raise ValueError("Actor workload epochs/minibatches differ from the resolved verl configuration")
                epochs = [[b[rank * (len(b) // dp):(rank + 1) * (len(b) // dp)] for b in e] for e in epochs]
                if round_id + 1 < options["critic_warmup"]:
                    epochs = []
            else:
                size = options["minibatch"] // dp
                if not size or count % size:
                    raise ValueError("Critic minibatch must divide its actual DP partition")
                epochs = [[local[i:i + size] for i in range(0, count, size)] for _ in range(options["epochs"])]
            for epoch_id, epoch in enumerate(epochs):
                for minibatch_id, ids in enumerate(epoch):
                    steps.append(dict(round_id=round_id, epoch_id=epoch_id, minibatch_id=minibatch_id,
                        sample_ids=ids, micro_batches=micro(ids, samples, options["train"])))
            for role, setting in options["forward"].items():
                forwards.append(dict(round_id=round_id, role=role, sample_ids=local,
                    micro_batches=micro(local, samples, setting)))
    finally:
        if distributed:
            dist.destroy_process_group()
    (directory / f"rank{rank}.json").write_text(json.dumps(dict(steps=steps, forwards=forwards)))


def component_source(task, config, ranks, root, component):
    import torch.multiprocessing as mp
    from verl.workers.config.engine import McoreEngineConfig
    critic = component == "critic"
    role = config["critic"] if critic else config["actor_rollout_ref"]["actor"]
    engine = McoreEngineConfig(**{k: v for k, v in role["megatron"].items() if k != "_target_"})
    if (role["strategy"] != "megatron" or engine.dtype != "bfloat16" or engine.use_fused_kernels
            or engine.param_offload or engine.optimizer_offload or engine.use_megatron_fsdp
            or engine.vanilla_mbridge or not engine.use_mbridge or not engine.use_remove_padding
            or engine.pad_to_length or (engine.qat["enable"] if isinstance(engine.qat, dict) else engine.qat.enable)
            or (engine.router_replay["mode"] if isinstance(engine.router_replay, dict) else engine.router_replay.mode) != "disabled"):
        raise ValueError("Megatron path requires resident packed training, default NVIDIA Bridge and no QAT/router replay")
    if role["shuffle"]:
        raise ValueError("Megatron path supports fixed minibatch order")
    optimizer = optimizer_settings(role["optim"], engine)
    parallel = parallel_layout(engine, ranks, component)
    model = model_description(task["critic_model_config"] if critic else task["model_config"], engine, parallel, component)
    rollout, ref = (config["actor_rollout_ref"][k] for k in ("rollout", "ref"))
    reference = not critic and bool(role["use_kl_loss"] or config["algorithm"]["use_kl_in_reward"])
    if reference and any(ref["megatron"][k] != role["megatron"][k] for k in (
            "tensor_model_parallel_size", "expert_model_parallel_size", "expert_tensor_parallel_size")):
        raise ValueError("Reference must use the actor's physical Megatron layout")
    if critic and not engine.use_dynamic_bsz and (
            not engine.micro_batch_size_per_gpu or not engine.infer_micro_batch_size_per_gpu):
        raise ValueError("Fixed critic batches require Megatron engine microbatch and infer microbatch sizes")
    forwards = ({"values": dict(dynamic=engine.use_dynamic_bsz,
        max_tokens=role.get("ppo_infer_max_token_len_per_gpu", 32768), microbatch=engine.infer_micro_batch_size_per_gpu)} if critic else
        {name: dict(dynamic=r["log_prob_use_dynamic_bsz"], max_tokens=r["log_prob_max_token_len_per_gpu"],
                    microbatch=r["log_prob_micro_batch_size_per_gpu"])
         for name, r in [("old_log_prob", rollout)] + ([("reference", ref)] if reference else [])})
    options = dict(component=component, critic_warmup=config["trainer"]["critic_warmup"],
        epochs=role["ppo_epochs"], minibatch=role["ppo_mini_batch_size"] * rollout["n"],
        train=dict(dynamic=engine.use_dynamic_bsz if critic else role["use_dynamic_bsz"],
                   max_tokens=role.get("ppo_infer_max_token_len_per_gpu", 32768) if critic else role["ppo_max_token_len_per_gpu"],
                   microbatch=engine.micro_batch_size_per_gpu if critic else role["ppo_micro_batch_size_per_gpu"]),
        forward=forwards)
    if options["minibatch"] % parallel["dp"]:
        raise ValueError("Global minibatch must divide Megatron DP, not total physical ranks")
    directory = root / component
    directory.mkdir()
    # Fixed-size verl batching has no DP collective. Prepare those partitions
    # serially instead of creating one Gloo process for every simulated DP rank.
    distributed = options["train"]["dynamic"] or any(item["dynamic"] for item in forwards.values())
    args = (directory, task["workload"]["rounds"], options, parallel, config["trainer"]["balance_batch"], distributed)
    if distributed:
        mp.start_processes(batches_worker, args=args, nprocs=parallel["dp"], join=True, start_method="fork")
    else:
        for rank in range(parallel["dp"]):
            batches_worker(rank, *args)
    rows = [json.loads((directory / f"rank{r}.json").read_text()) for r in range(parallel["dp"])]
    grouped = {}
    for kind, keys in (("steps", ("round_id", "epoch_id", "minibatch_id")), ("forwards", ("round_id", "role"))):
        grouped[kind] = []
        for i, row in enumerate(rows[0][kind]):
            entries = [dict(rank=parallel["replicas"][r][0], physical_ranks=parallel["replicas"][r],
                sample_ids=data[kind][i]["sample_ids"], micro_batches=data[kind][i]["micro_batches"]) for r, data in enumerate(rows)]
            if len({len(e["micro_batches"]) for e in entries}) != 1:
                raise ValueError("Megatron DP ranks require the same number of microbatches")
            grouped[kind].append({k: row[k] for k in keys} | {"ranks": entries})
    result = dict(engine="megatron", component=component, ranks=ranks,
        algorithm="ppo" if config["algorithm"]["adv_estimator"] == "gae" else "grpo",
        reference=reference, parallel=parallel, model=model, **grouped,
        settings=dict(use_distributed_optimizer=engine.use_distributed_optimizer, **optimizer,
            reference_param_offload=reference and ref["megatron"]["param_offload"],
            gradient_checkpointing=model["gradient_checkpointing"], use_kl_loss=False if critic else role["use_kl_loss"],
            temperature=1.0 if critic else rollout["temperature"], logprob_kernel="vocab_parallel_cross_entropy"),
        controller=dict(routing_seed=int(rollout["seed"]), balance_batch=config["trainer"]["balance_batch"],
                        critic_warmup=config["trainer"]["critic_warmup"],
                        training_order="explicit_global_minibatches", rollout_moe=(
                            dict(routing_policy="BALANCED", backend="triton", dispatcher="allgather_reducescatter")
                            if model["experts"] and not critic else None)))
    if not critic:
        result["publication"] = dict(backend="naive", bucket_bytes=rollout["checkpoint_engine"]["update_weights_bucket_megabytes"] << 20,
            free_cache_engine=rollout["free_cache_engine"], dtype=rollout["dtype"], layered_summon=False,
            tensor_parallel_size=rollout["tensor_model_parallel_size"],
            data_parallel_size=rollout["data_parallel_size"], expert_parallel_size=rollout["expert_parallel_size"])
    return result


def main():
    import torch
    torch.set_num_threads(1)
    root = Path(sys.argv[1]).resolve()
    request = json.loads((root / "input.json").read_text())
    task, ranks = request["task"], request["ranks"]
    for name, key in (("model", "model_config"), ("critic_model", "critic_model_config"),
                      ("reward_model", "reward_model_config")):
        if key in task:
            directory = root / name
            directory.mkdir()
            architecture = scalar_reward_config(task[key]) if name == "reward_model" else task[key]
            (directory / "config.json").write_text(json.dumps(architecture))
    config = compose_task(task, ranks, root)
    result = component_source(task, config, ranks, root, "actor")
    from .vision_config import prepare_vision_budget
    result["controller"]["vision_encoder_budget"] = prepare_vision_budget(task, config, root / "model")
    result["controller"]["reward_model"] = reward_model_source(task, config, ranks, root / "reward_model")
    if result["algorithm"] == "ppo":
        result["critic"] = component_source(task, config, ranks, root, "critic")
    assert not torch.cuda.is_initialized()
    (root / "workload.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
