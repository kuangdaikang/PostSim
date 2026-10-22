"""CPU-only worker run in the separate verl environment, not the native backend."""
import json
from pathlib import Path
import sys


def inspect_model(model_path, config, ranks):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from verl.utils.fsdp_utils import _select_fsdp2_wrap_targets

    hf = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if hf.model_type not in ("qwen3", "llama"):
        raise ValueError("Operator expansion currently supports dense Qwen3 and Llama decoder structures")
    if hf.tie_word_embeddings:
        raise ValueError("Tied embeddings require shared root-unit gradient and publication rules")
    if (getattr(hf, "use_sliding_window", False) or getattr(hf, "sliding_window", None)
            or any(kind != "full_attention" for kind in (getattr(hf, "layer_types", None) or []))
            or getattr(hf, "attention_bias", False) or getattr(hf, "mlp_bias", False)
            or hf.hidden_act != "silu" or getattr(hf, "attention_dropout", 0)):
        raise ValueError("Operator expansion requires full attention, bias-free SwiGLU and zero attention dropout")
    # Meta tensors contain shapes only: no checkpoint tensor or GPU allocation is read.
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(hf, torch_dtype=torch.float32, attn_implementation="eager")
    qk_norm = []
    for layer in model.model.layers:
        q_norm, k_norm = hasattr(layer.self_attn, "q_norm"), hasattr(layer.self_attn, "k_norm")
        if q_norm != k_norm:
            raise ValueError("Q and K normalization must use the same expanded operator path")
        qk_norm.append(q_norm)
    if len(set(qk_norm)) != 1:
        raise ValueError("Mixed decoder normalization layouts are not expanded")
    wrap = config["actor_rollout_ref"]["actor"]["fsdp_config"].get("wrap_policy", {})
    names = wrap.get("transformer_layer_cls_to_wrap", model._no_split_modules)
    if isinstance(names, str):
        names = [names]
    modules = _select_fsdp2_wrap_targets(model, names)
    module_names = {id(module): name for name, module in model.named_modules()}
    parameter_names = {id(parameter): name for name, parameter in model.named_parameters()}
    claimed = set()
    units = []
    for module in [*modules, model]:
        parameters = [p for p in module.parameters() if id(p) not in claimed]
        if not parameters:
            continue
        claimed.update(id(p) for p in parameters)
        if any(p.shape[0] % ranks for p in parameters):
            raise ValueError("Uneven FSDP parameter shards require an explicit padding model")
        numel = sum(p.numel() for p in parameters)
        units.append({"name": module_names[id(module)] or "root", "parameters": len(parameters),
                      "numel": numel, "shard_numel": numel // ranks,
                      "tensors": [{"name": parameter_names[id(p)], "shape": list(p.shape),
                                   "shard_shape": [p.shape[0] // ranks, *p.shape[1:]]} for p in parameters]})
    return {"model_type": hf.model_type, "qk_norm": qk_norm[0], "tie_word_embeddings": False,
            "hidden_size": hf.hidden_size, "intermediate_size": hf.intermediate_size,
            "layers": hf.num_hidden_layers, "attention_heads": hf.num_attention_heads,
            "kv_heads": hf.num_key_value_heads,
            "head_dim": getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads,
            "vocab_size": hf.vocab_size,
            "units": units, "parameters": sum(p.numel() for p in model.parameters()),
            "parameter_order": list(model.state_dict())}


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
            batches.append({"sample_ids": ids, "sequence_lengths": lens,
                            "tokens": sum(lens), "max_sequence_length": max(lens),
                            "sum_squared_lengths": sum(n * n for n in lens),
                            "response_tokens": sum(samples[s]["output_tokens"] for s in ids),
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
            for epoch_id, epoch in enumerate(round_input["epochs"]):
                for minibatch_id, sample_ids in enumerate(epoch):
                    count = len(sample_ids) // ranks
                    local_ids = sample_ids[rank * count:(rank + 1) * count]
                    steps.append({"round_id": round_id, "epoch_id": epoch_id,
                                  "minibatch_id": minibatch_id, "sample_ids": local_ids,
                                  "micro_batches": prepare(local_ids, samples, training_options, training=True)})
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
            for role, options in request["inference"].items():
                forwards.append({"round_id": round_id, "role": role, "sample_ids": local_ids,
                                 "micro_batches": prepare(local_ids, samples, options, training=False)})
    finally:
        dist.destroy_process_group()
    (root / f"rank{rank}.json").write_text(json.dumps({"steps": steps, "forwards": forwards}))


def main():
    import os
    import torch.multiprocessing as mp
    from omegaconf import OmegaConf
    from verl.utils.torch_functional import FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE

    root = Path(sys.argv[1]).resolve()
    request = json.loads((root / "input.json").read_text())
    config = OmegaConf.to_container(OmegaConf.load(request["runtime_config"]), resolve=True)
    actor = config["actor_rollout_ref"]["actor"]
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
        raise ValueError("Current source expands the vanilla GRPO policy loss")
    if actor["optim"]["optimizer"] != "AdamW" or actor["optim"]["optimizer_impl"] != "torch.optim":
        raise ValueError("Current source expands the torch.optim AdamW update")
    if actor["use_torch_compile"] or fsdp["use_torch_compile"]:
        raise ValueError("Compiled kernels require a corresponding operator/cost mapping")
    model = inspect_model(request["model"], config, request["ranks"])
    rollout, ref = config["actor_rollout_ref"]["rollout"], config["actor_rollout_ref"]["ref"]
    if (ref["strategy"] != "fsdp2" or ref["fsdp_config"]["model_dtype"] != "fp32"
            or not ref["fsdp_config"]["reshard_after_forward"]):
        raise ValueError("Reference expansion currently requires resharded FSDP2 with FP32 CPU master shards")
    request["inference"] = {role: {"use_dynamic_bsz": options["log_prob_use_dynamic_bsz"],
                                    "max_tokens": options["log_prob_max_token_len_per_gpu"],
                                    "micro_batch_size": options["log_prob_micro_batch_size_per_gpu"]}
                            for role, options in (("old_log_prob", rollout), ("reference", ref))}
    request["balance_batch"] = config["trainer"]["balance_batch"]
    # Fork after imports so the children share CPU library pages. No CUDA context is created.
    mp.start_processes(rank_batches, args=(root, request, actor), nprocs=request["ranks"], join=True,
                       start_method="fork")
    by_rank = [json.loads((root / f"rank{rank}.json").read_text()) for rank in range(request["ranks"])]
    steps = []
    for index, first in enumerate(by_rank[0]["steps"]):
        ranks = [{"rank": rank, "sample_ids": entries["steps"][index]["sample_ids"],
                  "micro_batches": entries["steps"][index]["micro_batches"]} for rank, entries in enumerate(by_rank)]
        if len({len(entry["micro_batches"]) for entry in ranks}) != 1:
            raise ValueError("FSDP2 DP ranks must execute the same number of micro-batches")
        steps.append({key: first[key] for key in ("round_id", "epoch_id", "minibatch_id")} | {"ranks": ranks})
    forwards = []
    for index, first in enumerate(by_rank[0]["forwards"]):
        ranks = [{"rank": rank, "sample_ids": entries["forwards"][index]["sample_ids"],
                  "micro_batches": entries["forwards"][index]["micro_batches"]} for rank, entries in enumerate(by_rank)]
        forwards.append({"round_id": first["round_id"], "role": first["role"], "ranks": ranks})
    result = {"scope": "Real verl CPU batching and meta layout; operator expansion has no calibrated compute costs",
              "ranks": request["ranks"], "model": model, "steps": steps, "forwards": forwards,
              "controller": {"balance_batch": request["balance_batch"], "training_order": "explicit_global_minibatches"},
              "publication": {"backend": rollout["checkpoint_engine"]["backend"],
                              "bucket_bytes": rollout["checkpoint_engine"]["update_weights_bucket_megabytes"] << 20,
                              "free_cache_engine": rollout["free_cache_engine"],
                              "dtype": rollout["dtype"], "layered_summon": rollout["layered_summon"],
                              "tensor_parallel_size": rollout["tensor_model_parallel_size"]},
              "settings": {"use_dynamic_bsz": actor["use_dynamic_bsz"],
                           "reshard_after_forward": fsdp["reshard_after_forward"],
                           "defer_gradient_sync": fsdp["use_no_sync_for_gradient_accumulation"],
                           "gradient_checkpointing": model_config["enable_gradient_checkpointing"],
                           "parameter_offload": fsdp["param_offload"],
                           "optimizer_offload": fsdp["optimizer_offload"],
                           "forward_prefetch": fsdp["forward_prefetch"],
                           "use_kl_loss": actor["use_kl_loss"],
                           "logprob_kernel": "flash_cross_entropy" if FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE
                           and os.environ.get("VERL_DISABLE_FLASH_ATTN_CE", "0") != "1" else "log_softmax_gather",
                           "temperature": config["actor_rollout_ref"]["rollout"]["temperature"]}}
    (root / "output.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
