"""Resolve the pinned verl/vLLM frozen discriminative reward configuration."""
from copy import deepcopy
from dataclasses import asdict


def scalar_reward_config(architecture):
    model = deepcopy(architecture)
    if model.get("model_type") not in ("qwen3", "qwen3_vl"):
        raise ValueError("Frozen reward models support Qwen3 and Qwen3-VL")
    for config in (model, model.get("text_config", model)):
        config.update(num_labels=1, id2label={"0": "reward"}, label2id={"reward": 0})
    model.update(postsim_task="classify", head_pooling="LAST", head_dtype="float32")
    return model


def reward_model_source(task, config, ranks, model_directory):
    reward = config["reward"]["reward_model"]
    if not reward["enable"]:
        return None
    from verl.workers.config import RolloutConfig

    rollout = RolloutConfig(**{k: v for k, v in reward["rollout"].items() if k != "_target_"})
    if (reward["enable_resource_pool"] or rollout.name != "vllm"
            or rollout.pipeline_model_parallel_size != 1 or rollout.expert_parallel_size != 1
            or rollout.dtype != "bfloat16" or not rollout.free_cache_engine
            or not rollout.enable_sleep_mode or rollout.enable_prefix_caching
            or rollout.full_determinism or rollout.skip_tokenizer_init
            or not rollout.enforce_eager or rollout.quantization is not None
            or config["reward"]["custom_reward_function"]["path"] is not None):
        raise ValueError("Reward simulation requires a colocated, eager BF16 vLLM scalar model with level-1 sleep, "
                         "without PP/EP, prefix caching, quantization or custom reward functions")
    if ranks % (rollout.tensor_model_parallel_size * rollout.data_parallel_size):
        raise ValueError("The policy pool must contain complete reward TP/DP engines")
    engine = rollout.engine_kwargs.get("vllm", {}) or {}
    if (engine.get("runner", "pooling") != "pooling" or engine.get("convert", "classify") != "classify"
            or engine.get("pooler_config", {}).get("seq_pooling_type", "LAST") != "LAST"):
        raise ValueError("Discriminative reward models require vLLM pooling/classify with LAST pooling")
    model = scalar_reward_config(task["reward_model_config"])
    if ("vision_config" in task["model_config"]) != ("vision_config" in model):
        raise ValueError("Visual policy samples require an independent visual reward model")
    result = {"model_name": task["reward_model_name"], "model_config": model,
              "rollout": asdict(rollout), "vision_encoder_budget": None}
    if model["model_type"] == "qwen3_vl":
        from .vision_config import prepare_vision_budget
        # The independent reward name is a component identity; its frozen
        # Qwen3-VL frontend uses the already selected policy processor metadata.
        visual_task = {"model_config": model, "model_name": task["model_name"]}
        if "processor" in task:
            visual_task["processor"] = task["processor"]
        result["vision_encoder_budget"] = prepare_vision_budget(visual_task,
            {"actor_rollout_ref": {"rollout": result["rollout"]}}, model_directory, task_type="classify")
    return result
