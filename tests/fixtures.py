"""Shared synthetic inputs; no measurements, checkpoints or GPU execution."""
from copy import deepcopy
import json
import math
from pathlib import Path
import re

from postsim.contracts import Command, ExecutionPlan, Operation

ROOT = Path(__file__).resolve().parents[1]
CONTROL_PRESETS_NS = json.loads((ROOT / "profiles/control/presets.json").read_text())["duration_ns"]
SERVING = ROOT / "related_work_code/llmservingsim"
REPOSITORY = ROOT / "related_work_code/simai"
BINARY = ROOT.parent / ".artifacts/builds/simai_ns3/bin/scratch/ns3.36.1-AstraSimNetwork-default"
ASTRA = SERVING / "astra-sim/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware"


def small_source():
    shapes = {"model.embed_tokens": {"weight": (32, 16)}, "lm_head": {"weight": (32, 16)},
              "root": {"model.norm.weight": (16,)},
              "model.layers.0": {"self_attn.q_proj.weight": (16, 16), "self_attn.k_proj.weight": (8, 16),
                                 "self_attn.v_proj.weight": (8, 16), "self_attn.o_proj.weight": (16, 16),
                                 "self_attn.q_norm.weight": (4,), "self_attn.k_norm.weight": (4,),
                                 "mlp.gate_proj.weight": (32, 16), "mlp.up_proj.weight": (32, 16),
                                 "mlp.down_proj.weight": (16, 32), "input_layernorm.weight": (16,),
                                 "post_attention_layernorm.weight": (16,)}}
    units = []
    for name, entries in shapes.items():
        tensors = [{"name": f"{name}.{p}" if name != "root" else p, "shape": shape,
                    "shard_shape": (shape[0] // 2, *shape[1:]),
                    "local_shapes": [(shape[0] // 2, *shape[1:])] * 2} for p, shape in entries.items()]
        count = sum(math.prod(t["shape"]) for t in tensors)
        units.append({"name": name, "parameters": len(tensors), "numel": count, "shard_numel": count // 2,
                      "local_numel": [count // 2] * 2,
                      "tensors": tensors})
    ranks = []
    for rank in range(2):
        batches = [{"sample_ids": [f"r{rank}m{micro}"], "tokens": length, "sequence_lengths": [length],
                    "response_tokens": length - 4, "max_response_length": length - 4,
                    "sync_gradients": True} for micro, length in enumerate((8, 12))]
        ranks.append({"rank": rank, "sample_ids": [s for batch in batches for s in batch["sample_ids"]],
                      "micro_batches": batches})
    return {"engine": "fsdp2", "component": "actor", "algorithm": "grpo", "reference": True, "ranks": 2,
            "controller": {"routing_seed": 42, "rollout_moe": None, "critic_warmup": 0},
            "model": {"hidden_size": 16, "intermediate_size": 32, "layers": 1, "attention_heads": 4,
                      "kv_heads": 2, "head_dim": 4, "vocab_size": 32, "units": units,
                      "head": {"kind": "language", "name": "lm_head", "unit": "lm_head", "out_features": 32, "bias": False}},
            "settings": {"forward_prefetch": False, "reshard_after_forward": True, "gradient_checkpointing": True,
                         "parameter_offload": False, "optimizer_offload": False,
                         "defer_gradient_sync": False, "temperature": 0.7, "use_kl_loss": True,
                         "logprob_kernel": "flash_cross_entropy"},
            "steps": [{"round_id": 0, "epoch_id": 0, "minibatch_id": 0, "ranks": ranks}]}


def add_forwards(source):
    source["forwards"] = []
    for step in source["steps"]:
        for role in ("old_log_prob", "reference"):
            ranks = deepcopy(step["ranks"])
            if role == "reference":
                for entry in ranks:
                    batches = entry["micro_batches"]
                    entry["micro_batches"] = [{"sample_ids": entry["sample_ids"],
                        "tokens": sum(b["tokens"] for b in batches),
                        "response_tokens": sum(b["response_tokens"] for b in batches),
                        "max_response_length": max(b["max_response_length"] for b in batches),
                        "sequence_lengths": [n for b in batches for n in b["sequence_lengths"]]}]
            source["forwards"].append({"round_id": step["round_id"], "role": role, "ranks": ranks})
    return source


def publication_source():
    source = small_source()
    tensors = {t["name"]: t for u in source["model"]["units"] for t in u["tensors"]}
    source["model"]["parameter_order"] = ["model.embed_tokens.weight", *[
        name for name in tensors if name.startswith("model.layers.")], "model.norm.weight", "lm_head.weight"]
    source["publication"] = {"backend": "naive", "bucket_bytes": 128,
                             "free_cache_engine": True, "tensor_parallel_size": 2,
                             "data_parallel_size": 1, "expert_parallel_size": 1,
                             "dtype": "bfloat16", "layered_summon": False}
    return source


def prepared_task():
    """Small normalized task, independent of the public example's input format."""
    source = add_forwards(publication_source())
    model = source["model"]
    model.update(model_type="qwen3", qk_norm=True, tie_word_embeddings=False,
                 parameters=sum(unit["numel"] for unit in model["units"]))
    architecture = {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"],
                    "num_hidden_layers": model["layers"], "num_attention_heads": model["attention_heads"],
                    "num_key_value_heads": model["kv_heads"], "tie_word_embeddings": False,
                    "attention_bias": False, "attention_dropout": 0.0,
                    "hidden_act": "silu", "use_sliding_window": False,
                    **{key: model[key] for key in ("hidden_size", "intermediate_size", "head_dim", "vocab_size")}}
    samples = [{"sample_id": sample, "group_id": f"g{rank['rank']}", "prompt_tokens": 4,
                "output_tokens": batch["tokens"] - 4}
               for rank in source["steps"][0]["ranks"] for batch in rank["micro_batches"]
               for sample in batch["sample_ids"]]
    return {"model_name": "postsim-test/tiny-qwen", "model_config": architecture, "training": source,
            "logprob_kernel": "flash_cross_entropy",
            "generation": {"max_num_seqs": 4, "max_num_batched_tokens": 32,
                           "gpu_memory_utilization": 0.0001, "block_size": 16,
                           "enable_chunked_prefill": True, "long_prefill_token_threshold": 0,
                           "reserve_full_isl": True, "async_scheduling": True,
                           "dtype": "bfloat16", "kv_cache_dtype": "bfloat16",
                           "cudagraph": {"mode": "FULL_AND_PIECEWISE"}},
            "sampling": {"temperature": 0.7, "top_k": 20, "top_p": 0.8,
                         "logprobs": 0, "logprobs_mode": "processed_logprobs"},
            "workload": {"rounds": [{"samples": samples,
                "training": {"epochs": [[[sample["sample_id"] for sample in samples]]]}}]}}


def collective_plan(ranks):
    operations = []
    for rank in range(ranks):
        parents = ()
        for kind in ("all_gather", "reduce_scatter", "all_reduce"):
            name = f"{rank}/{kind}"
            operations.append(Operation(name, kind, rank, 0, parents,
                                        communication_bytes=65536))
            parents = (name,)
    return ExecutionPlan(Command("direct_link", "update", 0, (), 0),
                         tuple(operations), (), (), (), "synthetic link validation")


def inputs(output, ranks=2):
    # Virtual same-domain links for native dependency/resource contract checks.
    (output / "topology.txt").write_text(
        f"{ranks + 1} {ranks} 1 0 {ranks} H100\n{ranks}\n" + "".join(
            f"{rank} {ranks} 2880Gbps 0.000025ms 0\n" for rank in range(ranks)))
    (output / "empty.txt").write_text("0\n")
    config = (REPOSITORY / "astra-sim-alibabacloud/inputs/config/SimAI.conf").read_text()
    config = re.sub(r"(?m)^(FLOW_FILE|TRACE_FILE) .*$", r"\1 empty.txt", config)
    (output / "network.conf").write_text(config)
