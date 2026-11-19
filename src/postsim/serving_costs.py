"""Portable vLLM module costs from one baseline profile and target dimensions.

These are generation implementations, not training-kernel substitutes. Traffic
is a workload proxy whose efficiency is calibrated by the common cost model;
collectives, CPU launches and synchronization are excluded from GPU costs.
"""
from collections import Counter
import csv
import json
import math
from pathlib import Path

from .costs import OperatorCostTable, PortableOperatorCosts
from .errors import CoverageMissing, Unsupported
from .operator_work import OperatorWork
from .moe_costs import moe_operator_keys


_GEMMS = {"qkv_proj", "o_proj", "gate_up_proj", "down_proj", "lm_head"}


def _dimensions(config, tp):
    if (config.get("model_type") not in ("qwen3", "llama", "qwen3_moe", "qwen3_vl_text") or config.get("quantization_config")
            or config.get("hidden_act", "silu") != "silu" or config.get("sliding_window")
            or config.get("attention_bias") or config.get("mlp_bias")):
        raise Unsupported("Portable generation covers unquantized Qwen3/Llama attention without linear bias")
    hidden, heads = config["hidden_size"], config["num_attention_heads"]
    kv_heads = config.get("num_key_value_heads", heads)
    intermediate = config.get("intermediate_size", config.get("moe_intermediate_size"))
    if heads % tp or intermediate % tp or max(kv_heads, tp) % min(kv_heads, tp):
        raise Unsupported("Serving head/FFN dimensions must match TP sharding or KV-head replication")
    padded_vocab = math.ceil(config["vocab_size"] / 64) * 64
    if padded_vocab % tp:
        raise Unsupported("vLLM padded vocabulary must divide TP")
    return hidden, heads // tp, max(kv_heads // tp, 1), config.get("head_dim", hidden // heads), intermediate // tp, padded_vocab // tp


def _module_shape(layer, config, tp, tokens):
    hidden, qh, kvh, dim, intermediate, vocab = _dimensions(config, tp)
    if layer in _GEMMS:
        n, k = {"qkv_proj": ((qh + 2 * kvh) * dim, hidden),
                "o_proj": (hidden, qh * dim), "gate_up_proj": (2 * intermediate, hidden),
                "down_proj": (hidden, intermediate), "lm_head": (vocab, hidden)}[layer]
        return tokens, n, k
    if layer == "embedding":
        return tokens, hidden, vocab
    if layer in ("layernorm", "final_layernorm"):
        return tokens, hidden
    if layer == "qk_norm":
        return tokens, qh + kvh, dim
    if layer == "rotary_emb":
        return tokens, qh + kvh, dim
    if layer == "act_fn":
        return tokens, intermediate
    if layer == "sampler":
        return tokens, config["vocab_size"]
    raise CoverageMissing(f"No portable generation work description for {layer}")


def serving_work(key):
    kernel, dtype, shape, lengths = key
    if not kernel.startswith("vllm/") or dtype != "bf16" or lengths:
        raise KeyError(f"Unsupported serving implementation: {key}")
    layer = kernel.rsplit("/", 1)[-1]
    size, tensor = 2, "bf16_tensor"
    if layer in _GEMMS:
        m, n, k = shape
        return OperatorWork(2 * m * n * k, size * (m * k + k * n + m * n), tensor, shape)
    if layer.startswith("attention_"):
        queries, pairs_twice, kv_tokens, qh, kvh, dim = shape[:6]
        n_prefill, n_decode = shape[6] - 1, shape[7] - 1
        decode_q_len = shape[8]
        prefill_end = 9 + 2 * n_prefill
        prefill_queries = shape[9:prefill_end:2]
        prefill_kv = [q + h - 1 for q, h in zip(prefill_queries, shape[10:prefill_end:2])]
        decode_kv = [h - 1 + decode_q_len for h in shape[prefill_end:]]
        # Select neighbours by independent request axes, not repeated total
        # work (N, N*K, 2*N*K). Max/mean captures length skew without modelling
        # a full length distribution; the exact key still retains every request.
        features = (qh, kvh, dim)
        if n_prefill:
            mean_query = sum(prefill_queries) / n_prefill
            mean_kv = sum(prefill_kv) / n_prefill
            features += (n_prefill, mean_query, mean_kv / mean_query,
                         max(prefill_queries) / mean_query, max(prefill_kv) / mean_kv)
        if n_decode:
            mean_kv = sum(decode_kv) / n_decode
            features += (n_decode, mean_kv, decode_q_len, max(decode_kv) / mean_kv)
        return OperatorWork(2 * pairs_twice * qh * dim,
                            size * dim * (2 * queries * qh + 2 * kv_tokens * kvh),
                            "bf16_tensor_mma_sync" if "/flash_attention_v2/" in kernel else tensor, features)
    if layer == "embedding":
        tokens, hidden, _ = shape
        return OperatorWork(0, 8 * tokens + 2 * size * tokens * hidden, "fp32", shape)
    if layer in ("layernorm", "final_layernorm"):
        tokens, hidden = shape
        # Decoder norms include residual-add variants. Keep their measured
        # module family separate from the final norm and training RMSNorm.
        return OperatorWork(8 * tokens * hidden, size * (4 * tokens * hidden + hidden), "fp32", shape)
    if layer == "qk_norm":
        tokens, heads, dim = shape
        return OperatorWork(8 * tokens * heads * dim, size * (2 * tokens * heads * dim + 2 * dim), "fp32", shape)
    if layer == "rotary_emb":
        tokens, heads, dim = shape
        return OperatorWork(6 * tokens * heads * dim, size * tokens * dim * (2 * heads + 2), "fp32", shape)
    if layer == "act_fn":
        tokens, intermediate = shape
        return OperatorWork(5 * tokens * intermediate, 3 * size * tokens * intermediate, "fp32", shape)
    if layer in ("sampler_sort", "sampler_triton"):
        sequences, vocab = shape
        # vLLM 0.24 switches from vocabulary sort to Triton selection at 8
        # sequences. Distinct algorithms need distinct efficiency families.
        passes = math.log2(vocab) if layer == "sampler_sort" else 1
        return OperatorWork(0, sequences * vocab * (size + 4) * passes, "fp32", shape)
    raise KeyError(f"Unsupported serving work: {key}")


def _attention_shape(config, tp, prefills, decodes, decode_q_len=1):
    """Keep work totals and canonical request composition in the cost key.

    Counts/history use +1 because operator-table dimensions must be positive.
    Request order does not change the reference Attention work description.
    """
    _, qh, kvh, dim, _, _ = _dimensions(config, tp)
    queries = sum(q for q, _ in prefills) + len(decodes) * decode_q_len
    pairs_twice = sum(q * (2 * history + q + 1) for q, history in prefills)
    pairs_twice += sum(decode_q_len * (2 * history + decode_q_len + 1) for history in decodes)
    kv_tokens = sum(q + history for q, history in prefills) + sum(h + decode_q_len for h in decodes)
    regime = "mixed" if prefills and decodes else "prefill" if prefills else "decode"
    composition = (len(prefills) + 1, len(decodes) + 1, decode_q_len)
    composition += tuple(value for q, history in sorted(prefills) for value in (q, history + 1))
    composition += tuple(history + 1 for history in sorted(decodes))
    return f"attention_{regime}", (queries, pairs_twice, kv_tokens, qh, kvh, dim, *composition)


def _profile_prefills(tokens, key):
    """Recover the profiler's balanced prefill shots from its exported axes."""
    if not tokens:
        return []
    count = max(1, math.ceil(tokens / (2 * key)))
    base, extra = divmod(tokens, count)
    chunks = [base + (i < extra) for i in range(count)]
    return [(q, round(key - q / 2)) for q in chunks]


def load_serving_profile(directory, *, model_config, tp, baseline_hardware,
                         baseline_attention_implementation, attention_source,
                         include_sampler=True):
    """Import native CSVs without constructing a separate scaling instance."""
    import yaml
    implementations = {"flash_attention_v2", "flash_attention_v3"}
    if baseline_attention_implementation not in implementations or not attention_source:
        raise ValueError("Serving costs need a reference attention implementation and baseline evidence")
    directory = Path(directory)
    if directory.name != f"tp{tp}":
        raise ValueError("Baseline profile folder must identify the declared TP degree")
    config = (json.loads(Path(model_config).read_text())
              if not isinstance(model_config, dict) else model_config)
    _dimensions(config, tp)
    meta = yaml.safe_load((directory.parent / "meta.yaml").read_text())
    if meta.get("gpu") != baseline_hardware.name or config.get("torch_dtype") != "bfloat16":
        raise ValueError("Serving baseline hardware/dtype does not match its metadata")
    if not meta["engine_effective"]["enforce_eager"]:
        raise Unsupported("The portable serving importer currently requires an eager CUDA-active baseline")
    calibration = meta.get("sampler_calibration")
    if not calibration or calibration["implementation"] != "vllm.v1.worker.gpu.sample.sampler.Sampler":
        raise CoverageMissing("Serving baseline needs explicit native V2 sampler provenance")
    if meta["vllm_version"] != "0.24.0":
        raise Unsupported("Portable sampler dispatch is checked against vLLM 0.24.0")
    prefix = f"vllm/{meta['vllm_version']}/eager"
    attention_version = meta["engine_effective"].get("attention_config", {}).get("flash_attn_version")
    if attention_version is not None and baseline_attention_implementation != f"flash_attention_v{attention_version}":
        raise ValueError("Declared attention implementation conflicts with baseline metadata")
    entries = []
    for category in ("dense", "per_sequence", "attention"):
        path = directory / f"{category}.csv"
        with path.open() as stream:
            for row in csv.DictReader(stream):
                layer = row["layer"]
                if layer == "sampler" and not include_sampler:
                    continue
                if category == "attention":
                    if layer != "attention":
                        raise Unsupported(f"No portable description for attention module {layer}")
                    prefills = _profile_prefills(int(row["prefill_chunk"]), float(row["prefill_key"]))
                    decodes = [int(row["kv_decode"])] * int(row["n_decode"])
                    layer, shape = _attention_shape(config, tp, prefills, decodes, int(row["decode_q_len"]))
                else:
                    count = int(row["tokens" if category == "dense" else "sequences"])
                    shape = _module_shape(layer, config, tp, count)
                    if layer == "sampler":
                        layer = "sampler_triton" if count >= 8 else "sampler_sort"
                family_prefix = (f"{prefix}/{baseline_attention_implementation}"
                                 if category == "attention" else prefix)
                kernel = f"{family_prefix}/{layer}"
                entries.append({"kernel": kernel, "dtype": "bf16", "shape": list(shape),
                                "duration_ns": max(1, round(float(row["time_us"]) * 1000)),
                                "source": f"{path}#{layer}"})
    table = OperatorCostTable(baseline_hardware.name, entries, software=prefix)
    settings = dict(prefix=prefix, baseline_sampling=calibration["sampling"],
                    source=f"portable vLLM baseline: {directory}",
                    baseline_attention_implementation=baseline_attention_implementation,
                    attention_source=attention_source)
    return table, settings


def load_sampler_entries(path, *, baseline_hardware, prefix, sampling):
    """Read the independent native V2 sampler library once per database."""
    path = Path(path)
    data = json.loads(path.read_text())
    if (data["hardware"] != baseline_hardware.name
            or f"vllm/{data['vllm']}/eager" != prefix
            or data["implementation"] != "vllm.v1.worker.gpu.sample.sampler.Sampler"
            or data["sampling"] != sampling):
        raise ValueError("Sampler baseline must match the baseline hardware, implementation and sampling contract")
    entries = []
    for row in data["rows"]:
        if not row["mode"].startswith("grpo"):
            continue
        shape = (row["sequences"], row["vocab_size"])
        layer = "sampler_triton" if shape[0] >= 8 else "sampler_sort"
        entries.append({"kernel": f"{prefix}/{layer}", "dtype": "bf16", "shape": list(shape),
                        "duration_ns": max(1, round(row["time_us"] * 1000)),
                        "source": f"{path}#{row['mode']}:sequences={shape[0]}:vocab={shape[1]}"})
    return entries


class ServingCosts:
    """External LLMServingSim provider; only the baseline has performance CSVs."""
    def __init__(self, costs, *, prefix, sampling, baseline_sampling, source,
                 baseline_attention_implementation, attention_source,
                 communication_profile=None, communication_source=None):
        self.costs, self.prefix, self.source = costs, prefix, source
        self.communication_profile = communication_profile
        self.communication_source = communication_source
        self.baseline_attention_implementation = baseline_attention_implementation
        self.attention_source = attention_source
        self.sampling, self.baseline_sampling = sampling, baseline_sampling
        self.lookups = {}
        self.counts = Counter()
        self.execution_modes = Counter()

    @classmethod
    def from_profile(cls, directory, *, model_config, tp, baseline_hardware, target_hardware, sampling,
                     baseline_attention_implementation, attention_source,
                     sampler_baseline=None):
        table, settings = load_serving_profile(directory, model_config=model_config, tp=tp,
            baseline_hardware=baseline_hardware,
            baseline_attention_implementation=baseline_attention_implementation,
            attention_source=attention_source, include_sampler=sampler_baseline is None)
        if sampler_baseline is not None:
            entries = list(table.entries.values()) + load_sampler_entries(sampler_baseline,
                baseline_hardware=baseline_hardware, prefix=settings["prefix"],
                sampling=settings["baseline_sampling"])
            table = OperatorCostTable(baseline_hardware.name, entries, software=table.software)
        costs = PortableOperatorCosts(table, baseline_hardware=baseline_hardware,
                                      target_hardware=target_hardware, work_estimator=serving_work)
        return cls(costs, sampling=dict(sampling), **settings)

    def __call__(self, layer, config, tp, batch):
        key = self.operator_key(layer, config, tp, batch)
        return 0 if key is None else self._lookup(key, batch)

    def operator_key(self, layer, config, tp, batch):
        """Expose the same local implementation key to composed inference graphs."""
        _dimensions(config, tp)
        if config.get("torch_dtype", config.get("dtype")) != "bfloat16":
            raise CoverageMissing("Only the BF16 generation implementation has portable baseline costs")
        # GPU-active costs exclude host submission gaps. Reuse the reference
        # kernels at the scheduler's shapes; graph replay gets no speed factor.
        prefix = self.prefix
        if layer in ("last_token_pool", "pool_cast", "score_head"):
            if config.get("postsim_task") != "classify" or config.get("num_labels") != 1:
                raise Unsupported("Scalar pooling costs require the classification task")
            count = batch.lm_head_len
            if not count:
                return None
            key = {"last_token_pool": ("last_token_pool", "bf16", (count, config["hidden_size"]), ()),
                   "pool_cast": ("gradient_cast_bf16_fp32", "fp32", (count * config["hidden_size"],), ()),
                   "score_head": ("gemm_nt", "fp32", (count, 1, config["hidden_size"]), ())}[layer]
            return key
        if layer == "attention":
            # Scale the chosen reference implementation, even when the target
            # runtime would select a different kernel/library. This estimates
            # reference-model work, not target kernel executability.
            prefix = f"{prefix}/{self.baseline_attention_implementation}"
            layer, shape = _attention_shape(config, tp,
                list(zip(batch.batch.prefill_q_list, batch.batch.prefill_k_list)),
                batch.batch.decode_k_list, batch.decode_q_len)
        else:
            if layer == "sampler" and self.sampling != self.baseline_sampling:
                raise CoverageMissing("Sampler algorithm/settings differ from the native V2 baseline")
            tokens = batch.lm_head_len if layer in ("lm_head", "sampler") else batch.total_len
            if not tokens:
                return None
            shape = _module_shape(layer, config, tp, tokens)
            if layer == "sampler":
                layer = "sampler_triton" if tokens >= 8 else "sampler_sort"
        return f"{prefix}/{layer}", "bf16", shape, ()

    def moe_components(self, config, *, gate_tokens, gathered_tokens, expert_counts, intermediate, batch):
        """Sum individual native BF16 operators between collective boundaries."""
        if (config["model_type"] != "qwen3_moe" or config.get("shared_expert_intermediate_size", 0)
                or config.get("n_shared_experts", 0)):
            raise Unsupported("Portable MoE currently covers Qwen3 routed experts without shared experts")
        phases = moe_operator_keys(gate_tokens=gate_tokens, gathered_tokens=gathered_tokens,
            hidden=config["hidden_size"], intermediate=intermediate,
            global_experts=config["num_experts"], top_k=config["num_experts_per_tok"],
            expert_counts=expert_counts)
        return tuple(sum(self._lookup(key, batch) for key in phase) for phase in phases)

    def _lookup(self, key, batch):
        if key not in self.lookups:
            try:
                self.lookups[key] = self.costs.lookup(key)
            except KeyError as error:
                raise CoverageMissing(str(error)) from error
        result = self.lookups[key]
        self.counts[result["kind"]] += 1
        self.execution_modes["cuda_graph_reference" if batch.batch.cudagraph_mode else "eager"] += 1
        return result["duration_ns"]

    def report(self):
        return {"kind": "portable_vllm_modules", "baseline_hardware": self.costs.baseline_hardware.name,
                "target_hardware": self.costs.target_hardware.name, "lookup_counts": dict(self.counts),
                "execution_mode_lookups": dict(self.execution_modes),
                "unique_shapes": len(self.lookups),
                "extrapolated_shapes": sum(v["extrapolated"] for v in self.lookups.values()),
                "approximate_shapes": sum(v.get("approximate", False) for v in self.lookups.values()),
                "scaling_methods": dict(Counter(v.get("scaling_method", v["kind"]) for v in self.lookups.values())),
                "sampling": self.sampling, "accuracy_validated": False,
                "reference_attention_implementation": self.baseline_attention_implementation,
                "target_kernel_equivalence_validated": False,
                "attention_source": self.attention_source,
                "limitations": ["Reference attention is scaled to target capabilities; target kernel/library may differ and executability is not asserted",
                                "Baseline device overhead and implementation efficiency transfer are unvalidated",
                                "Module traffic is an aggregate proxy; no CPU launches or collectives included",
                                "CUDA Graph batches reuse eager GPU-active costs at scheduled shapes; compilation/fusion differences and replay overhead are not separately calibrated",
                                "BF16 Triton MoE uses vLLM 0.24 default reference tiles and balanced local expert histograms; target-specific tuned tiles are not assumed",
                                "Unquantized BF16 Qwen3/Llama and Qwen3-MoE; native V2 sampler settings only"]}
