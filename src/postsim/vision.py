"""Qwen3-VL visual inference expanded into local operators and TP reductions.

Shapes and resident storage come from the task architecture.  This module has
no component timing table: the caller looks up each operator's cost separately.
The reference is BF16 vision with packed noncausal FlashAttention.
"""
from collections import Counter
from dataclasses import dataclass
import math

from .operator_work import OperatorWork
from .world_model import WorldTensor


VISION_KERNELS = frozenset({
    "torch/conv3d", "torch/layer_norm", "torch/position_indices", "torch/multiply",
    "torch/sum", "torch/rotary_frequencies", "torch/cos", "torch/sin", "torch/vision_rope",
    "torch/flash_attention_varlen_noncausal", "torch/gelu", "torch/gelu_tanh",
    "torch/copy", "torch/masked_scatter", "torch/indexed_add", "torch/masked_zero", "torch/bias_add",
})


@dataclass(frozen=True)
class VisionOperator:
    name: str
    kernel: str
    dtype: str
    shape: tuple[int, ...]
    lengths: tuple[int, ...] = ()
    inputs: tuple[str, ...] = ()
    outputs: tuple[WorldTensor, ...] = ()
    owner: str = "root"
    all_reduce_bytes: int = 0

    @property
    def cost_key(self):
        return self.kernel, self.dtype, self.shape, self.lengths


def vision_layout(config, tp=1):
    """BF16 resident parameter bytes per rank for the native visual TP layout."""
    h, intermediate, layers = (config[k] for k in ("hidden_size", "intermediate_size", "depth"))
    merge, out, heads = config["spatial_merge_size"] ** 2, config["out_hidden_size"], config["num_heads"]
    width = h * merge
    if type(tp) is not int or tp < 1 or any(n % tp for n in (h, intermediate, width, heads)):
        raise ValueError("Visual TP must divide heads, hidden and intermediate dimensions")
    if config["hidden_act"] not in ("gelu_pytorch_tanh", "gelu"):
        raise ValueError("Qwen3-VL vision uses GELU MLPs")
    deepstack = config["deepstack_visual_indexes"]
    if len(set(deepstack)) != len(deepstack) or any(type(i) is not int or not 0 <= i < layers for i in deepstack):
        raise ValueError("DeepStack indexes must name distinct visual layers")
    patch_width = config["in_channels"] * config["temporal_patch_size"] * config["patch_size"] ** 2
    patch_params = patch_width * h + h
    block_params = (4 * h * h + 2 * h * intermediate + 3 * h + intermediate) // tp + 6 * h
    merger_params = (width * width + width * out + width) // tp + out + 2 * h
    deep_params = (width * width + width * out + width) // tp + out + 2 * width
    parameters = patch_params + config["num_position_embeddings"] * h + layers * block_params + merger_params
    parameters += len(deepstack) * deep_params
    # Rotary frequencies are FP32 metadata; parameters and activations are BF16.
    buffer_bytes = (h // heads // 4) * 4
    return dict(config=dict(config), parameter_bytes=parameters * 2, buffer_bytes=buffer_bytes,
                static_bytes=parameters * 2 + buffer_bytes, tensor_parallel_size=tp)


class _VisionGraph:
    def __init__(self, config, grids, tp):
        self.config, self.grids, self.tp = config, grids, tp
        self.tokens = sum(math.prod(grid) for grid in grids)
        self.h = config["hidden_size"]
        self.ops = []

    def emit(self, name, kernel, shape, inputs, outputs, *, dtype="bf16", owner="root", lengths=(), reduction=0):
        tensors = tuple(WorldTensor("vision/" + label, tuple(dimensions), kind)
                        for label, dimensions, kind in outputs)
        self.ops.append(VisionOperator("vision/" + name, kernel, dtype, tuple(shape), tuple(lengths),
                                       tuple(t.name for t in inputs), tensors, owner, reduction))
        return tensors[0] if len(tensors) == 1 else tensors

    def one(self, name, kernel, shape, inputs, output_shape, *, dtype="bf16", owner="root", lengths=(), reduction=0):
        return self.emit(name, kernel, shape, inputs, ((name, output_shape, dtype),), dtype=dtype,
                         owner=owner, lengths=lengths, reduction=reduction)

    def norm(self, name, x, owner, shape=None):
        shape = shape or x.shape
        return self.one(name, "torch/layer_norm", (math.prod(shape[:-1]), shape[-1]),
                        (x,), shape, owner=owner)

    def linear(self, name, x, width, owner, *, reduction=False):
        output_shape = (*x.shape[:-1], width)
        if reduction and self.tp > 1:
            partial = self.one(name, "gemm_nt", (math.prod(x.shape[:-1]), width, x.shape[-1]),
                               (x,), output_shape, owner=owner, reduction=2 * math.prod(output_shape))
            # Native row-parallel linear adds its replicated bias only after
            # the caller has executed this partial output's AllReduce.
            return self.one(name + "/bias", "torch/bias_add", (math.prod(output_shape[:-1]), width),
                            (partial,), output_shape, owner=owner)
        return self.one(name, "gemm_nt_bias", (math.prod(x.shape[:-1]), width, x.shape[-1]),
                        (x,), output_shape, owner=owner)

    def add(self, name, x, y, owner):
        return self.one(name, "torch/add", x.shape, (x, y), x.shape, owner=owner)

    def merger(self, name, x, *, postshuffle):
        width = self.h * self.config["spatial_merge_size"] ** 2
        merged = self.tokens // self.config["spatial_merge_size"] ** 2
        # These are contiguous views, not copies or additional device kernels.
        x = self.norm(name + "/norm", x, "root", (merged, width) if postshuffle else None)
        x = self.one(name + "/fc1", "gemm_nt_bias", (merged, width // self.tp, width),
                     (x,), (merged, width // self.tp))
        x = self.one(name + "/gelu", "torch/gelu", x.shape, (x,), x.shape)
        return self.linear(name + "/fc2", x, self.config["out_hidden_size"], "root", reduction=True)

    def build(self):
        c, tokens, h, tp = self.config, self.tokens, self.h, self.tp
        patch_width = c["in_channels"] * c["temporal_patch_size"] * c["patch_size"] ** 2
        pixels = WorldTensor("vision/pixels", (tokens, patch_width), "bf16")
        grids = WorldTensor("vision/grid_thw", (len(self.grids), 3), "int64")
        self.inputs = (pixels, grids)
        hidden = self.one("patch", "torch/conv3d",
            (tokens, c["in_channels"], c["temporal_patch_size"], c["patch_size"], c["patch_size"], h),
            (pixels,), (tokens, h))
        indices, weights, positions = self.emit("position/indices", "torch/position_indices",
            (tokens, len(self.grids), c["spatial_merge_size"]), (grids,),
            (("position/indices", (4, tokens), "int64"),
             ("position/weights", (4, tokens), "bf16"),
             ("position/rotary_ids", (tokens, 2), "int64")), dtype="int64")
        lookup = self.one("position/embedding", "torch/embedding", (4 * tokens, c["num_position_embeddings"], h),
                          (indices,), (4, tokens, h), owner="model.visual.pos_embed")
        weighted = self.one("position/multiply", "torch/multiply", (4, tokens, h),
                            (lookup, weights), (4, tokens, h))
        position = self.one("position/sum", "torch/sum", (4, tokens, h),
                            (weighted,), (tokens, h))
        hidden = self.add("position/add", hidden, position, "root")
        dim, heads = h // c["num_heads"], c["num_heads"] // tp
        frequencies = self.one("rotary/frequencies", "torch/rotary_frequencies", (tokens, 2, dim // 4),
                               (positions,), (tokens, dim // 2), dtype="fp32")
        doubled = self.one("rotary/concat", "torch/concat", (2 * frequencies.nbytes,),
                           (frequencies,), (tokens, dim), dtype="fp32")
        cos = self.one("rotary/cos", "torch/cos", doubled.shape, (doubled,), doubled.shape, dtype="fp32")
        sin = self.one("rotary/sin", "torch/sin", doubled.shape, (doubled,), doubled.shape, dtype="fp32")
        lengths = tuple(height * width for frames, height, width in self.grids for _ in range(frames))
        deepstack = []
        for layer in range(c["depth"]):
            name, owner = f"block{layer}", f"model.visual.blocks.{layer}"
            residual = hidden
            normalized = self.norm(name + "/norm1", hidden, owner)
            qkv = self.linear(name + "/qkv", normalized, 3 * h // tp, owner)
            rotated = self.one(name + "/rope", "torch/vision_rope", (tokens, heads, dim),
                               (qkv, cos, sin), (tokens, 2, heads, dim), owner=owner)
            attention = self.one(name + "/attention", "torch/flash_attention_varlen_noncausal",
                                  (tokens, heads, dim), (qkv, rotated), (tokens, h // tp),
                                  owner=owner, lengths=lengths)
            projected = self.linear(name + "/o_proj", attention, h, owner, reduction=True)
            hidden = self.add(name + "/attention_residual", residual, projected, owner)
            normalized = self.norm(name + "/norm2", hidden, owner)
            intermediate = self.linear(name + "/fc1", normalized, c["intermediate_size"] // tp, owner)
            activation = self.one(name + "/gelu", "torch/gelu_tanh" if c["hidden_act"] == "gelu_pytorch_tanh" else "torch/gelu",
                                   intermediate.shape, (intermediate,), intermediate.shape, owner=owner)
            projected = self.linear(name + "/fc2", activation, h, owner, reduction=True)
            hidden = self.add(name + "/mlp_residual", hidden, projected, owner)
            if layer in c["deepstack_visual_indexes"]:
                index = c["deepstack_visual_indexes"].index(layer)
                deepstack.append(self.merger(f"deepstack{index}", hidden, postshuffle=True))
        pooler = self.merger("merger", hidden, postshuffle=False)
        return pooler, tuple(deepstack), hidden


def _workspace(operators, inputs, outputs):
    """Peak live intermediate storage, excluding caller-owned input/output caches."""
    external = {tensor.name for tensor in (*inputs, *outputs)}
    remaining = Counter(name for op in operators for name in op.inputs)
    live, peak = {}, 0
    for op in operators:
        for tensor in op.outputs:
            if tensor.name not in external:
                live[tensor.name] = tensor.nbytes
        peak = max(peak, sum(live.values()))
        for name in op.inputs:
            remaining[name] -= 1
            if not remaining[name]:
                live.pop(name, None)
        for tensor in op.outputs:
            if not remaining[tensor.name]:
                live.pop(tensor.name, None)
    return peak


def vision_graph(config, grid_thw, tp=1):
    """Return operator DAG plus structural liveness/feature budgets, without times."""
    layout = vision_layout(config, tp)
    grids = tuple(tuple(grid) for grid in grid_thw)
    merge = config["spatial_merge_size"]
    if not grids or any(len(grid) != 3 or any(type(n) is not int or n < 1 for n in grid)
                        or grid[1] % merge or grid[2] % merge for grid in grids):
        raise ValueError("Visual grid_thw must be positive and spatially merge-aligned")
    builder = _VisionGraph(config, grids, tp)
    pooler, deepstack, last_hidden = builder.build()
    outputs = (pooler, *deepstack)
    tokens, merged = builder.tokens, builder.tokens // merge ** 2
    return dict(**layout, operators=tuple(builder.ops), input_tensors=builder.inputs,
                output_tensors=outputs, pooler=pooler, deepstack=deepstack, last_hidden=last_hidden,
                input_bytes=sum(t.nbytes for t in builder.inputs), output_bytes=sum(t.nbytes for t in outputs),
                pooler_bytes=pooler.nbytes, deepstack_bytes=sum(t.nbytes for t in deepstack),
                last_hidden_bytes=last_hidden.nbytes, patch_tokens=tokens, merged_tokens=merged,
                workspace_bytes=_workspace(builder.ops, builder.inputs, outputs))


def vision_language_keys(tokens, visual_tokens, hidden_size, levels=3, implementation="transformers"):
    """Primitive language-side copies, scatter, additions and backward masks."""
    if type(tokens) is not int or tokens < 1 or not 0 <= visual_tokens <= tokens or hidden_size < 1 or levels < 0:
        raise ValueError("Visual language fusion requires positive token/hidden sizes and a valid visual subset")
    if implementation not in ("transformers", "megatron", "vllm"):
        raise ValueError("Visual language implementation must be transformers, megatron or vllm")
    copy = ("torch/copy", "bf16", (tokens, hidden_size), ())
    zero = ("torch/zero", "bf16", (tokens, hidden_size), ())
    scatter = ("torch/masked_scatter", "bf16", (tokens, visual_tokens + 1, hidden_size), ())
    indexed = ("torch/indexed_add", "bf16", (tokens, visual_tokens + 1, hidden_size), ())
    masked = ("torch/masked_zero", "bf16", (tokens, visual_tokens + 1, hidden_size), ())
    if implementation == "vllm":
        prepare = (scatter,) + (zero, scatter) * levels
        addition = (("torch/add", "bf16", (tokens, hidden_size), ()),)
        clear = (zero,) * levels
    else:
        prepare = (scatter,) if visual_tokens else (copy,) * (levels + 1)
        addition = (copy, indexed)
        if implementation == "megatron":
            addition = (copy, *addition, copy)
        clear = ()
    return dict(prepare=prepare, deepstack_add=addition, clear=clear,
                backward_mask=(copy, masked), deepstack_backward=(copy, masked))


def vision_operator_work(key):
    """Work for visual-local kernels only; other families use shared estimators."""
    kernel, dtype, shape, lengths = key
    if kernel not in VISION_KERNELS or dtype not in ("bf16", "fp32", "int64") or not shape or any(n < 1 for n in shape):
        raise KeyError(key)
    size = {"bf16": 2, "fp32": 4, "int64": 8}[dtype]
    tensor = "bf16_tensor" if dtype == "bf16" else "fp32"
    scalar, count = "fp32", math.prod(shape)
    if kernel == "torch/conv3d":
        tokens, cin, kt, kh, kw, cout = shape
        k = cin * kt * kh * kw
        return OperatorWork(2 * tokens * k * cout + tokens * cout,
                            size * (tokens * k + k * cout + cout + tokens * cout), tensor, tuple(shape))
    if kernel == "torch/layer_norm":
        rows, width = shape
        return OperatorWork(8 * rows * width, size * (2 * rows * width + 2 * width) + 8 * rows, scalar, tuple(shape))
    if kernel == "torch/bias_add":
        rows, width = shape
        return OperatorWork(rows * width, size * width * (2 * rows + 1), scalar, tuple(shape))
    if kernel == "torch/flash_attention_varlen_noncausal":
        tokens, heads, dim = shape
        if not lengths or sum(lengths) != tokens or any(n < 1 for n in lengths):
            raise KeyError("Noncausal attention needs the actual packed frame lengths")
        pairs = sum(n * n for n in lengths)
        return OperatorWork(4 * pairs * heads * dim, 4 * size * tokens * heads * dim + 4 * tokens * heads,
                            "bf16_tensor_mma_sync" if dtype == "bf16" else scalar,
                            (tokens, heads, dim, pairs, max(lengths), len(lengths)))
    if lengths:
        raise KeyError(key)
    if kernel == "torch/position_indices":
        tokens, grids, merge = shape
        return OperatorWork(24 * tokens, 3 * 8 * grids + tokens * (6 * 8 + 4 * 2), scalar, tuple(shape))
    if kernel == "torch/rotary_frequencies":
        tokens, axes, width = shape
        return OperatorWork(tokens * axes * width, 8 * tokens * axes + 4 * width * (1 + tokens * axes), scalar, tuple(shape))
    if kernel == "torch/vision_rope":
        tokens, heads, dim = shape
        return OperatorWork(6 * tokens * heads * dim,
                            tokens * dim * (4 * size * heads + 8), scalar, tuple(shape))
    if kernel in ("torch/masked_scatter", "torch/indexed_add", "torch/masked_zero"):
        tokens, encoded_visual, hidden = shape
        visual = encoded_visual - 1
        if visual > tokens:
            raise KeyError("Visual subset cannot exceed the language batch")
        if kernel == "torch/masked_scatter":
            arithmetic, memory = 0, size * hidden * (2 * tokens + visual) + tokens
        elif kernel == "torch/indexed_add":
            arithmetic, memory = visual * hidden, 3 * size * visual * hidden + 8 * visual
        else:
            # masked_fill_ evaluates the expanded mask over the whole output,
            # including positions where no visual feature is written.
            arithmetic, memory = 0, size * visual * hidden + tokens * hidden
        return OperatorWork(arithmetic, max(1, memory), scalar, tuple(shape))
    if kernel == "torch/sum":
        rows, tokens, width = shape
        return OperatorWork((rows - 1) * tokens * width, size * (rows + 1) * tokens * width, scalar, tuple(shape))
    arithmetic, traffic = {"torch/multiply": (1, 3), "torch/cos": (8, 2), "torch/sin": (8, 2),
                           "torch/gelu": (10, 2), "torch/gelu_tanh": (12, 2), "torch/copy": (0, 2)}[kernel]
    return OperatorWork(arithmetic * count, traffic * size * count, scalar, tuple(shape))
