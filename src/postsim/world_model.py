"""Operator expansion for the selected action-conditioned iVideoGPT inference.

The task owns both checkpoint architectures.  No model/phase latency is read
here: every codec operation has a shape key, tensor inputs and tensor outputs.
Llama prefill/decode is intentionally left to the serving backend.
"""
from dataclasses import dataclass, replace
import math

from .operator_work import OperatorWork, operator_work


ENCODE_INPUT = "encode/context_pixels"
ENCODE_OUTPUT = "encode/context_token_ids"
DECODE_CONTEXT_INPUT = "decode/context_token_ids"
DECODE_FUTURE_INPUT = "decode/future_token_ids"
DECODE_OUTPUT = "decode/decoded_pixels"
_SIZES = {"bf16": 2, "fp32": 4, "int64": 8}


@dataclass(frozen=True)
class WorldTensor:
    name: str
    shape: tuple[int, ...]
    dtype: str

    @property
    def nbytes(self):
        return math.prod(self.shape) * _SIZES[self.dtype]


@dataclass(frozen=True)
class WorldOperator:
    name: str
    kernel: str
    dtype: str
    shape: tuple[int, ...]
    lengths: tuple[int, ...] = ()
    inputs: tuple[str, ...] = ()
    outputs: tuple[WorldTensor, ...] = ()
    parameter_elements: int = 0
    parameter_name: str = ""

    @property
    def cost_key(self):
        return self.kernel, self.dtype, self.shape, self.lengths


def _configs(config):
    if config.get("model_type") != "ivideogpt":
        raise ValueError("World-model operator expansion requires model_type=ivideogpt")
    language, codec = config["transformer_config"], config["tokenizer_config"]
    if (config.get("parameter_dtype") != "float32" or config.get("compute_dtype") != "bfloat16"
            or language["model_type"] != "llama" or codec["_class_name"] != "CompressiveVQModel"
            or codec["context_length"] != 1 or codec["resolution"] != 64
            or codec["max_att_resolution"] != 16 or codec["norm_type"] != "group"
            or codec["act_fn"] != "silu" or codec["mid_block_add_attention"]
            or len(codec["block_out_channels"]) != 3
            or any(kind != "DownEncoderBlock2D" for kind in codec["down_block_types"])
            or any(kind != "UpDecoderBlock2D" for kind in codec["up_block_types"])):
        raise ValueError("The selected iVideoGPT codec uses one 64px context frame, group norm and FP32/BF16 autocast")
    latent = codec["latent_channels"]
    if codec.get("vq_embed_dim") not in (None, latent):
        raise ValueError("The selected codec uses equal latent/codebook widths")
    if language["vocab_size"] != codec["num_vq_embeddings"] + codec["num_dyn_embeddings"] + 2:
        raise ValueError("World-model language vocabulary and video codebooks disagree")
    return language, codec


def language_config(config):
    """Return the task-supplied AR architecture for LLMServingSim."""
    language, _ = _configs(config)
    return dict(language)


class _Codec:
    def __init__(self, config, batch, frames, phase):
        self.language, self.config = _configs(config)
        self.batch, self.frames, self.phase = batch, frames, phase
        self.ops, self.parameters = [], {}

    def param(self, name, shape):
        shape = tuple(shape)
        if name in self.parameters and self.parameters[name] != shape:
            raise ValueError(f"Conflicting codec parameter shape: {name}")
        self.parameters[name] = shape

    def emit(self, name, kernel, shape, inputs, output_shape, dtype="bf16", output_dtype=None,
             *, parameter_elements=0, parameter_name=""):
        name = self.phase + "/" + name
        output = WorldTensor(name, tuple(output_shape), output_dtype or dtype)
        self.ops.append(WorldOperator(name, kernel, dtype, tuple(shape),
                                      inputs=tuple(t.name for t in inputs), outputs=(output,),
                                      parameter_elements=parameter_elements, parameter_name=parameter_name))
        return output

    def unary(self, name, kernel, x, *, shape=None, dtype=None):
        return self.emit(name, "torch/" + kernel, (math.prod(x.shape),), (x,),
                         shape or x.shape, dtype or x.dtype)

    def add(self, name, x, y):
        if x.shape != y.shape:
            raise ValueError(f"Codec residual shape mismatch: {x.shape} and {y.shape}")
        dtype = "fp32" if "fp32" in (x.dtype, y.dtype) else x.dtype
        return self.emit(name, "torch/add", x.shape, (x, y), x.shape, dtype)

    def conv(self, name, x, channels, kernel=3, stride=1, padding=1):
        batch, cin, height, width = x.shape
        hout = (height + 2 * padding - kernel) // stride + 1
        wout = (width + 2 * padding - kernel) // stride + 1
        self.param(name + ".weight", (channels, cin, kernel, kernel))
        self.param(name + ".bias", (channels,))
        return self.emit(name, "torch/conv2d",
                         (batch, cin, height, width, channels, kernel, stride, padding + 1),
                         (x,), (batch, channels, hout, wout),
                         parameter_elements=channels * (cin * kernel * kernel + 1), parameter_name=name)

    def norm(self, name, x):
        channels = x.shape[1]
        self.param(name + ".weight", (channels,))
        self.param(name + ".bias", (channels,))
        return self.emit(name, "torch/group_norm",
                         (x.shape[0], channels, math.prod(x.shape[2:]), self.config["norm_num_groups"]),
                         (x,), x.shape, x.dtype)

    def linear(self, name, x, width, *, bias=True, parameter=None, register=True):
        previous = x.shape[-1]
        owner = name if parameter is None else parameter
        if register:
            self.param(owner + ".weight", (width, previous))
            if bias:
                self.param(owner + ".bias", (width,))
        return self.emit(name, "gemm_nt_bias" if bias else "gemm_nt",
                         (math.prod(x.shape[:-1]), width, previous), (x,), (*x.shape[:-1], width),
                         parameter_elements=width * (previous + int(bias)) if register else 0,
                         parameter_name=owner if register else "")

    def resnet(self, name, x, channels):
        residual = x
        x = self.norm(name + ".norm1", x)
        x = self.unary(name + ".silu1", "silu", x)
        x = self.conv(name + ".conv1", x, channels)
        x = self.norm(name + ".norm2", x)
        x = self.unary(name + ".silu2", "silu", x)
        x = self.conv(name + ".conv2", x, channels)
        if residual.shape[1] != channels:
            residual = self.conv(name + ".conv_shortcut", residual, channels, kernel=1, padding=0)
        return self.add(name + ".residual", x, residual)

    def attention(self, name, x, context=None):
        batch, channels, height, width = x.shape
        tokens, cross = height * width, context is not None
        residual = x
        q = self.norm(name + (".q_norm" if cross else ".group_norm"), x)
        q = self.unary(name + ".q_layout", "reorder", q, shape=(batch, tokens, channels))
        if cross:
            kv = self.norm(name + ".kv_norm", context)
            kv = self.unary(name + ".kv_layout", "reorder", kv, shape=(batch, tokens, channels))
            for label in ("q", "kv"):
                self.param(name + "." + label + "_pos_emb", (tokens, channels))
            q = self.unary(name + ".q_position", "add_position", q, dtype="fp32")
            kv = self.unary(name + ".kv_position", "add_position", kv, dtype="fp32")
        else:
            kv = q
        if cross:
            self.param(name + ".att.in_proj_weight", (3 * channels, channels))
            self.param(name + ".att.in_proj_bias", (3 * channels,))
        q = self.linear(name + ".to_q", q, channels, register=not cross)
        if cross:
            self.ops[-1] = replace(self.ops[-1], parameter_elements=3 * channels * (channels + 1),
                                   parameter_name=name + ".att.in_proj")
        k = self.linear(name + ".to_k", kv, channels, register=not cross)
        v = self.linear(name + ".to_v", kv, channels, register=not cross)
        heads = 4 if cross else 1
        dim = channels // heads
        scores = self.emit(name + ".qk", "torch/bmm", (batch * heads, tokens, tokens, dim),
                           (q, k), (batch, heads, tokens, tokens))
        scores = self.unary(name + ".scale", "scale", scores)
        probabilities = self.emit(name + ".softmax", "torch/softmax",
                                  (batch * heads * tokens, tokens), (scores,), scores.shape)
        attended = self.emit(name + ".pv", "torch/bmm", (batch * heads, tokens, dim, tokens),
                             (probabilities, v), (batch, tokens, channels))
        attended = self.linear(name + ".to_out", attended, channels)
        # PyTorch MHA returns head-averaged weights even though its caller drops
        # them. Its caller cannot use the attention output before that return.
        layout_inputs = (attended,)
        if cross:
            average = self.emit(name + ".weight_average", "torch/attention_average",
                                (batch, heads, tokens, tokens), (probabilities,), (batch, tokens, tokens))
            layout_inputs += (average,)
        attended = self.emit(name + ".output_layout", "torch/reorder", (math.prod(attended.shape),),
                             layout_inputs, residual.shape)
        x = self.add(name + ".residual", residual, attended)
        return self.unary(name + ".silu", "silu", x) if cross else x

    def encoder(self, name, pixels, condition=None):
        widths, count = self.config["block_out_channels"], self.config["layers_per_block"]
        x = self.conv(name + ".conv_in", pixels, widths[0])
        features = [x]
        att_index = 0
        for index, width in enumerate(widths):
            for block in range(count):
                x = self.resnet(f"{name}.down_blocks.{index}.resnets.{block}", x, width)
            if index < len(widths) - 1:
                b, c, h, w = x.shape
                x = self.emit(f"{name}.down_blocks.{index}.pad", "torch/pad",
                              (b, c, h, w, 1), (x,), (b, c, h + 1, w + 1), x.dtype)
                x = self.conv(f"{name}.down_blocks.{index}.downsample", x, width, stride=2, padding=0)
            if condition is not None and x.shape[-1] <= self.config["max_att_resolution"]:
                x = self.attention(f"{name}.cross_att_blocks.{att_index}", x, condition[index + 1])
                att_index += 1
            features.append(x)
        x = self.resnet(name + ".mid_block.resnets.0", x, widths[-1])
        if condition is not None:
            x = self.attention(name + ".mid_block.attentions.0", x)
        x = self.resnet(name + ".mid_block.resnets.1", x, widths[-1])
        features.append(x)
        x = self.norm(name + ".conv_norm_out", x)
        x = self.unary(name + ".conv_act", "silu", x)
        return self.conv(name + ".conv_out", x, self.config["latent_channels"]), features

    def decoder(self, name, latent, condition=None):
        widths, count = list(reversed(self.config["block_out_channels"])), self.config["layers_per_block"]
        x = self.conv(name + ".conv_in", latent, widths[0])
        features = [x]
        x = self.resnet(name + ".mid_block.resnets.0", x, widths[0])
        if condition is not None:
            x = self.attention(name + ".mid_block.attentions.0", x)
        x = self.resnet(name + ".mid_block.resnets.1", x, widths[0])
        features.append(x)
        if condition is not None:
            x = self.attention(name + ".cross_att_blocks.0", x, condition[1])
        for index, width in enumerate(widths):
            for block in range(count + 1):
                x = self.resnet(f"{name}.up_blocks.{index}.resnets.{block}", x, width)
            if index < len(widths) - 1:
                b, c, h, w = x.shape
                x = self.emit(f"{name}.up_blocks.{index}.upsample", "torch/resize",
                              (b, c, h, w, 2), (x,), (b, c, 2 * h, 2 * w), x.dtype)
                x = self.conv(f"{name}.up_blocks.{index}.upsample_conv", x, width)
            features.append(x)
        x = self.norm(name + ".conv_norm_out", x)
        x = self.unary(name + ".conv_act", "silu", x)
        return self.conv(name + ".conv_out", x, self.config["out_channels"]), features

    def embedding(self, name, ids, *, vocabulary, width, parameter):
        self.param(parameter + ".weight", (vocabulary, width))
        return self.emit(name, "torch/embedding", (math.prod(ids.shape), vocabulary, width),
                         (ids,), (*ids.shape, width), "fp32")

    def quantize(self, name, latent, vocabulary):
        b, width, h, w = latent.shape
        rows = b * h * w
        vectors = self.unary(name + ".layout", "reorder", latent, shape=(rows, width))
        norms = self.emit(name + ".vector_norms", "torch/squared_norm", (rows, width),
                          (vectors,), (rows,), vectors.dtype)
        self.param(name + ".embedding.weight", (vocabulary, width))
        code_norms = self.emit(name + ".codebook_norms", "torch/squared_norm", (vocabulary, width),
                               (), (vocabulary,), "fp32")
        products = self.emit(name + ".distance_gemm", "gemm_nt", (rows, vocabulary, width),
                             (vectors,), (rows, vocabulary), parameter_elements=vocabulary * width,
                             parameter_name=name + ".embedding")
        distances = self.emit(name + ".distances", "torch/vq_distance", (rows, vocabulary),
                              (norms, code_norms, products), (rows, vocabulary), "fp32")
        ids = self.emit(name + ".argmin", "torch/argmin", (rows, vocabulary),
                       (distances,), (rows,), "fp32", "int64")
        quant = self.embedding(name + ".embedding", ids, vocabulary=vocabulary, width=width,
                               parameter=name + ".embedding")
        # VectorQuantizer also evaluates its commitment/reconstruction arithmetic
        # in inference; account for it without introducing training/backward work.
        completion = self.emit(name + ".commitment", "torch/vq_commitment", (rows, width),
                               (vectors, quant), (1,), "fp32")
        return ids, completion

    def encode(self):
        c, b, resolution = self.config, self.batch, self.config["resolution"]
        pixels = WorldTensor(ENCODE_INPUT, (b, c["in_channels"], resolution, resolution), "fp32")
        placeholder = self.emit("placeholder_pixels", "torch/zero", pixels.shape, (), pixels.shape, "fp32")
        context, features = self.encoder("encoder", pixels)
        context = self.conv("quant_conv", context, c["latent_channels"], kernel=1, padding=0)
        dynamic, _ = self.encoder("cond_encoder", placeholder, features)
        latent, patch = c["latent_channels"], c["patch_size"]
        dynamic_tokens = (dynamic.shape[-1] // patch) ** 2
        dynamic = self.unary("dynamic_patchify", "reorder", dynamic,
                             shape=(b, dynamic_tokens, latent * patch * patch))
        dynamic = self.linear("quant_linear", dynamic, latent)
        dynamic = self.unary("dynamic_quant_layout", "reorder", dynamic,
                             shape=(b, latent, dynamic_tokens, 1))
        context_ids, context_ready = self.quantize("quantize", context, c["num_vq_embeddings"])
        dynamic_ids, dynamic_ready = self.quantize("dynamics_quantize", dynamic, c["num_dyn_embeddings"])
        return self.emit("context_token_ids", "torch/token_assemble", (b, context.shape[-1] ** 2 + 1),
                         (context_ids, dynamic_ids, context_ready, dynamic_ready),
                         (b, context.shape[-1] ** 2 + 1), "int64")

    def decode(self):
        c, b, f = self.config, self.batch, self.frames
        resolution, latent, patch = c["resolution"] // 4, c["latent_channels"], c["patch_size"]
        context_ids = WorldTensor(DECODE_CONTEXT_INPUT, (b, resolution * resolution), "int64")
        future_ids = WorldTensor(DECODE_FUTURE_INPUT, (b, f, (resolution // patch) ** 2), "int64")
        context = self.embedding("context_embedding", context_ids, vocabulary=c["num_vq_embeddings"],
                                 width=latent, parameter="quantize.embedding")
        context = self.unary("context_layout", "reorder", context, shape=(b, latent, resolution, resolution))
        context = self.conv("post_quant_conv", context, latent, kernel=1, padding=0)
        future = self.embedding("future_embedding", future_ids, vocabulary=c["num_dyn_embeddings"],
                                width=latent, parameter="dynamics_quantize.embedding")
        future = self.linear("post_quant_linear", future, latent * patch * patch)
        future = self.unary("future_depatchify", "reorder", future,
                            shape=(b * f, latent, resolution, resolution))
        context_pixels, features = self.decoder("decoder", context)
        repeated = []
        for index, feature in enumerate(features):
            repeated.append(self.emit(f"repeat_condition.{index}", "torch/repeat", (*feature.shape, f),
                                       (feature,), (b * f, *feature.shape[1:]), feature.dtype))
        future_pixels, _ = self.decoder("cond_decoder", future, repeated)
        output = self.emit("concatenated_pixels", "torch/concat", (context_pixels.nbytes + future_pixels.nbytes,),
                           (context_pixels, future_pixels), (b, f + 1, c["out_channels"], c["resolution"], c["resolution"]))
        return self.unary("decoded_pixels", "clamp", output)


def codec_operators(config, batch, predicted_frames, phase):
    """Expand codec inference, with all named tensors carrying actual shapes.

    Encode inputs/outputs and decode inputs/outputs are the constants above.
    Intermediate tensors may be freed after their last consumer.  Decoder
    output includes context storage even when only future frames are consumed.
    """
    if type(batch) is not int or batch < 1 or type(predicted_frames) is not int or predicted_frames < 1:
        raise ValueError("Codec batch and prediction horizon must be positive integers")
    if phase not in ("encode", "decode"):
        raise ValueError("Codec phase must be encode or decode")
    _validate_horizon(config, predicted_frames)
    builder = _Codec(config, batch, predicted_frames, phase)
    getattr(builder, phase)()
    return tuple(builder.ops)


def _validate_horizon(config, predicted_frames):
    language, codec = _configs(config)
    context = (codec["resolution"] // 4) ** 2 + 1
    tokens = (codec["resolution"] // 4 // codec["patch_size"]) ** 2
    if context + (tokens + 1) * (predicted_frames - 1) + tokens > language["max_position_embeddings"]:
        raise ValueError("World-model prediction horizon exceeds the checkpoint position window")


def world_layout(config):
    """Structural resident bytes and AR metadata; never a measured model cost."""
    language, codec = _configs(config)
    builders = [_Codec(config, 1, 1, phase) for phase in ("encode", "decode")]
    for builder in builders:
        getattr(builder, builder.phase)()
    parameters = {name: shape for builder in builders for name, shape in builder.parameters.items()}
    codec_count = sum(math.prod(shape) for shape in parameters.values())
    hidden, layers, intermediate = (language[k] for k in ("hidden_size", "num_hidden_layers", "intermediate_size"))
    qheads, kvheads = language["num_attention_heads"], language.get("num_key_value_heads", language["num_attention_heads"])
    dim, vocab = language.get("head_dim", hidden // qheads), language["vocab_size"]
    action_dimensions = config["action_dimensions"]
    language_count = vocab * hidden * (1 if language.get("tie_word_embeddings") else 2)
    language_count += layers * (2 * hidden * qheads * dim + 2 * hidden * kvheads * dim
                               + 3 * hidden * intermediate + 2 * hidden) + hidden
    action_count = (action_dimensions + 1) * hidden
    parameter_bytes = 4 * (codec_count + language_count + action_count)
    positions = language["max_position_embeddings"]
    # Transformers 4.38 reference: bool causal mask plus FP32 per-layer rotary
    # frequencies/cos/sin. Dynamic KV is separately owned by serving execution.
    buffer_bytes = positions * positions + layers * 4 * (dim // 2 + 2 * positions * dim)
    codec_tensor_count = len(parameters)
    language_tensor_count = layers * 9 + (2 if not language.get("tie_word_embeddings") else 1) + 1 + 2
    return dict(static_bytes=parameter_bytes + buffer_bytes, parameter_bytes=parameter_bytes,
                buffer_bytes=buffer_bytes, codec_parameter_bytes=codec_count * 4,
                language_parameter_bytes=(language_count + action_count) * 4,
                parameter_tensor_count=codec_tensor_count + language_tensor_count,
                codec_parameter_tensor_count=codec_tensor_count,
                language_parameter_tensor_count=language_tensor_count,
                codec_buffer_bytes=0, language_buffer_bytes=buffer_bytes,
                context_tokens=(codec["resolution"] // 4) ** 2 + 1,
                frame_tokens=(codec["resolution"] // 4 // codec["patch_size"]) ** 2,
                resolution=codec["resolution"], action_dimensions=action_dimensions,
                language_config=dict(language), parameter_dtype="fp32", compute_dtype="bf16",
                cross_frame_kv_cache=False)


def world_operator_work(key):
    """Arithmetic/traffic descriptors for individual video-codec kernels."""
    kernel, dtype, shape, lengths = key
    if not kernel.startswith("torch/"):
        return operator_work(key)
    if dtype not in _SIZES or not shape or any(type(n) is not int or n < 1 for n in shape) or lengths:
        raise KeyError(f"Invalid world-model operator key: {key}")
    operation, size = kernel.split("/", 1)[1], _SIZES[dtype]
    count = math.prod(shape)
    path = "bf16_tensor" if dtype == "bf16" else "fp32"
    scalar = "fp32"
    if operation == "conv2d":
        b, cin, h, w, cout, k, stride, encoded_pad = shape
        oh, ow = (h + 2 * (encoded_pad - 1) - k) // stride + 1, (w + 2 * (encoded_pad - 1) - k) // stride + 1
        outputs, weights = b * oh * ow * cout, cout * cin * k * k
        return OperatorWork(2 * outputs * cin * k * k + outputs,
                            size * (b * cin * h * w + weights + cout + outputs), path, tuple(shape))
    if operation == "group_norm":
        b, channels, spatial, groups = shape
        elements = b * channels * spatial
        return OperatorWork(8 * elements, size * (2 * elements + 2 * channels) + 8 * b * groups, scalar, tuple(shape))
    if operation == "bmm":
        b, m, n, k = shape
        return OperatorWork(2 * b * m * n * k, size * b * (m * k + k * n + m * n), path, tuple(shape))
    if operation == "topk":
        rows, vocabulary, selected = shape
        if selected > vocabulary:
            raise KeyError("Top-k cannot select more entries than the vocabulary")
        return OperatorWork(rows * vocabulary * math.log2(selected + 1),
                            rows * (3 * size * vocabulary + (size + 8) * selected), scalar, tuple(shape))
    if operation == "multinomial":
        rows, vocabulary = shape
        return OperatorWork(5 * rows * vocabulary, rows * (4 * size * vocabulary + 8), scalar, tuple(shape))
    if operation in ("softmax", "argmin", "squared_norm", "vq_distance", "vq_commitment"):
        rows, width = shape
        arithmetic, traffic = {"softmax": (5, 3), "argmin": (1, 1), "squared_norm": (2, 2),
                               "vq_distance": (3, 4), "vq_commitment": (9, 6)}[operation]
        extra = 8 * rows if operation == "argmin" else size * rows
        return OperatorWork(arithmetic * rows * width, traffic * size * rows * width + extra, scalar, tuple(shape))
    if operation == "embedding":
        rows, _, width = shape
        return OperatorWork(0, 8 * rows + 2 * size * rows * width, scalar, tuple(shape))
    if operation == "attention_average":
        b, heads, q, k = shape
        return OperatorWork(b * heads * q * k, size * b * q * k * (heads + 1), scalar, tuple(shape))
    if operation == "pad":
        b, c, h, w, border = shape
        return OperatorWork(0, size * b * c * (h * w + (h + border) * (w + border)), scalar, tuple(shape))
    if operation == "resize":
        b, c, h, w, factor = shape
        return OperatorWork(0, size * b * c * h * w * (1 + factor * factor), scalar, tuple(shape))
    if operation == "repeat":
        *source, copies = shape
        elements = math.prod(source)
        return OperatorWork(0, size * elements * (1 + copies), scalar, tuple(shape))
    if operation == "concat":
        # Its key is an explicit byte count because source views may differ in
        # rank/shape while sharing the same contiguous destination allocation.
        return OperatorWork(0, 2 * shape[0], scalar, tuple(shape))
    if operation in ("zero", "token_assemble", "reorder", "silu", "add", "add_position", "scale", "clamp"):
        arithmetic, traffic = {"zero": (0, 1), "token_assemble": (1, 2), "reorder": (0, 2),
                               "silu": (5, 2), "add": (1, 3), "add_position": (1, 3),
                               "scale": (1, 2), "clamp": (2, 2)}[operation]
        return OperatorWork(arithmetic * count, traffic * size * count, scalar, tuple(shape))
    raise KeyError(f"Unknown world-model operator: {key}")
