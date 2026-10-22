"""GPU work for the selected eager Qwen3/FSDP2 path; no model checkpoint load."""
import math


KERNELS = (
    "embedding", "embedding_backward", "rms_norm", "rms_norm_backward", "rotary_embedding",
    "rope", "rope_backward", "add", "silu", "silu_backward", "multiply", "multiply_backward",
    "temperature_scale", "flash_cross_entropy", "flash_cross_entropy_backward", "entropy_from_logits",
    "log_softmax_gather", "log_softmax_gather_backward", "grpo_policy_loss", "grpo_policy_loss_backward",
    "grpo_kl_loss", "grpo_kl_loss_backward", "fsdp_param_cast", "fsdp_reduce_pack",
    "gradient_cast_bf16_fp32", "gradient_accumulate", "gradient_accumulate_bf16_fp32",
    "grad_norm", "grad_clip", "init_optimizer_moments", "adamw", "host_to_device_fp32_bf16",
    "weight_bucket_pack_fp32", "vllm_ipc_load_fp32_bf16", "gpu_cast_fp32_bf16",
)


def kernel(torch, key, source, max_bytes):
    name, dtype, shape, _ = key
    dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    element = 2 if dtype == "bf16" else 4

    def budget(size):
        if size > max_bytes:
            raise ValueError(f"{name} needs approximately {size} bytes, above --max-bytes")

    def tensor(dims, *, grad=False, kind=dt):
        return torch.ones(dims, device="cuda", dtype=kind, requires_grad=grad)

    def backward(output, inputs):
        gradient = torch.ones_like(output)
        return lambda: torch.autograd.grad(output, inputs, gradient, retain_graph=True)

    if name in ("embedding", "embedding_backward"):
        tokens, vocab, hidden = shape
        budget((vocab * hidden + tokens * hidden) * element * (2 if name.endswith("backward") else 1))
        weight = tensor((vocab, hidden), grad=name.endswith("backward"))
        ids = torch.arange(tokens, device="cuda", dtype=torch.long) % vocab
        call = lambda: torch.nn.functional.embedding(ids, weight)
        return backward(call(), (weight,)) if name.endswith("backward") else call
    if name.startswith("rms_norm"):
        rows, width = shape
        budget(rows * width * 24)
        x, weight = tensor(shape, grad=name.endswith("backward")), tensor((width,), grad=name.endswith("backward"))
        def call():
            fp = x.float()
            return weight * (fp * torch.rsqrt(fp.square().mean(-1, keepdim=True) + 1e-6)).to(dt)
        return backward(call(), (x, weight)) if name.endswith("backward") else call
    if name == "rotary_embedding":
        tokens, dim = shape
        budget(tokens * dim * 16)
        inv = 1.0 / (1000000 ** (torch.arange(0, dim, 2, device="cuda", dtype=torch.float32) / dim))
        positions = torch.arange(tokens, device="cuda", dtype=torch.float32)
        def call():
            frequencies = torch.outer(positions, inv)
            angles = torch.cat((frequencies, frequencies), -1)
            return angles.cos().to(dt), angles.sin().to(dt)
        return call
    if name in ("rope", "rope_backward"):
        tokens, heads, kv, dim = shape
        budget(tokens * (heads + kv) * dim * element * 8)
        q, k = (tensor((tokens, n, dim), grad=name.endswith("backward")) for n in (heads, kv))
        cos, sin = tensor((tokens, 1, dim)), tensor((tokens, 1, dim))
        def rotate(x):
            return torch.cat((-x[..., dim//2:], x[..., :dim//2]), -1)
        def call():
            return q * cos + rotate(q) * sin, k * cos + rotate(k) * sin
        if name.endswith("backward"):
            outputs = call()
            gradients = tuple(torch.ones_like(x) for x in outputs)
            return lambda: torch.autograd.grad(outputs, (q, k), gradients, retain_graph=True)
        return call
    if name in ("add", "multiply", "multiply_backward", "silu", "silu_backward", "temperature_scale"):
        budget(math.prod(shape) * element * 8)
        needs_grad = name.endswith("backward")
        x, y = tensor(shape, grad=needs_grad), tensor(shape, grad=needs_grad)
        if name.startswith("silu"):
            call, inputs = lambda: torch.nn.functional.silu(x), (x,)
        elif name.startswith("multiply"):
            call, inputs = lambda: x * y, (x, y)
        elif name == "temperature_scale":
            temperature = tensor((shape[0], 1), kind=torch.float32) * 0.7
            call, inputs = lambda: x / temperature.clamp(min=1e-8).to(dt), ()
        else:
            call, inputs = lambda: x + y, ()
        return backward(call(), inputs) if needs_grad else call
    if name in ("flash_cross_entropy", "flash_cross_entropy_backward", "log_softmax_gather",
                "log_softmax_gather_backward", "entropy_from_logits"):
        rows, vocab = shape
        budget(rows * vocab * element * 6)
        x = tensor(shape, grad=name.endswith("backward"))
        labels = torch.zeros(rows, device="cuda", dtype=torch.long)
        if name.startswith("flash_cross_entropy"):
            from flash_attn.ops.triton.cross_entropy import cross_entropy_loss
            call = lambda: -cross_entropy_loss(x, labels, inplace_backward=True)[0]
        elif name.startswith("log_softmax"):
            call = lambda: x.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1)
        else:
            call = lambda: x.logsumexp(-1) - (x.softmax(-1) * x).sum(-1)
        return backward(call(), (x,)) if name.endswith("backward") else call
    if name.startswith("grpo_"):
        budget(shape[0] * 4 * 32)
        x = tensor(shape, grad=name.endswith("backward"))
        old, advantage, reference = (tensor(shape) for _ in range(3))
        def call():
            delta = (x - old).clamp(-20, 20)
            ratio = delta.exp()
            loss = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(0.8, 1.2))
            loss = torch.where(advantage < 0, torch.minimum(-advantage * 3, loss), loss).mean()
            if name.startswith("grpo_kl_"):
                log_ratio = reference - x
                loss = loss + 0.001 * (log_ratio.exp() - log_ratio - 1).mean()
            return loss
        return backward(call(), (x,)) if name.endswith("backward") else call
    if name == "fsdp_param_cast":
        count = shape[0]
        budget(count * 8)
        unit = next(u for u in source["model"]["units"] if u["shard_numel"] == count
                    and (len(shape) == 1 or u["parameters"] == shape[1]))
        shapes = [tuple(t["shard_shape"]) for t in unit["tensors"]]
        inputs = [tensor(s, kind=torch.float32).view(-1) for s in shapes]
        output = tensor((count,), kind=torch.bfloat16)
        splits = torch.split(output, [math.prod(s) for s in shapes])
        return lambda: torch._foreach_copy_(splits, inputs)
    if name == "gpu_cast_fp32_bf16":
        count, parameters = shape
        budget(count * 6)
        unit = next(u for u in source["model"]["units"]
                    if u["shard_numel"] == count and u["parameters"] == parameters)
        shapes = [tuple(t["shard_shape"]) for t in unit["tensors"]]
        inputs = [tensor(s, kind=torch.float32) for s in shapes]
        targets = [tensor(s, kind=torch.bfloat16) for s in shapes]
        def call():
            # CPUOffloadPolicy invokes _to_dtype separately for each parameter;
            # this probe isolates those device copies from the preceding H2D.
            for target, value in zip(targets, inputs):
                target.copy_(value)
        return call
    if name == "gradient_accumulate":
        count = shape[0]
        budget(count * 8)
        unit = next(u for u in source["model"]["units"] if u["shard_numel"] == count
                    and (len(shape) == 1 or u["parameters"] == shape[1]))
        shapes = [tuple(t["shard_shape"]) for t in unit["tensors"]]
        sizes = [math.prod(s) for s in shapes]
        # Native FSDP accumulates each parameter view of the flat RS output.
        incoming = torch.split(tensor((count,), kind=torch.float32), sizes)
        existing = torch.split(tensor((count,), kind=torch.float32), sizes)
        pairs = [(dst.view(s), src.view(s)) for dst, src, s in zip(existing, incoming, shapes)]
        def call():
            for dst, src in pairs:
                dst.add_(src)
        return call
    if name in ("gradient_cast_bf16_fp32",
                "gradient_accumulate_bf16_fp32", "weight_bucket_pack_fp32", "vllm_ipc_load_fp32_bf16"):
        count = shape[0]
        src_dtype = torch.bfloat16 if name.startswith("gradient_") else torch.float32
        dst_dtype = torch.bfloat16 if name == "vllm_ipc_load_fp32_bf16" else torch.float32
        budget(count * 8)
        x, y = tensor((count,), kind=src_dtype), tensor((count,), kind=dst_dtype)
        return (lambda: y.add_(x)) if "accumulate" in name else (lambda: y.copy_(x))
    if name == "host_to_device_fp32_bf16":
        count = shape[0]
        budget(count * 6)
        unit = next(u for u in source["model"]["units"] if u["shard_numel"] == count)
        shapes = [tuple(t["shard_shape"]) for t in unit["tensors"]]
        host = [torch.ones(s, dtype=torch.float32, pin_memory=True) for s in shapes]
        staging = [tensor(s, kind=torch.float32) for s in shapes]
        target = [tensor(s, kind=torch.bfloat16) for s in shapes]
        def call():
            # CPUOffloadPolicy stages and casts each parameter before all-gather.
            for cpu, gpu, bf16 in zip(host, staging, target):
                gpu.copy_(cpu, non_blocking=True)
                bf16.copy_(gpu)
        return call

    # Use actual parameter partitions for foreach/chunk_cat. Tensor dimensions
    # are retained even when two wrap units happen to have the same total size.
    units = source["model"]["units"]
    if name == "fsdp_reduce_pack":
        count, parameters, ranks = shape
        group = next(u for u in units if u["numel"] == count and u["parameters"] == parameters)
        budget(count * (element + 4))
        inputs = [tensor(tuple(t["shape"])) for t in group["tensors"]]
        output = torch.empty((ranks, count // ranks), device="cuda", dtype=torch.float32)
        from torch.distributed.fsdp._fully_shard._fsdp_collectives import foreach_reduce_scatter_copy_in
        return lambda: foreach_reduce_scatter_copy_in(inputs, output, ranks)
    if name in ("grad_norm", "grad_clip", "init_optimizer_moments", "adamw"):
        count, parameters = shape[:2]
        shapes = [tuple(t["shard_shape"]) for u in units for t in u["tensors"]]
        if sum(math.prod(s) for s in shapes) != count or len(shapes) != parameters:
            raise ValueError("Optimizer costs require the actual source parameter layout")
        budget(count * (20 if name == "adamw" else 8))
        values = [tensor(s, kind=torch.float32) for s in shapes]
        if name == "grad_norm":
            return lambda: torch.linalg.vector_norm(torch.stack(torch._foreach_norm(values, 2)), 2)
        if name == "grad_clip":
            factor = tensor((), kind=torch.float32) * 0.5
            return lambda: torch._foreach_mul_(values, factor)
        if name == "init_optimizer_moments":
            second = [torch.empty_like(x) for x in values]
            return lambda: (torch._foreach_zero_(values), torch._foreach_zero_(second))
        gradients, averages, squares = ([tensor(s, kind=torch.float32) for s in shapes] for _ in range(3))
        steps = [torch.tensor(1.0) for _ in shapes]
        from torch.optim._functional import adamw
        def call():
            with torch.no_grad():
                # Functional AdamW preserves the selected non-capturable
                # foreach GPU kernels, excluding Python state bookkeeping.
                adamw(values, gradients, averages, squares, [], steps, foreach=True,
                      capturable=False, amsgrad=False, beta1=0.9, beta2=0.999,
                      lr=1e-6, weight_decay=0.01, eps=1e-8, maximize=False)
        return call
    raise ValueError(f"Unsupported measurement kernel: {name}")
