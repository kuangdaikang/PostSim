"""Compose video operators and native LLMServingSim Llama traces.

The result is an ordinary PostSim operation graph.  Its native executor owns
compute, host submissions and shared copies; no whole-call timing is queried.
"""
from collections import Counter
from dataclasses import replace
import importlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

from .backends.llmservingsim import serving_context
from .contracts import NodeState, Operation
from .errors import CoverageMissing, Unsupported
from .world_model import (DECODE_CONTEXT_INPUT, DECODE_FUTURE_INPUT, DECODE_OUTPUT,
                          ENCODE_INPUT, ENCODE_OUTPUT, WorldOperator, WorldTensor,
                          codec_operators, language_config, world_layout)


class WorldLanguageTrace:
    """Use the pinned serving architecture/trace builder at every AR step."""
    def __init__(self, repository, config, provider, output):
        self.repository, self.provider = Path(repository).resolve(), provider
        self.config = language_config(config)
        self.config['torch_dtype'] = config['compute_dtype']
        self.sampling = config['generation']
        if (not self.sampling['do_sample'] or self.sampling['temperature'] <= 0
                or not 1 <= self.sampling['top_k'] <= self.config['vocab_size']):
            raise Unsupported('The selected world-model generation uses positive-temperature top-k sampling')
        self.model = 'world/ivideogpt'
        self.root = Path(output) / 'models'
        path = self.root / (self.model + '.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.config, indent=2) + '\n')
        self.cache = {}

    def step(self, batch_size, prefix_tokens, decode):
        identity = batch_size, prefix_tokens, decode
        if identity in self.cache:
            return self.cache[identity]
        keys = []

        def cost(layer, config, tp, batch):
            # The outer action model supplies inputs_embeds on each prefill.
            # Sampling has its own top-k/softmax/multinomial operators below.
            if layer == 'sampler' or (layer == 'embedding' and not decode):
                keys.append(None)
                return 0
            # The selected HF checkpoint computes logits for all prefill rows.
            if layer == 'lm_head' and not decode:
                batch = replace(batch, lm_head_len=batch.total_len)
            if layer in ('layernorm', 'final_layernorm'):
                key = 'rms_norm', 'fp32', (batch.total_len, config['hidden_size']), ()
            elif layer == 'embedding':
                key = 'torch/embedding', 'fp32', (batch.total_len, config['vocab_size'], config['hidden_size']), ()
            else:
                key = self.provider.operator_key(layer, config, tp, batch)
            keys.append(key)
            return self.provider._lookup(key, batch)

        with serving_context(self.repository, self.root):
            trace_builder = importlib.import_module('serving.core.trace_generator')
            if self.repository not in Path(trace_builder.__file__).resolve().parents:
                raise Unsupported('World generation must use the pinned LLMServingSim frontend')
            Batch = importlib.import_module('serving.core.request').Batch
            query = 1 if decode else prefix_tokens
            batch = Batch(0, self.model, batch_size * query, batch_size * prefix_tokens,
                [query] * batch_size, [prefix_tokens] * batch_size,
                0 if decode else batch_size, batch_size if decode else 0,
                [] if decode else [query] * batch_size,
                [] if decode else [0] * batch_size,
                [prefix_tokens] * batch_size if decode else [], 0, 0)
            batch.requests = [SimpleNamespace(id=i) for i in range(batch_size)]
            batch.cudagraph_mode = 0
            placement = dict(default=dict(weights='LOCAL', kv_loc='LOCAL', kv_evict_loc='REMOTE'),
                             layer={}, block=[])
            trace = trace_builder.generate_trace(batch, self.provider.costs.hardware, 1, 1, 1, 1,
                max_num_batched_tokens=batch_size * query, max_num_seqs=batch_size,
                placement=placement, block_mode_on=True, fp=16, dtype='bfloat16',
                kv_cache_dtype='bfloat16', inputs_root=str(self.root.parent / 'inputs'), cost_provider=cost)
        if len(trace.rows) != len(keys) or any(len(row) != 11 for row in trace.rows):
            raise Unsupported('World AR requires a checked single-device Llama operator trace')
        result = tuple((row[0], key, int(row[7])) for row, key in zip(trace.rows, keys))
        self.cache[identity] = result
        return result

    def operators(self, layout, batch, frames):
        config = self.config
        h, intermediate, layers, vocab = (config[k] for k in
            ('hidden_size', 'intermediate_size', 'num_hidden_layers', 'vocab_size'))
        heads = config['num_attention_heads']
        kv_heads = config.get('num_key_value_heads', heads)
        dim = config.get('head_dim', h // heads)
        ops = []

        def emit(name, key, inputs, shape, dtype='bf16', *, parameter_elements=0, parameter_name=''):
            output = WorldTensor(name, tuple(shape), dtype)
            ops.append(WorldOperator(name, *key[:3], lengths=key[3], inputs=tuple(inputs), outputs=(output,),
                parameter_elements=parameter_elements, parameter_name=parameter_name))
            return output

        actions = emit('predict/action_projection', ('gemm_nt_bias', 'bf16',
            (batch * frames, h, layout['action_dimensions']), ()), ('actions',), (batch, frames, h),
            parameter_elements=(layout['action_dimensions'] + 1) * h, parameter_name='action_linear')
        embeddings = emit('predict/context_embedding', ('torch/embedding', 'fp32',
            (batch * layout['context_tokens'], vocab, h), ()), (ENCODE_OUTPUT,),
            (batch, layout['context_tokens'], h), 'fp32')
        frame_samples = []
        for frame in range(frames):
            prompt = layout['context_tokens'] + frame * (layout['frame_tokens'] + 1)
            # The boundary addition is in-place; it does not copy the prefix.
            ops.append(WorldOperator(f'predict/frame{frame}/action', 'torch/add_position', 'fp32',
                (batch * h,), inputs=(embeddings.name, actions.name), outputs=(embeddings,)))
            kv = WorldTensor(f'predict/frame{frame}/kv',
                (batch, layers, 2, kv_heads, prompt + layout['frame_tokens'] - 1, dim), 'bf16')
            for step in range(layout['frame_tokens']):
                decode = step > 0
                query = 1 if decode else prompt
                current = frame_samples[-1] if decode else embeddings
                residual = None
                block = -1
                trace = self.step(batch, prompt + step - 1 if decode else prompt, decode)
                for index, (layer, key, size) in enumerate(trace):
                    name = f'predict/frame{frame}/step{step}/{index}_{layer}'
                    if key is None:
                        continue
                    if layer == 'qkv_proj':
                        block += 1
                    inputs = [current.name]
                    extra_outputs = []
                    parameter_elements, owner = 0, ''
                    if layer in ('layernorm', 'final_layernorm'):
                        if residual is None:
                            residual = current
                        else:
                            # This is the same contiguous Torch x+y primitive
                            # as the shared training add, including FP32 inputs.
                            residual = emit(name + '/residual', ('add', 'fp32',
                                (batch * query, h), ()), (current.name, residual.name), (batch * query, h), 'fp32')
                        inputs = [residual.name]
                    if layer == 'attention':
                        inputs.append(kv.name)
                    if layer == 'qkv_proj' and step == 0 and block == 0:
                        extra_outputs.append(kv)
                    if layer in ('qkv_proj', 'o_proj', 'gate_up_proj', 'down_proj', 'lm_head'):
                        parameter_elements = {'qkv_proj': h * (heads + 2 * kv_heads) * dim,
                            'o_proj': h * heads * dim, 'gate_up_proj': 2 * h * intermediate,
                            'down_proj': h * intermediate, 'lm_head': h * vocab}[layer]
                        owner = f'llm.layers.{block}.{layer}' if layer != 'lm_head' else 'llm.lm_head'
                    if layer in ('qkv_proj', 'o_proj', 'gate_up_proj', 'down_proj', 'lm_head'):
                        output_shape = (key[2][0], key[2][1])
                    elif layer == 'embedding':
                        output_shape = (batch, h)
                    elif layer == 'act_fn':
                        output_shape = (batch * query, intermediate)
                    elif layer == 'rotary_emb':
                        output_shape = current.shape
                    else:
                        output_shape = (batch * query, h)
                    dtype = 'fp32' if layer in ('embedding', 'layernorm', 'final_layernorm') else 'bf16'
                    current = WorldTensor(name, output_shape, dtype)
                    ops.append(WorldOperator(name, *key[:3], lengths=key[3], inputs=tuple(inputs),
                        outputs=(current, *extra_outputs), parameter_elements=parameter_elements, parameter_name=owner))
                # Match generation's scalar decisions without executing values.
                logits = emit(f'predict/frame{frame}/step{step}/logits_fp32',
                    ('gradient_cast_bf16_fp32', 'fp32', (math.prod(current.shape),), ()),
                    (current.name,), current.shape, 'fp32')
                fp32 = emit(logits.name + '/last_logits',
                    ('torch/reorder', 'fp32', (batch * vocab,), ()), (logits.name,), (batch, vocab), 'fp32')
                if self.sampling['temperature'] != 1:
                    fp32 = emit(fp32.name + '/temperature', ('torch/scale', 'fp32',
                        (batch * vocab,), ()), (fp32.name,), (batch, vocab), 'fp32')
                selected = emit(fp32.name + '/topk', ('torch/topk', 'fp32',
                    (batch, vocab, self.sampling['top_k']), ()),
                    (fp32.name,), (batch, vocab), 'fp32')
                probabilities = emit(fp32.name + '/softmax', ('torch/softmax', 'fp32', (batch, vocab), ()),
                    (selected.name,), (batch, vocab), 'fp32')
                sampled = emit(fp32.name + '/multinomial', ('torch/multinomial', 'fp32', (batch, vocab), ()),
                    (probabilities.name, kv.name) if step == layout['frame_tokens'] - 1 else (probabilities.name,),
                    (batch, 1), 'int64')
                frame_samples.append(sampled)
            frame_ids = emit(f'predict/frame{frame}/token_ids', ('torch/token_assemble', 'int64',
                (batch, layout['frame_tokens'] + 1), ()),
                tuple(t.name for t in frame_samples[-layout['frame_tokens']:]),
                (batch, layout['frame_tokens'] + 1), 'int64')
            new_embeddings = emit(f'predict/frame{frame}/new_embeddings', ('torch/embedding', 'fp32',
                (batch * (layout['frame_tokens'] + 1), vocab, h), ()), (frame_ids.name,),
                (batch, layout['frame_tokens'] + 1, h), 'fp32')
            embeddings = emit(f'predict/frame{frame}/prefix', ('torch/concat', 'fp32',
                (embeddings.nbytes + new_embeddings.nbytes,), ()), (embeddings.name, new_embeddings.name),
                (batch, prompt + layout['frame_tokens'] + 1, h), 'fp32')
        # Native detokenize slices context IDs without materializing a copy.
        emit(DECODE_CONTEXT_INPUT, ('tensor_view', 'int64', (batch, layout['context_tokens'] - 1), ()),
             (ENCODE_OUTPUT,), (batch, layout['context_tokens'] - 1), 'int64')
        # Packing future IDs after removing per-frame markers materializes a
        # contiguous tensor; each frame's marker assembly was already emitted.
        emit(DECODE_FUTURE_INPUT, ('torch/reorder', 'int64', (batch * frames * layout['frame_tokens'],), ()),
             tuple(t.name for t in frame_samples), (batch, frames, layout['frame_tokens']), 'int64')
        return tuple(ops)


class WorldModelInference:
    def __init__(self, config, *, repository, provider, output, submit_ns):
        self.config, self.layout = config, world_layout(config)
        self.language = WorldLanguageTrace(repository, config, provider, output)
        self.costs, self.submit_ns = provider.costs, submit_ns
        self.lookups, self.templates = {}, {}

    def _operators(self, batch, frames):
        identity = batch, frames
        if identity not in self.templates:
            ops = (*codec_operators(self.config, batch, frames, 'encode'),
                   *self.language.operators(self.layout, batch, frames),
                   *codec_operators(self.config, batch, frames, 'decode'))
            # Autocast caches weights for this call, and casts individual FP32
            # inputs at the operations that actually consume them.
            tensors = {ENCODE_INPUT: WorldTensor(ENCODE_INPUT,
                (batch, 3, self.layout['resolution'], self.layout['resolution']), 'fp32'),
                'actions': WorldTensor('actions', (batch, frames, self.layout['action_dimensions']), 'fp32')}
            expanded, weights = [], {}
            for op in ops:
                inputs = list(op.inputs)
                if op.dtype == 'bf16' and (op.parameter_elements or op.kernel.startswith('gemm_')):
                    for index, source in enumerate(inputs):
                        tensor = tensors[source]
                        if tensor.dtype == 'fp32':
                            cast = WorldTensor(op.name + f'/input_cast{index}', tensor.shape, 'bf16')
                            expanded.append(WorldOperator(cast.name, 'gpu_cast_fp32_bf16', 'fp32',
                                (math.prod(tensor.shape), 1), inputs=(source,), outputs=(cast,)))
                            tensors[cast.name] = cast
                            inputs[index] = cast.name
                if op.parameter_elements:
                    if op.parameter_name not in weights:
                        tensor = WorldTensor('autocast/' + op.parameter_name, (op.parameter_elements,), 'bf16')
                        calls = (3 if op.kernel.endswith('/qkv_proj') else
                                 2 if op.kernel.endswith('/gate_up_proj') or op.kernel in ('gemm_nt_bias', 'torch/conv2d') else 1)
                        expanded.append(WorldOperator(tensor.name, 'gpu_cast_fp32_bf16', 'fp32',
                            (op.parameter_elements, calls), outputs=(tensor,)))
                        tensors[tensor.name] = tensor
                        weights[op.parameter_name] = tensor.name
                    inputs.append(weights[op.parameter_name])
                expanded.append(replace(op, inputs=tuple(inputs)))
                tensors.update((tensor.name, tensor) for tensor in op.outputs)
            self.templates[identity] = tuple(expanded)
        return self.templates[identity]

    def call(self, prefix, rank, batch, frames, *, transfer_path, depends_on=()):
        specs = self._operators(batch, frames)
        context = WorldTensor(ENCODE_INPUT, (batch, 3, self.layout['resolution'], self.layout['resolution']), 'fp32')
        actions = WorldTensor('actions', (batch, frames, self.layout['action_dimensions']), 'fp32')
        tensors = {context.name: context, actions.name: actions}
        last_use = {}
        for index, spec in enumerate(specs):
            for name in spec.inputs:
                last_use[name] = index
            tensors.update((tensor.name, tensor) for tensor in spec.outputs)
        # The reference autocast context spans encode, AR and decode. Its
        # parameter cache survives each weight's last kernel until call exit.
        keep = {DECODE_OUTPUT} | {tensor.name for spec in specs for tensor in spec.outputs
                                  if tensor.name.startswith('autocast/')}
        view = lambda name: prefix + ':' + name
        cpu_input, cpu_output = view('cpu_input'), view('cpu_output')
        input_bytes = context.nbytes + actions.nbytes
        host = prefix + '/submit'
        operations = [Operation(host, 'host', rank, self.submit_ns, depends_on,
            state=NodeState(memory=((cpu_input, 'cpu:0', input_bytes),), completed_bindings=((cpu_input, cpu_input),)))]
        upload = prefix + '/h2d'
        operations.append(Operation(upload, 'transfer', rank, 0, (host,), memory_bytes=input_bytes,
            transfer_path=transfer_path, state=NodeState(
                memory=tuple((view(t.name), f'gpu:{rank}', t.nbytes) for t in (context, actions)),
                write_views=(cpu_input,), released_views=(cpu_input,),
                completed_bindings=tuple((view(t.name), view(t.name)) for t in (context, actions)))))
        existing, tail, host_tail = set(t.name for t in (context, actions)), upload, host
        phases, kinds, work = Counter(), Counter(), Counter()
        weights_view = f'world_weights:r{rank}'
        for index, spec in enumerate(specs):
            name = prefix + '/' + spec.name
            if spec.kernel == 'tensor_view':
                source, = spec.inputs
                output, = spec.outputs
                released = (source,) if last_use[source] == index and source not in keep else ()
                operations.append(Operation(name, 'host', rank, 0, (tail, host_tail),
                    state=NodeState(read_views=() if released else (view(source),),
                        write_views=tuple(view(source) for source in released),
                        completed_aliases=((view(output.name), view(source)),),
                        released_views=tuple(view(source) for source in released))))
                existing.difference_update(released)
                existing.add(output.name)
                tail = host_tail = name
                continue
            key = spec.cost_key
            if key not in self.lookups:
                try:
                    self.lookups[key] = self.costs.lookup(key)
                except KeyError as error:
                    raise CoverageMissing(f'World-model operator is not covered: {key}') from error
            cost = self.lookups[key]
            submission = name + '/submit'
            # These reference entries are explicitly unfused or loop over
            # tensors. Their aggregate GPU cost is still charged only once.
            calls = 1
            if spec.kernel == 'gpu_cast_fp32_bf16':
                calls = spec.shape[1]
            elif spec.kernel == 'rms_norm':
                calls = 8 if spec.dtype == 'bf16' else 6
            operations.append(Operation(submission, 'host', rank, calls * self.submit_ns, (host_tail,)))
            host_tail = submission
            outputs = {t.name: t for t in spec.outputs}
            new = {name: t for name, t in outputs.items() if name not in existing}
            released = {name for name in spec.inputs if last_use[name] == index and name not in keep and name not in outputs}
            written = released | (outputs.keys() & existing)
            retained = {name for name in new if name in keep or last_use.get(name, -1) > index}
            state = NodeState(memory=tuple((view(name), f'gpu:{rank}', t.nbytes) for name, t in new.items()),
                read_views=tuple([weights_view, *(view(name) for name in dict.fromkeys(spec.inputs) if name not in written)]),
                write_views=tuple(view(name) for name in sorted(written)),
                released_views=tuple(view(name) for name in sorted(released)),
                completed_bindings=tuple((view(name), view(name)) for name in new if name in retained))
            operations.append(Operation(name, 'compute', rank, cost['duration_ns'], (tail, submission), state=state))
            existing.difference_update(released)
            existing.update(retained)
            tail = name
            phases[spec.name.split('/', 1)[0]] += cost['duration_ns']
            kinds[cost['kind']] += 1
            description = self.costs.work_estimator(key)
            work['flops'] += description.flops
            work['device_memory_bytes'] += description.memory_bytes
        output = tensors[DECODE_OUTPUT]
        output_bytes = batch * frames * 3 * self.layout['resolution'] ** 2 * 2
        download = prefix + '/d2h'
        operations.append(Operation(download, 'transfer', rank, 0, (tail,), memory_bytes=output_bytes,
            transfer_path=transfer_path, state=NodeState(memory=((cpu_output, 'cpu:0', output_bytes),),
                write_views=tuple(view(name) for name in sorted(existing)),
                released_views=tuple(view(name) for name in sorted(existing)),
                completed_bindings=((cpu_output, cpu_output),))))
        record = dict(batch=batch, predicted_frames=frames, input_bytes=input_bytes, output_bytes=output_bytes,
            output_storage_bytes=output.nbytes, gpu_service_ns=sum(phases.values()),
            host_service_ns=sum(op.duration_ns for op in operations if op.kind == 'host'),
            operator_count=len(specs),
            phase_gpu_service_ns=dict(phases), operator_cost_counts=dict(kinds), **work,
            cost_kind='operator_level', cost_source='Task architecture; native LLMServingSim Llama trace and shared operator database',
            prefill_tokens_per_frame=[self.layout['context_tokens'] + i * (self.layout['frame_tokens'] + 1) for i in range(frames)],
            kv_scope='Fresh per-frame KV; released after each frame generation')
        return tuple(operations), cpu_output, record, download
