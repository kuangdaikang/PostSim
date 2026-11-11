"""Read vLLM's multimodal scheduling budget from real CPU configuration."""
from pathlib import Path


def prepare_vision_budget(task, config, model_directory, *, task_type="generate"):
    if task['model_config'].get('model_type') != 'qwen3_vl':
        return None
    import torch
    from vllm.config import ModelConfig, SchedulerConfig
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.v1.core.encoder_cache_manager import compute_mm_encoder_budget

    rollout = config['actor_rollout_ref']['rollout']
    engine = rollout.get('engine_kwargs', {}).get('vllm', {}) or {}
    processor = task.get('processor', task['model_name'])
    options = {key: engine[key] for key in ('limit_mm_per_prompt', 'mm_processor_kwargs',
        'mm_encoder_tp_mode') if engine.get(key) is not None}
    if rollout.get('limit_images'):
        options['limit_mm_per_prompt'] = {'image': rollout['limit_images']}
    language = task['model_config']['text_config']
    maximum = rollout.get('max_model_len') or language['max_position_embeddings']
    model = ModelConfig(model=processor, tokenizer=processor,
        hf_config_path=str(Path(model_directory).resolve()), dtype='bfloat16',
        max_model_len=maximum, runner='pooling' if task_type == 'classify' else 'generate',
        convert='classify' if task_type == 'classify' else 'none', **options)
    mm = model.get_multimodal_config()
    if mm.mm_encoder_tp_mode != 'weights':
        raise ValueError('Qwen3-VL generation currently models the default visual weights TP')
    # create_processor loads tokenizer metadata as required by the official
    # Qwen3-VL processor; neither model weights nor CUDA are initialized.
    info = MULTIMODAL_REGISTRY.create_processor(model).info
    counts = {kind: mm.get_limit_per_prompt(kind) for kind in info.supported_mm_limits}
    per_item = {kind: value for kind, value in info.get_mm_max_tokens_per_item(maximum, counts).items()
                if counts.get(kind, 0) > 0}
    scheduler = SchedulerConfig(max_model_len=maximum, is_encoder_decoder=model.is_encoder_decoder,
        runner_type=model.runner_type,
        max_num_seqs=rollout['max_num_seqs'], max_num_batched_tokens=rollout['max_num_batched_tokens'],
        enable_chunked_prefill=rollout['enable_chunked_prefill'],
        disable_chunked_mm_input=engine.get('disable_chunked_mm_input', False))
    if scheduler.disable_chunked_mm_input:
        raise ValueError('Qwen3-VL generation currently retains the default chunked multimodal input')
    compute, cache = compute_mm_encoder_budget(scheduler, per_item)
    if torch.cuda.is_initialized():
        raise RuntimeError('Multimodal configuration preparation must not initialize CUDA')
    return {'compute_tokens': compute, 'cache_tokens': cache,
            'max_tokens_per_item': per_item, 'limit_per_prompt': counts,
            'max_model_len': maximum, 'processor': processor,
            'source': 'Pinned vLLM ModelConfig/processing registry/compute_mm_encoder_budget on CPU'}
