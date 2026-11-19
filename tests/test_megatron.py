"""Megatron native group, storage and publication mechanisms; synthetic costs."""
from collections import defaultdict
from copy import deepcopy
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from fixtures import ASTRA, BINARY, CONTROL_PRESETS_NS, SERVING, inputs, small_source
from postsim.backends.astra import NativeAstraBackend
from postsim.backends.simai import SimAISimulation
from postsim.backends.simai_dag import SimAIDagBackend
from postsim.backends.synchronous import SynchronousBackends
from postsim.contracts import Command, ExecutionPlan, Operation
from postsim.megatron import MegatronForwardModel, MegatronOperatorWorkload, MegatronTrainingModel, _bind_role
from postsim.megatron_publication import MegatronPublicationModel, _load_numel, _units, megatron_publication_cost_keys
from postsim.megatron_state import parameter_layout
from postsim.models import RoleModels
from postsim.policy import SyncControllerRoles
from postsim.publication import RolloutResidency, RolloutSleepModel, TransitionCosts
from postsim.runner import Simulator
from postsim.workload import Workload


def source(moe):
    groups, strategies, by_rank = {}, {}, {str(r): {} for r in range(4)}
    for kind, members, strategy in (
        ('tp', [(0,1),(2,3)], 'tp'), ('dp', [(0,2),(1,3)], 'dp'),
        ('ep', [(0,2),(1,3)] if moe else [(r,) for r in range(4)], 'ep'),
        ('expert_dp', [(r,) for r in range(4)] if moe else [(0,2),(1,3)], 'dp_ep'),
        ('tp_ep', [(0,1,2,3)] if moe else [(0,1),(2,3)], 'tp')):
        for i, ranks in enumerate(members):
            name = f'actor.{kind}{i}'
            groups[name], strategies[name] = ranks, strategy
            for rank in ranks:
                by_rank[str(rank)][kind] = name
    parallel = dict(tp=2, ep=2 if moe else 1, dp=2, expert_dp=1 if moe else 2,
        sequence_parallel=True, groups=groups, group_strategies=strategies,
        by_rank=by_rank, replicas=[(0,1),(2,3)])
    model = dict(model_type='qwen3_moe' if moe else 'qwen3', hidden_size=16, intermediate_size=32,
        layers=1, attention_heads=4, kv_heads=2, head_dim=4, vocab_size=32, padded_vocab_size=64,
        experts=4 if moe else 0, top_k=2, qk_norm=True, calculate_per_token_loss=False,
        head={'kind':'language','bias':False})
    model.update(parameter_layout(model, parallel))
    ranks = small_source()['steps'][0]['ranks']
    for replica, entry in enumerate(ranks):
        entry.update(rank=replica*2, physical_ranks=(replica*2,replica*2+1))
        for batch in entry['micro_batches']:
            batch['tokens'] += replica*2
            batch['sequence_lengths'] = [batch['tokens']]
            batch['execution_lengths'] = batch['sequence_lengths']
            batch['execution_tokens'] = batch['tokens']
            batch['response_tokens'] = batch['max_response_length'] = batch['tokens']-4
    return dict(engine='megatron',component='actor',ranks=4,algorithm='grpo',reference=True,
        transfer_paths={str(r): [f'pcie{r}'] for r in range(4)},
        model=model,parallel=parallel,settings=dict(use_distributed_optimizer=True,
            gradient_checkpointing=False,use_kl_loss=True,temperature=0.7,
            state_dtypes=dict(parameter='bf16',gradient='fp32',master='fp32',exp_avg='fp32',exp_avg_sq='fp32'),
            grad_reduce_in_fp32=True, precision_aware_optimizer=False,store_param_remainders=False,
            reference_param_offload=False),
        steps=[dict(round_id=i,epoch_id=0,minibatch_id=0,ranks=deepcopy(ranks)) for i in range(2)],
        forwards=[dict(round_id=i,role=role,ranks=deepcopy(ranks)) for i in range(2) for role in ('old_log_prob','reference')],
        publication=dict(backend='naive',bucket_bytes=512,free_cache_engine=True,dtype='bfloat16',
            tensor_parallel_size=2,data_parallel_size=2,expert_parallel_size=4 if moe else 1))


class MegatronGraphTests(unittest.TestCase):
    def test_publication_preserves_individual_hf_copies_and_direct_ipc(self):
        data = source(True)
        data['publication']['bucket_bytes'] = 256
        outputs = [o for unit in _units(data) for o in unit['outputs']]
        weight = sum(_load_numel(data,o,0,storage=True) for o in outputs)*2
        costs = {key: key[2][0]*2+1 for key in megatron_publication_cost_keys(data)}
        model = MegatronPublicationModel(data,costs,'synthetic',
            residency=RolloutResidency(tuple(range(4)),weight,40000),operator_submit_ns=1000)
        plan, = model.prepare(Command('round0.publish','publish',0,(),0),None,None)
        for rank in range(4):
            operations = [op for op in plan.operations if op.rank == rank]
            packs = [op for op in operations if '/pack' in op.operation_id and op.kind == 'compute']
            loads = [op for op in operations if '/load' in op.operation_id and op.kind == 'compute']
            self.assertEqual(len(packs),sum(math.prod(o['shape'])*2 <= 256 for o in outputs))
            self.assertEqual(len(loads),sum(_load_numel(data,o,rank)>0 for o in outputs))
            self.assertEqual(sum(op.duration_ns for op in loads),
                sum(count*2+1 for o in outputs if (count:=_load_numel(data,o,rank))))
            self.assertEqual(len([op for op in operations if '/load_submit' in op.operation_id]),len(loads))
            self.assertTrue(any('/load_direct' in op.operation_id for op in loads))
            # Large IPC tensors alias existing source/gather storage.
            self.assertFalse(any(':direct' in name for op in operations if op.state
                for name,_,_ in op.state.memory))

    def test_moe_dispatch_waits_for_metadata_without_stalling_permutation(self):
        work = MegatronOperatorWorkload(source(True))
        tasks = work.tasks(0)
        operations = _bind_role(tasks, defaultdict(lambda: 1000), CONTROL_PRESETS_NS['preparation'])
        by_id = {op.operation_id: op for op in operations}
        def ancestors(identity):
            pending, found = list(by_id[identity].depends_on), set()
            while pending:
                identity = pending.pop()
                if identity not in found:
                    found.add(identity)
                    pending.extend(by_id[identity].depends_on)
            return found
        for count in (t for t in tasks if t.task_id.endswith('/routing_counts')):
            self.assertEqual(work.parallel['groups'][count.communication_group], (0, 1, 2, 3))
            self.assertEqual(count.communication_bytes, 4 * 8)
            prefix = count.task_id.rsplit('/', 1)[0]
            metadata = [t for t in tasks if t.kind == 'transfer' and t.task_id.startswith(prefix + '/metadata/')]
            self.assertEqual(sum(t.memory_bytes for t in metadata), 8 * (2 + 2*2 + 2))
            self.assertIn(count.task_id, metadata[0].depends_on)
            self.assertTrue(all(previous.task_id in current.depends_on for previous, current in zip(metadata, metadata[1:])))
            # Permutation has been submitted before the CPU waits for the copies.
            self.assertNotIn(prefix + '/metadata_ready', ancestors(prefix + '/permute'))
            dispatch_parents = ancestors(prefix + '/dispatch')
            self.assertTrue({t.task_id for t in metadata} <= dispatch_parents)
            self.assertIn(prefix + '/metadata_ready', dispatch_parents)
        by_id = {op.operation_id: op for op in _bind_role(tasks, defaultdict(lambda: 1000), None)}
        self.assertTrue(all(op.duration_ns == 0 for op in by_id.values() if op.kind == 'host'))
        for count in (t for t in tasks if t.task_id.endswith('/routing_counts')):
            prefix = count.task_id.rsplit('/', 1)[0]
            self.assertIn(prefix + '/metadata_ready', ancestors(prefix + '/dispatch'))

    def test_forward_counts_and_synchronous_reference_copy_submission(self):
        data = source(True)
        data['settings']['reference_param_offload'] = True
        work = MegatronOperatorWorkload(data)
        tasks = work.forward_tasks(0, 'reference')
        operations = _bind_role(tasks, defaultdict(lambda: 1000), CONTROL_PRESETS_NS['preparation'])
        by_id = {op.operation_id: op for op in operations}
        for rank in range(4):
            local = [t for t in tasks if t.rank == rank]
            self.assertEqual(len([t for t in local if t.task_id.endswith('/batch_tokens')]), 1)
            for direction in ('load', 'unload'):
                copies = [t for t in local if t.kind == 'transfer' and f'/reference/{direction}/parameter' in t.task_id]
                for previous, current in zip(copies, copies[1:]):
                    host = by_id[current.task_id + '/host_submit']
                    if direction == 'unload':
                        self.assertEqual(host.depends_on, (previous.task_id + '/ready',))
                        self.assertIn(previous.task_id, by_id[previous.task_id + '/ready'].depends_on)
                    else:
                        self.assertEqual(host.depends_on, (previous.task_id + '/host_submit',))
                self.assertTrue(all(by_id[t.task_id + '/host_submit'].duration_ns ==
                    CONTROL_PRESETS_NS['preparation']['operator_submit'] for t in copies))
            self.assertEqual(len([t for t in local if t.kind == 'host' and t.kernel == 'reference_copy_prepare']), 2)
        old = work.forward_tasks(0, 'old_log_prob')
        for rank in range(4):
            local = [t for t in old if t.rank == rank]
            microbatches = len(data['forwards'][0]['ranks'][rank // 2]['micro_batches'])
            self.assertEqual(len([t for t in local if '/entropy_' in t.task_id]), 3 * microbatches)
            self.assertEqual(len([t for t in local if t.task_id.endswith('/logits_clone')]), microbatches)

    def test_frozen_vision_features_survive_until_language_consumers(self):
        data = source(False)
        data['model'].update(model_type='qwen3_vl', vision_config=dict(hidden_size=8, intermediate_size=16,
            depth=1, num_heads=2, hidden_act='gelu_pytorch_tanh', out_hidden_size=16, spatial_merge_size=2, temporal_patch_size=2,
            patch_size=2, in_channels=3, num_position_embeddings=16, deepstack_visual_indexes=[0]),
            vision_parameters=[dict(name='model.visual.patch_embed.proj.weight', shape=[8,3,2,2,2], tp_axis=None)])
        data['model'].update(parameter_layout(data['model'], data['parallel']))
        for entry in data['steps'] + data['forwards']:
            for rank in entry['ranks']:
                for batch in rank['micro_batches']:
                    batch.update(media=[dict(media_id='image',kind='image',grid_thw=[1,4,4],token_spans=[[0,4]])],
                        visual_token_spans=[[0,4]])
        data['transfer_paths'] = {str(r): [f'pcie{r}'] for r in range(4)}
        data['settings']['gradient_checkpointing'] = True
        work = MegatronOperatorWorkload(data)
        tasks = work.tasks(0)
        self.assertEqual(work.layout.by_rank[0]['vision']['optimizer_numel'],0)
        self.assertFalse(any('vision' in item['id'] and ('gradient' in item['id'] or 'master' in item['id'])
                             for item in work.layout.parameter_allocations()))
        consumers = [t for t in tasks if t.vision_metadata and t.vision_metadata.get('consume')]
        self.assertTrue(consumers)
        self.assertTrue(all(t.state.read_views for t in consumers))
        self.assertTrue(all(t.shape for t in consumers))
        self.assertFalse(any(t.vision_metadata and 'operator' in t.vision_metadata and '/backward/' in t.task_id for t in tasks))
        self.assertTrue(any('/backward/visual_gradient' in t.task_id for t in tasks))
        copies = [t for t in tasks if t.task_id.endswith('/vision/input/h2d')]
        casts = [t for t in tasks if t.task_id.endswith('/vision/input/cast')]
        self.assertEqual(len(copies), 8)  # Two microbatches on each physical TP rank.
        self.assertEqual(len(casts), len(copies))
        self.assertTrue(all(t.kind == 'transfer' and t.memory_bytes == 16*24*4+24 for t in copies))
        self.assertTrue(all(t.transfer_path == (f'pcie{t.rank}',) for t in copies))
        self.assertTrue(all(t.shape == (16*24, 1) and t.dtype == 'fp32' for t in casts))
        self.assertTrue(all('/recompute/' not in t.task_id for t in copies+casts))
        fp32 = copies[0].task_id + ':fp32_pixels'
        bf16 = casts[0].task_id + ':bf16_pixels'
        self.assertNotIn(fp32, casts[0].state.released_views)
        released_fp32 = next(i for i, t in enumerate(tasks) if t.state and fp32 in t.state.released_views)
        released_bf16 = next(i for i, t in enumerate(tasks) if t.state and bf16 in t.state.released_views)
        self.assertIn('operator', tasks[released_bf16].vision_metadata)
        self.assertEqual(tasks[released_fp32+1].kernel, 'grpo_kl_loss')
        self.assertLess(released_bf16, released_fp32)
        bound = work.bind_costs(tasks, defaultdict(lambda: 1000))
        self.assertTrue(all(op.duration_ns == 0 and op.memory_bytes == 1560
                            for op in bound if op.kind == 'transfer'))
        text_only = deepcopy(data)
        for row in text_only['steps']:
            for rank in row['ranks']:
                for batch in rank['micro_batches']:
                    batch['media'] = []
        self.assertFalse(any(t.kind == 'transfer' for t in MegatronOperatorWorkload(text_only).tasks(0)))

    def test_ragged_ep_preserves_source_rows_and_grouped_expert_work(self):
        work = MegatronOperatorWorkload(source(True))
        tasks = work.tasks(0)
        dispatch = [t for t in tasks if t.task_id.endswith('/micro0/layer0/mlp/dispatch')]
        self.assertEqual(len(dispatch),4)
        self.assertTrue(all(t.peer_bytes == ((128,128),(192,128)) for t in dispatch))
        grouped = [t for t in tasks if t.task_id.endswith('/micro0/layer0/mlp/experts/gate_up')]
        self.assertEqual([t.sequence_lengths for t in grouped],[(10,10),(10,10),(8,8),(8,8)])
        self.assertTrue(all(t.kernel == 'grouped_gemm_nt' for t in grouped))
        self.assertEqual(sum(info['numel'] for info in work.layout.by_rank[0].values()),3064)
        # TP publication gathers only within source TP/EP, never across dense DP.
        target_bytes = sum(_load_numel(work.source,o,0,storage=True) for u in _units(work.source) for o in u['outputs'])*2
        self.assertEqual(target_bytes,6128)

    def test_uniform_ep_uses_equivalent_scalar_alltoall(self):
        data = source(True)
        for step in data['steps']:
            for entry in step['ranks']:
                for batch in entry['micro_batches']:
                    batch.update(tokens=8, execution_tokens=8, sequence_lengths=[8], execution_lengths=[8])
        tasks = MegatronOperatorWorkload(data).tasks(0)
        dispatch = [t for t in tasks if t.task_id.endswith('/micro0/layer0/mlp/dispatch')]
        self.assertEqual(len(dispatch),4)
        self.assertTrue(all(not t.peer_bytes and t.communication_bytes == 256 for t in dispatch))


@unittest.skipUnless(os.environ.get('POSTSIM_MEGATRON_PYTHON'), 'Requires real verl/Bridge CPU environment')
class MegatronPreparationTests(unittest.TestCase):
    def test_fixed_batches_match_distributed_verl_and_preserve_node_layout(self):
        root = Path(__file__).resolve().parents[1]
        code = '''
import json, tempfile
from pathlib import Path
import torch, torch.multiprocessing as mp
from postsim.backends._verl_megatron import batches_worker, compose_task
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    task = json.loads(Path('configs/models/qwen3_30b_a3b_megatron_grpo.json').read_text())
    task['verl'].update({'trainer.nnodes': 2, 'trainer.n_gpus_per_node': 2})
    task['verl']['actor_rollout_ref.actor.optim.override_optimizer_config.store_param_remainders'] = False
    config = compose_task(task, 4, root)
    assert config['trainer']['nnodes'] == 2 and config['trainer']['n_gpus_per_node'] == 2
    assert config['actor_rollout_ref']['actor']['optim']['override_optimizer_config']['store_param_remainders'] is False
    task['verl']['trainer.nnodes'] = 3
    try:
        compose_task(task, 4, root)
    except ValueError as exc:
        assert 'physical rank count' in str(exc)
    else:
        raise AssertionError('Inconsistent node layout was accepted')
    samples = [dict(sample_id=f's{i}', group_id=f'g{i//2}', prompt_tokens=7+i, output_tokens=3+i%3) for i in range(8)]
    ids = [s['sample_id'] for s in samples]
    rounds = [dict(samples=samples, training=dict(epochs=[[ids]]))]
    setting = dict(dynamic=False, max_tokens=1024, microbatch=1)
    options = dict(component='actor', epochs=1, minibatch=8, critic_warmup=0,
                   train=setting, forward={'old_log_prob':setting, 'reference':setting})
    parallel = dict(dp=2, tp=2)
    serial, distributed = root/'serial', root/'distributed'
    serial.mkdir(); distributed.mkdir()
    for rank in range(2):
        batches_worker(rank, serial, rounds, options, parallel, False, False)
    mp.start_processes(batches_worker, args=(distributed, rounds, options, parallel, False, True),
                       nprocs=2, join=True, start_method='fork')
    for rank in range(2):
        a = json.loads((serial/f'rank{rank}.json').read_text())
        b = json.loads((distributed/f'rank{rank}.json').read_text())
        assert a == b
        assert all(n % 2 == 0 for batch in a['steps'][0]['micro_batches'] for n in batch['execution_lengths'])
assert not torch.cuda.is_initialized()
'''
        env = os.environ | {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
            'PYTHONPATH': os.pathsep.join((str(root/'src'), str(root/'related_work_code/verl'),
                                         str(root/'related_work_code/megatron_bridge/src')))}
        result = subprocess.run([os.environ['POSTSIM_MEGATRON_PYTHON'], '-c', code], env=env,
            cwd=root, text=True, capture_output=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(os.environ.get('POSTSIM_MEGATRON_PYTHON'), 'Requires real verl/Bridge CPU environment')
class MegatronValueHeadTests(unittest.TestCase):
    def test_native_hook_replaces_nested_language_head_and_backpropagates(self):
        root = Path(__file__).resolve().parents[1]
        code = '''
import torch
from megatron.core import parallel_state
from verl.models.mcore.bridge import make_value_model, LinearForLastLayer
parallel_state.set_pipeline_model_parallel_world_size(1)
parallel_state.set_pipeline_model_parallel_rank(0)
assert make_value_model.__module__ == 'megatron.bridge.training.utils.train_utils'
model = torch.nn.Module()
model.language_model = torch.nn.Module()
model.language_model.output_layer = torch.nn.Linear(16, 128, bias=False)
model.vision_model = torch.nn.Linear(8, 16, bias=False).requires_grad_(False)
vision = model.vision_model
make_value_model(16, False)(model)
assert not hasattr(model, 'output_layer')
assert isinstance(model.language_model.output_layer, LinearForLastLayer)
assert model.vision_model is vision and not vision.weight.requires_grad
hidden = torch.randn(8, 2, 16, requires_grad=True)
values, bias = model.language_model.output_layer(hidden, weight=None, runtime_gather_output=False)
assert values.shape == (8, 2, 1) and values.dtype == torch.float32 and bias is None
values.square().mean().backward()
assert hidden.grad is not None and model.language_model.output_layer.weight.grad is not None
assert not torch.cuda.is_initialized()
'''
        env = os.environ | {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
            'PYTHONPATH': os.pathsep.join((str(root/'related_work_code/verl'),
                                         str(root/'related_work_code/megatron_bridge/src')))}
        result = subprocess.run([os.environ['POSTSIM_MEGATRON_PYTHON'], '-c', code], env=env,
            text=True, capture_output=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(BINARY.is_file() and ASTRA.is_file() and importlib.util.find_spec('chakra'),
                     'Requires the CPU native backends and Chakra')
class MegatronNativeTests(unittest.TestCase):
    def test_two_rounds_publish_dense_and_moe_without_leaking_transient_state(self):
        for moe, low_precision in ((False,False),(True,False),(True,True)):
            with self.subTest(moe=moe,low_precision=low_precision), tempfile.TemporaryDirectory() as temporary:
                data=source(moe)
                if low_precision:
                    data['settings'].update(grad_reduce_in_fp32=False,precision_aware_optimizer=True,reference_param_offload=True)
                    data['settings']['state_dtypes'].update(gradient='bf16',exp_avg='bf16',exp_avg_sq='bf16')
                    data['transfer_paths']={str(r):[f'pcie{r}'] for r in range(4)}
                work=MegatronOperatorWorkload(data); costs=defaultdict(lambda:1000)
                prep,io=(CONTROL_PRESETS_NS[k] for k in ('preparation','role_io'))
                actor=MegatronTrainingModel(work,costs,'synthetic',preparation_delays_ns=prep,role_io_delays_ns=io)
                old=MegatronForwardModel(work,costs,'synthetic',role='old_log_prob',preparation_delays_ns=prep,role_io_delays_ns=io)
                ref=MegatronForwardModel(work,costs,'synthetic',role='reference',preparation_delays_ns=prep,role_io_delays_ns=io)
                weight=sum(_load_numel(data,o,0,storage=True) for u in _units(data) for o in u['outputs'])*2
                residency=RolloutResidency(tuple(range(4)),weight,40000)
                transitions=TransitionCosts(CONTROL_PRESETS_NS['management'],'generic presets')
                publication=MegatronPublicationModel(data,costs,'synthetic',residency=residency,transition_costs=transitions,operator_submit_ns=1000)
                class Generation:
                    def prepare(self,command,outcomes,samples):
                        return (ExecutionPlan(command,tuple(Operation(f'{command.command_id}:r{r}','compute',r,1000) for r in range(4)),
                            (),(*residency.weight_views,*residency.kv_views),(),'synthetic'),)
                p=Path(temporary);inputs(p,4)
                native=SimAIDagBackend(SimAISimulation(BINARY),p/'topology.txt',p/'network.conf',p/'training',
                    groups=data['parallel']['groups'],group_strategies=data['parallel']['group_strategies'],
                    transfer_resources={f'pcie{r}':dict(bandwidth_bytes_per_s=32e9,latency_ns=100) for r in range(4)})
                backend=SynchronousBackends(NativeAstraBackend(SERVING,p/'events',ranks=4),training_backend=native)
                controller=SyncControllerRoles(backend,CONTROL_PRESETS_NS['advantage'],score_ns=CONTROL_PRESETS_NS['rule_score'],algorithm='grpo',
                    cpu_memory_bandwidth_bytes_per_s=1e11,submission_ns=prep['operator_submit'])
                config=dict(scope='Synthetic-cost Megatron mechanism check',limitations=['Not accuracy'],
                    workflow=dict(algorithm='grpo',reference=True,rollout_sleep=True),
                    storage=dict(capacities={f'gpu:{r}':1<<30 for r in range(4)}|{'cpu:0':1<<30},
                        allocations=[*actor.layout.parameter_allocations(),*ref.parameter_allocations(),*residency.initial_allocations()]))
                samples=[dict(sample_id=b['sample_ids'][0],group_id=f'g{entry["rank"]}',prompt_tokens=4,output_tokens=b['tokens']-4)
                    for entry in data['steps'][0]['ranks'] for b in entry['micro_batches']]
                round_=dict(samples=samples,training=dict(epochs=[[[s['sample_id'] for s in samples]]]))
                models=RoleModels(dict(generate=Generation(),sleep=RolloutSleepModel(residency,transitions),old_log_prob=old,
                    reference=ref,update=actor,publish=publication))
                sim=Simulator(config,backend,Workload([round_,round_]),models,role_executors={'score':controller,'advantage':controller})
                result=sim.run(p)
                self.assertEqual(result['status'],'completed',result['diagnosis'])
                self.assertEqual((result['versions']['training_version'],result['versions']['published_version']),(2,2))
                self.assertFalse(any(a.readers or a.writer for a in sim.storage.allocations.values()))
                self.assertFalse(any('saved' in name or 'export' in name or 'bucket' in name for name in sim.storage.views))
                self.assertTrue(all(view in sim.storage.views for view in residency.weight_views+residency.kv_views))
                if low_precision:
                    self.assertTrue(all(view+':cpu' in sim.storage.views and view not in sim.storage.views
                                        for r in range(4) for view in ref.layout.parameter_views(r)))
