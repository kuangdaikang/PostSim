"""Native VLM PD: media placement, asymmetric TP and D-local recomputation."""
from collections import defaultdict
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fixtures import ASTRA, BINARY, CONTROL_PRESETS_NS, ROOT, SERVING, inputs, prepared_task
from test_frozen_vision import source_with_vision
from test_generation_dp import SyntheticLayers
from test_generation_pd import inference
from postsim.backends.astra import NativeAstraBackend
from postsim.backends.simai import SimAISimulation
from postsim.backends.simai_dag import SimAIDagBackend
from postsim.backends.synchronous import SynchronousBackends
from postsim.contracts import Command, MediaInput, OutcomePlan, Request
from postsim.serving_vision import MediaInputs
from postsim.state import StorageLedger
from postsim.vision import vision_layout


class VisionCosts(defaultdict):
    hardware, software = 'synthetic', 'CPU test kernels'

    def __init__(self):
        super().__init__(lambda: 100)

    def lookup(self, key):
        return dict(duration_ns=self[key], kind='synthetic', source='CPU execution test')

    def coverage_keys(self, keys, extra_keys=()):
        return dict(missing=[])


def tiny_visual_parameters():
    """Inventory checked against a meta-created HF Qwen3VLVisionModel (depth=1)."""
    tensors = [('patch_embed.proj.weight',(16,3,2,2,2),None),
               ('patch_embed.proj.bias',(16,),None),('pos_embed.weight',(16,16),None)]
    for norm in ('norm1','norm2'):
        tensors += [(f'blocks.0.{norm}.{kind}',(16,),None) for kind in ('weight','bias')]
    for name, shape, axis in (('attn.qkv',(48,16),0),('attn.proj',(16,16),1),
                              ('mlp.linear_fc1',(32,16),0),('mlp.linear_fc2',(16,32),1)):
        tensors += [(f'blocks.0.{name}.weight',shape,axis),
                    (f'blocks.0.{name}.bias',(shape[0],),0 if axis==0 else None)]
    for name, width in (('merger',16),('deepstack_merger_list.0',64)):
        tensors += [(f'{name}.norm.{kind}',(width,),None) for kind in ('weight','bias')]
        tensors += [(f'{name}.linear_fc1.weight',(64,64),0),(f'{name}.linear_fc1.bias',(64,),0),
                    (f'{name}.linear_fc2.weight',(16,64),1),(f'{name}.linear_fc2.bias',(16,),None)]
    return [dict(name='model.visual.'+name,shape=list(shape),tp_axis=axis) for name,shape,axis in tensors]


@unittest.skipUnless(ASTRA.is_file() and BINARY.is_file() and importlib.util.find_spec('chakra'),
                     'Requires native ASTRA/SimAI')
class VLMGenerationPDTests(unittest.TestCase):
    def test_vlm_grpo_and_ppo_publish_full_weights_to_both_pools(self):
        from test_megatron import source as megatron_source
        from postsim.megatron_state import parameter_layout
        from postsim.report import write_report
        from postsim.sync_rl import run_sync_rl
        costs=VisionCosts()
        provider=SyntheticLayers(); provider.costs=costs
        database=SimpleNamespace(costs=costs,control_presets_ns=CONTROL_PRESETS_NS,
            control_source='common presets',baseline_hardware=SimpleNamespace(name='test'),
            basis={'estimated_families':['synthetic']},serving=lambda **_:provider)
        for algorithm in ('grpo','ppo'):
            with self.subTest(algorithm=algorithm), tempfile.TemporaryDirectory() as temporary:
                task=prepared_task()
                visual=source_with_vision()['model']['vision_config'] | dict(depth=1)
                actor=megatron_source(False)
                actor.update(algorithm=algorithm,controller=dict(routing_seed=42,critic_warmup=0,rollout_moe=None,
                    vision_encoder_budget=dict(compute_tokens=32,cache_tokens=32)))
                actor['model'].update(model_type='qwen3_vl',vision_config=visual,vision_parameters=tiny_visual_parameters())
                actor['model'].update(parameter_layout(actor['model'],actor['parallel']))
                media=dict(media_id='image',kind='image',grid_thw=[1,2,2],token_spans=[[1,1]])
                for entry in actor['steps']+actor['forwards']:
                    for rank in entry['ranks']:
                        for batch in rank['micro_batches']:
                            batch.update(media=[media],visual_token_spans=[[1,1]])
                task.update(model_name='postsim-test/vlm-pd-round',training=actor,
                    model_config=dict(model_type='qwen3_vl',vision_config=visual,
                                      text_config=task['model_config'] | dict(max_position_embeddings=4096)),
                    scope='Synthetic-cost native PD mechanism test')
                if algorithm=='ppo':
                    critic=deepcopy(actor)
                    critic.update(component='critic'); critic.pop('publication')
                    critic['model']['head']=dict(kind='value',bias=False)
                    critic['model'].update(parameter_layout(critic['model'],critic['parallel']))
                    critic['settings']['use_kl_loss']=False
                    critic['forwards']=[dict(f,role='values') for f in critic['forwards'] if f['role']=='old_log_prob']
                    for field in ('groups','group_strategies'):
                        critic['parallel'][field]={'critic.'+key:value for key,value in critic['parallel'][field].items()}
                    for groups in critic['parallel']['by_rank'].values():
                        for key,value in groups.items(): groups[key]='critic.'+value
                    task['critic_training']=critic
                samples=[dict(sample_id=b['sample_ids'][0],group_id=f'g{entry["rank"]}',prompt_tokens=4,
                    output_tokens=b['tokens']-4,media=[media]) for entry in actor['steps'][0]['ranks'] for b in entry['micro_batches']]
                round_=dict(samples=samples,training=dict(epochs=[[[s['sample_id'] for s in samples]]]))
                task['workload']={'rounds':[round_,deepcopy(round_)]}
                task['generation']['deployment']=dict(mode='pd',
                    prefill=dict(replica_groups=[[0,2]],tensor_parallel_size=2,expert_parallel_size=1),
                    decode=dict(replica_groups=[[1],[3]],tensor_parallel_size=1,expert_parallel_size=1))
                task['generation']['cudagraph']['mode']='NONE'
                hardware=json.loads((ROOT/'configs/hardware/h200_nvl_nv6_2gpu.json').read_text())
                hardware['gpu_count']=4
                hardware['gpu']['memory_capacity_bytes']=2**30
                hardware['interconnect'].update(gpus_per_server=4,nodes=[dict(id=r,kind='gpu') for r in range(4)],
                    links=[dict(source=a,target=b,bandwidth_bytes_per_s=90e9,latency_ns=25) for a in range(4) for b in range(a+1,4)])
                hardware['transfer_paths']={str(r):['host'] for r in range(4)}
                hardware['transfer_resources']={'host':dict(bandwidth_bytes_per_s=32e9,latency_ns=0)}
                directory=Path(temporary)
                with patch('postsim.sync_rl.CostDatabase.from_path',return_value=database):
                    result=run_sync_rl(hardware,task,directory,serving_repository=SERVING,simai_binary=BINARY,
                                       cost_database=directory/'synthetic.json')
                self.assertEqual(result['status'],'completed',result['diagnosis'])
                self.assertEqual(result['completed_rounds'],2)
                self.assertEqual(result['versions']['published_version'],2)
                report=write_report(directory)
                self.assertGreater(report['key_metrics']['pd_kv_transfer_bytes'],0)
                self.assertGreater(sum(row['encoded_media'] for row in report['pd']['vision'] if row['stage']=='prefill'),0)
                self.assertEqual(sum(row['encoded_media'] for row in report['pd']['vision'] if row['stage']=='decode'),0)
                self.assertEqual(report['pd']['media_recovery']['transfer_bytes'],0)
                self.assertEqual('update_critic' in report['timing']['phase_totals_ns'],algorithm=='ppo')
                for instance in result['generation']['memory']['instances']:
                    self.assertGreater(instance['vision_weight_bytes'],0)
                    self.assertEqual(instance['final_kv_used_blocks'],0)

    def run_case(self, pools, *, blocks=None, outputs=(1,3,5,2), prompt=24, media=None):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            provider = SyntheticLayers()
            provider.costs = VisionCosts()
            config = source_with_vision()['model']['vision_config']
            generation = inference(root, pools, vision_config=config, cost_provider=provider,
                                   block_budget=blocks, decode_sequences=8, prefill_tokens=8)
            ranks = len(generation.ranks)
            inputs(root, ranks=ranks)
            resources = dict(host=dict(bandwidth_bytes_per_s=1e8,latency_ns=7))
            training = SimAIDagBackend(SimAISimulation(BINARY), root/'topology.txt', root/'network.conf',
                root/'training', transfer_resources=resources)
            backend = SynchronousBackends(NativeAstraBackend(SERVING, root/'backend', ranks=ranks,
                configs=generation.configs, groups=generation.communication_groups, timeout_s=10),
                training_backend=training)
            generation.backend = backend
            generation.media_inputs = MediaInputs(generation, provider.costs, {str(r):['host'] for r in range(ranks)})
            storage = StorageLedger({'cpu:0':2**20, **{f'gpu:{r}':generation.capacity_bytes for r in generation.ranks}})
            for rank in generation.ranks:
                for view, size in ((generation.weight_views[rank], generation.weight_bytes_by_rank[rank]),
                                   (generation.static_views[rank], generation.static_buffer_bytes_by_rank[rank])):
                    storage.allocate(view,f'gpu:{rank}',size); storage.bind(view,view)
            generation.attach_storage(storage)
            media = media or (MediaInput('video','video',(2,2,4),((6,2),(18,2))),)
            try:
                for round_id in range(2):
                    outcomes = tuple(OutcomePlan(Request(f's{i}','g',round_id,prompt,round_id,media),n,'fixed lengths')
                                     for i,n in enumerate(outputs))
                    command = Command(f'r{round_id}.generate','generate',round_id,tuple(f's{i}' for i in range(len(outputs))),round_id)
                    plan, = generation.prepare(command,outcomes,{})
                    admission = storage.admit(plan.execution_id,plan.memory,plan.read_views,plan.write_views,
                                              plan.completed_bindings,plan.required_devices)
                    generation.execute(plan,outcomes)
                    storage.finish(admission,completed=True)
                    self.assertEqual(storage.used('cpu:0'),0)
                    self.assertFalse(any(':media:' in view for view in storage.views))
                    self.assertTrue(all(s.is_request_empty() and not s.memory.npu_pool.used_blocks
                                        for s in generation.schedulers.values()))
                return generation.report()
            finally:
                backend.close()

    def test_asymmetric_tp_media_stays_on_p_and_d_decodes_without_vision(self):
        result = self.run_case([('prefill',(3,1),2,1),('decode',(0,),1,1),('decode',(2,),1,1)])
        self.assertEqual(result['generated_tokens'],22)
        calls = result['vision']
        self.assertEqual(sum(len(c['new_media']) for c in calls[0]['calls']),8)
        self.assertTrue(all(not c['new_media'] and not c['visual_tokens']
                            for instance in calls[1:] for c in instance['calls']))
        self.assertTrue(all(row['rank'] in (3,1) for r in result['media_input']['records'] for row in r['inputs']))
        memory = result['memory']['instances']
        config = source_with_vision()['model']['vision_config']
        self.assertEqual(memory[0]['vision_weight_bytes'],vision_layout(config,2)['parameter_bytes'])
        self.assertEqual(memory[1]['vision_weight_bytes'],vision_layout(config,1)['parameter_bytes'])
        self.assertNotEqual(memory[0]['static_buffer_bytes'],memory[1]['static_buffer_bytes'])
        for row in result['kv_handoff']['requests']:
            self.assertEqual(row['bytes'],1024)
            decode = [b for b in result['batches'] if b['command_id']==row['command_id']
                      and b['instance_id']==row['decode_instance'] and row['sample_id'] in b['sample_ids']]
            self.assertGreaterEqual(min(b['start_ns'] for b in decode),row['end_ns'])

    def test_preemption_restores_media_and_recomputes_on_d(self):
        result = self.run_case([('prefill',(0,),1,1),('decode',(1,),1,1)],blocks=3,
            outputs=(20,20,20),prompt=8,media=(MediaInput('image','image',(1,2,2),((1,1),)),))
        self.assertGreater(result['num_preemptions'],0)
        self.assertGreater(result['recompute_tokens'],0)
        recovered = [r for r in result['media_input']['records'] if r.get('reason')=='decode_recompute']
        self.assertTrue(recovered)
        for row in recovered:
            self.assertTrue(all(i['rank']==1 for i in row['inputs']))
            for item in row['inputs']:
                self.assertGreater(item['upload_end_ns'],row['start_ns'])
                self.assertGreaterEqual(item['cast_start_ns'],item['upload_end_ns'])
                self.assertEqual(item['end_ns']-item['cast_start_ns'],item['cast_ns'])
            batches = [b for b in result['batches'] if b['command_id']==row['command_id']
                       and b['instance_id']==1 and b['vision']['new_media']]
            self.assertTrue(any(b['start_ns']>=row['end_ns'] for b in batches))
        self.assertEqual(result['generated_tokens'],120)
        self.assertTrue(all(i['final_encoder_cache_bytes_per_rank']==0 for i in result['vision']))
