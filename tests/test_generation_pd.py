"""CPU-only PD execution: physical KV handoff, capacity and unchanged peers."""
from copy import deepcopy
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fixtures import ASTRA, BINARY, CONTROL_PRESETS_NS, ROOT, SERVING, prepared_task
from test_generation_dp import SyntheticLayers
from postsim.backends.astra import NativeAstraBackend
from postsim.backends.llmservingsim import LLMServingSimInference
from postsim.backends.synchronous import SynchronousBackends
from postsim.contracts import Command, OutcomePlan, Request
from postsim.errors import Unsupported
from postsim.serving_deployment import deployment_engines
from postsim.serving_pd import kv_messages
from postsim.state import StorageLedger


def inference(directory, pools, *, moe=False, decode_sequences=1, block_budget=None, prefill_tokens=16, chunked=True,
              vision_config=None, cost_provider=None):
    model = prepared_task()['model_config'] | {'max_position_embeddings': 4096, 'torch_dtype': 'bfloat16'}
    if moe:
        model.update(model_type='qwen3_moe', num_experts=8, num_experts_per_tok=2,
                     moe_intermediate_size=32, decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True)
    name = 'postsim-test/pd-tiny-moe' if moe else 'postsim-test/pd-tiny'
    path = directory / 'models' / f'{name}.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(model))
    instances = []
    for group_index, (stage, ranks, tp, ep) in enumerate(pools):
        for start in range(0, len(ranks), tp):
            instance = dict(model_name=name, hardware='A100', num_npus=tp, tp_size=tp, pp_size=1,
                npu_mem=dict(mem_size=1, mem_bw=1500, mem_latency=0, mem_util=0.0001),
                pd_type=stage, pd_handoff='request', ranks=list(ranks[start:start + tp]),
                replica_group=f'pool{group_index}', max_num_seqs=decode_sequences if stage=='decode' else 4,
                max_num_batched_tokens=16 if stage=='decode' else prefill_tokens, cudagraph=dict(mode='NONE'), ep_size=ep,
                enable_chunked_prefill=chunked)
            if moe and len(ranks) > tp:
                instance['dp_group'] = f'pool{group_index}'
            instances.append(instance)
    cluster = dict(num_nodes=1, link_bw=1, link_latency=25, endpoint_delay_ns=10, collective_links={},
        nodes=[dict(num_instances=len(instances), cpu_mem=dict(mem_size=1, mem_bw=100, mem_latency=0), instances=instances)])
    path = directory / 'cluster.json'; path.write_text(json.dumps(cluster))
    config = dict(cluster_config=str(path), model_config_root=str(directory / 'models'),
                  max_num_seqs=2, max_num_batched_tokens=16, gpu_memory_utilization=0.0001, routing_seed=42,
                  moe=dict(routing_policy='BALANCED', backend='triton', dispatcher='allgather_reducescatter') if moe else None)
    if vision_config is not None:
        config.update(vision_config=vision_config, vision_encoder_budget=dict(compute_tokens=32,cache_tokens=32))
    provider = cost_provider or SyntheticLayers()
    result = LLMServingSimInference(SERVING, config, directory / 'generation', cost_provider=provider)
    if block_budget is not None:
        # Rebuild from explicit byte budgets, rather than altering a live pool.
        for index, (instance, scheduler) in enumerate(zip(instances, result.schedulers.values())):
            if instance['pd_type']=='decode':
                instance['npu_mem']['mem_util'] = (scheduler.memory.weight +
                    result.static_buffer_bytes_by_instance[index] + block_budget * scheduler.memory.npu_pool.bytes_per_block + 0.5) / 2**30
        path.write_text(json.dumps(cluster))
        import shutil
        shutil.rmtree(directory / 'generation')
        result = LLMServingSimInference(SERVING, config, directory / 'generation', cost_provider=provider)
    return result


class PDLayoutTests(unittest.TestCase):
    def test_head_shards_preserve_payload_without_ep_replication(self):
        self.assertEqual(kv_messages((3,1), (2,), kv_heads=8, bytes_per_head=128),
                         ((3,2,512),(1,2,512)))
        self.assertEqual(kv_messages((3,), (0,2), kv_heads=8, bytes_per_head=128),
                         ((3,0,512),(3,2,512)))

    def test_pools_are_explicit_disjoint_and_keep_common_defaults(self):
        task = prepared_task()
        generation = task['generation']
        old = deployment_engines(generation, task['training']['publication'], 2, moe=False)
        self.assertEqual([(entry['stage'],entry['ranks'],entry['tp']) for entry in old], [(None,(0,1),2)])
        generation['deployment'] = dict(mode='pd',
            prefill=dict(replica_groups=[[1]],tensor_parallel_size=1,expert_parallel_size=1),
            decode=dict(replica_groups=[[0]],tensor_parallel_size=1,expert_parallel_size=1,max_num_seqs=1))
        new = deployment_engines(generation, task['training']['publication'], 2, moe=False)
        self.assertEqual([entry['settings']['max_num_seqs'] for entry in new], [4,1])
        generation['deployment']['decode']['replica_groups'] = [[1]]
        with self.assertRaisesRegex(ValueError, 'partition'):
            deployment_engines(generation, task['training']['publication'], 2, moe=False)


@unittest.skipUnless(ASTRA.is_file() and importlib.util.find_spec('chakra'), 'Requires native serving ASTRA')
class PDNativeTests(unittest.TestCase):
    def run_case(self, pools, *, moe=False, block_budget=None, decode_sequences=1, outputs=(1,3,5,2),
                 prefill_tokens=16, prompt_tokens=8, chunked=True):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            generation = inference(root, pools, moe=moe, block_budget=block_budget, decode_sequences=decode_sequences,
                                   prefill_tokens=prefill_tokens, chunked=chunked)
            backend = SynchronousBackends(NativeAstraBackend(SERVING, root/'backend', timeout_s=10,
                configs=generation.configs, ranks=len(generation.ranks), groups=generation.communication_groups))
            generation.backend = backend
            storage = StorageLedger({f'gpu:{rank}':generation.capacity_bytes for rank in generation.ranks})
            for rank, view in zip(generation.ranks, generation.weight_views):
                storage.allocate(view, f'gpu:{rank}', generation.weight_bytes_by_rank[rank]); storage.bind(view,view)
            generation.attach_storage(storage)
            try:
                for round_id in range(2):
                    outcomes = tuple(OutcomePlan(Request(f's{i}','g',round_id,prompt_tokens,round_id), n, 'fixed lengths')
                                     for i,n in enumerate(outputs))
                    command = Command(f'r{round_id}.generate','generate',round_id,tuple(f's{i}' for i in range(len(outputs))),round_id)
                    plan, = generation.prepare(command,outcomes,{})
                    admission = storage.admit(plan.execution_id,plan.memory,plan.read_views,plan.write_views,
                                               plan.completed_bindings,plan.required_devices)
                    generation.execute(plan,outcomes)
                    storage.finish(admission,completed=True)
                    self.assertTrue(all(s.is_request_empty() for s in generation.schedulers.values()))
                    self.assertTrue(all(s.memory.npu_pool.used_blocks==0 for s in generation.schedulers.values()))
                return generation.report()
            finally:
                backend.close()

    def check_requests(self, result, outputs, prompt_tokens=8):
        self.assertEqual(result['generated_tokens'], 2 * sum(outputs))
        self.assertEqual(result['prompt_tokens'], 2 * len(outputs) * prompt_tokens)
        self.assertEqual(len(result['requests']), 2 * len(outputs))
        handoffs = result['kv_handoff']['requests']
        self.assertEqual(len(handoffs), 2 * sum(n>1 for n in outputs))
        for transfer in handoffs:
            self.assertGreater(transfer['duration_ns'],0)
            decode = [batch for batch in result['batches'] if batch['command_id']==transfer['command_id']
                      and batch['instance_id']==transfer['decode_instance'] and transfer['sample_id'] in batch['sample_ids']]
            self.assertTrue(decode)
            self.assertGreaterEqual(min(batch['start_ns'] for batch in decode), transfer['end_ns'])

    def test_asymmetric_tp_physical_ranks_and_capacity_backpressure(self):
        outputs = (1,3,5,2)
        result = self.run_case([('prefill',(3,1),2,1),('decode',(2,),1,1),('decode',(0,),1,1)],
                               block_budget=1, decode_sequences=8, outputs=outputs, prefill_tokens=64)
        self.check_requests(result, outputs)
        self.assertTrue(any(row['wait_ns']>0 for row in result['kv_handoff']['requests']))
        self.assertTrue(all(row['bytes']==512 for row in result['kv_handoff']['requests']))
        # Two simultaneous 256 B head shards, 1 GiB/s and 25 ns propagation;
        # this backend retains its native no-contention integer-tick model.
        self.assertTrue(all(row['duration_ns']==263 for row in result['kv_handoff']['requests']))
        for row in result['kv_handoff']['requests']:
            self.assertEqual({src for src,_,_ in row['messages']},{3,1})
        self.assertEqual(len({m['weight_bytes'] for m in result['memory']['instances']}), 2)

    def test_moe_independent_ep_groups_overlap_and_drain(self):
        outputs = (2,3,5,2,3,4)
        result = self.run_case([('prefill',(5,1),1,2),('decode',(0,4,2,3),2,4)],moe=True,
                               decode_sequences=2, outputs=outputs)
        self.check_requests(result, outputs)
        self.assertEqual([m['expert_parallel_size'] for m in result['memory']['instances']], [2,2,4,4])
        prefill = [b for b in result['batches'] if b['pd_stage']=='prefill']
        decode = [b for b in result['batches'] if b['pd_stage']=='decode']
        self.assertTrue(any(p['start_ns']<d['completion']['end_ns'] and d['start_ns']<p['completion']['end_ns']
                            for p in prefill for d in decode))

    def test_chunked_prefill_transfers_only_after_the_whole_prompt(self):
        result = self.run_case([('prefill',(0,2),2,1),('decode',(1,3),2,1)],
                               outputs=(1,2),prompt_tokens=17,prefill_tokens=8)
        self.check_requests(result,(1,2),prompt_tokens=17)
        self.assertTrue(all(row['context_tokens']==17 and row['bytes']==1024
                            for row in result['kv_handoff']['requests']))
        self.assertTrue(all(row['sample_id']=='s1' for row in result['kv_handoff']['requests']))

    def test_impossible_prefill_budget_fails_instead_of_waiting_for_a_handoff(self):
        with self.assertRaisesRegex(Unsupported, 'No runnable generation batch'):
            self.run_case([('prefill',(0,),1,1),('decode',(1,),1,1)],
                          outputs=(2,), prompt_tokens=17, prefill_tokens=8, chunked=False)


@unittest.skipUnless(BINARY.is_file() and ASTRA.is_file() and importlib.util.find_spec('chakra'),
                     'Requires native SimAI and serving ASTRA')
class PDRoundTests(unittest.TestCase):
    def test_dense_grpo_and_moe_ppo_publish_to_both_pools_for_two_rounds(self):
        from test_megatron import source as megatron_source
        from postsim.megatron_state import parameter_layout
        from postsim.sync_rl import run_sync_rl
        from postsim.report import write_report

        class Costs(defaultdict):
            hardware, software = 'synthetic', 'test kernels'
            def coverage_keys(self, keys, extra_keys=()):
                return {'missing': []}

        database = SimpleNamespace(costs=Costs(lambda: 1000), control_presets_ns=CONTROL_PRESETS_NS,
            control_source='common control presets', baseline_hardware=SimpleNamespace(name='test'),
            basis={'estimated_families': ['synthetic']}, serving=lambda **_: SyntheticLayers())
        for moe in (False, True):
            with self.subTest(moe=moe), tempfile.TemporaryDirectory() as temporary:
                task = prepared_task()
                task['scope'] = 'Synthetic-cost native PD integration, not an accuracy experiment'
                task['model_config']['max_position_embeddings'] = 4096
                if moe:
                    task['model_name'] = 'postsim-test/pd-rounds-moe'
                    actor = megatron_source(True)
                    actor['algorithm'] = 'ppo'
                    actor['controller'] = dict(routing_seed=42,critic_warmup=0,
                        rollout_moe=dict(routing_policy='BALANCED',backend='triton',dispatcher='allgather_reducescatter'))
                    critic = megatron_source(False)
                    critic.update(component='critic',algorithm='ppo')
                    critic.pop('publication')
                    critic['model']['head'] = dict(kind='value',bias=False)
                    critic['model'].update(parameter_layout(critic['model'],critic['parallel']))
                    critic['settings']['use_kl_loss'] = False
                    critic['forwards'] = [dict(f,role='values') for f in critic['forwards'] if f['role']=='old_log_prob']
                    for field in ('groups','group_strategies'):
                        critic['parallel'][field] = {'critic.'+key:value for key,value in critic['parallel'][field].items()}
                    for groups in critic['parallel']['by_rank'].values():
                        for key,value in groups.items():
                            groups[key] = 'critic.'+value
                    task.update(training=actor,critic_training=critic)
                    task['model_config'].update(model_type='qwen3_moe', num_experts=4,num_experts_per_tok=2,
                        moe_intermediate_size=32,decoder_sparse_step=1,mlp_only_layers=[],norm_topk_prob=True)
                else:
                    actor = task['training']
                    actor['steps'].append(deepcopy(actor['steps'][0]) | {'round_id':1})
                    actor['forwards'] += [deepcopy(f) | {'round_id':1} for f in actor['forwards']]
                ranks = actor['ranks']
                samples = [dict(sample_id=b['sample_ids'][0], group_id=f'g{entry["rank"]}',prompt_tokens=4,
                                output_tokens=b['tokens']-4)
                           for entry in actor['steps'][0]['ranks'] for b in entry['micro_batches']]
                round_ = dict(samples=samples,training=dict(epochs=[[[s['sample_id'] for s in samples]]]))
                task['workload'] = {'rounds':[round_,deepcopy(round_)]}
                task['generation']['deployment'] = dict(mode='pd',
                    prefill=dict(replica_groups=[[0,2] if moe else [0]],tensor_parallel_size=1,expert_parallel_size=2 if moe else 1),
                    decode=dict(replica_groups=[[3,1] if moe else [1]],tensor_parallel_size=2 if moe else 1,expert_parallel_size=1))
                task['generation']['cudagraph']['mode'] = 'NONE'
                hardware = json.loads((ROOT/'configs/hardware/h200_nvl_nv6_2gpu.json').read_text())
                hardware.update(gpu_count=ranks)
                hardware['gpu'].update(memory_capacity_bytes=2**30)
                hardware['interconnect'].update(gpus_per_server=ranks,
                    nodes=[dict(id=r,kind='gpu') for r in range(ranks)],
                    links=[dict(source=a,target=b,bandwidth_bytes_per_s=90e9,latency_ns=25)
                           for a in range(ranks) for b in range(a+1,ranks)])
                hardware['transfer_paths'] = {str(r):['host'] for r in range(ranks)}
                hardware['transfer_resources'] = {'host':dict(bandwidth_bytes_per_s=32e9,latency_ns=0)}
                directory = Path(temporary)
                with patch('postsim.sync_rl.CostDatabase.from_path',return_value=database):
                    result = run_sync_rl(hardware,task,directory,serving_repository=SERVING,
                                         simai_binary=BINARY,cost_database=directory/'synthetic.json')
                self.assertEqual(result['status'],'completed',result['diagnosis'])
                self.assertEqual(result['completed_rounds'],2)
                self.assertEqual((result['versions']['training_version'],result['versions']['published_version']),(2,2))
                self.assertTrue(all(m['final_kv_used_blocks']==0 for m in result['generation']['memory']['instances']))
                self.assertEqual(len(result['generation']['requests']),2*len(samples))
                report = write_report(directory)
                self.assertGreater(report['key_metrics']['pd_kv_transfer_bytes'],0)
                if moe:
                    self.assertIn('update_critic',report['timing']['phase_totals_ns'])
