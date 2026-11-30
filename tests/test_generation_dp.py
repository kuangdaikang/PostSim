"""Native multi-replica generation checks; synthetic compute, no GPU timings."""
from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

from fixtures import ASTRA, BINARY, ROOT, SERVING, inputs, prepared_task
from postsim.backends.astra import NativeAstraBackend
from postsim.backends.llmservingsim import LLMServingSimInference
from postsim.backends.synchronous import SynchronousBackends
from postsim.backends.simai import SimAISimulation
from postsim.backends.simai_dag import SimAIDagBackend
from postsim.contracts import Command, Request, OutcomePlan, MediaInput
from postsim.errors import StateConflict
from postsim.state import StorageLedger
from postsim.serving_vision import MediaInputs


class SyntheticLayers:
    source = 'explicit synthetic per-token layer cost'
    def __call__(self, layer, config, tp, batch):
        return 1000 * max(batch.total_len,1)
    def report(self):
        return {'synthetic': True}
    def moe_components(self, config, *, gate_tokens, gathered_tokens, expert_counts, intermediate, batch):
        return 100 * gate_tokens, 1000 * sum(expert_counts), 50 * gate_tokens


@unittest.skipUnless(ASTRA.is_file() and importlib.util.find_spec('chakra'), 'Requires native serving ASTRA')
class GenerationDPTests(unittest.TestCase):
    def run_generation(self, directory, *, replicas, tp, outputs, moe=False, engine_dp=1, enable_ep=True,
                       model_config=None, cost_provider=None, inherited_h200_links=False,
                       vision_config=None, media=(), prompt_tokens=8, batch_tokens=64, encoder_tokens=64,
                       host_delays_ns=None, physical_network=None, task='generate'):
        architecture = deepcopy(model_config) if model_config is not None else (prepared_task()['model_config'] | {'max_position_embeddings':4096, 'torch_dtype':'bfloat16'})
        if task == 'classify':
            architecture.update(postsim_task='classify',num_labels=1,head_pooling='LAST')
        if moe and model_config is None:
            architecture.update(model_type='qwen3_moe', num_experts=8, num_experts_per_tok=2,
                moe_intermediate_size=32, decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True)
        model_name='postsim-test/dp-tiny-moe' if moe else 'postsim-test/dp-tiny-qwen'
        model_path=directory/'models'/f'{model_name}.json'
        model_path.parent.mkdir(parents=True)
        model_path.write_text(json.dumps(architecture))
        instance = dict(model_name=model_name,hardware='A100',num_npus=tp,tp_size=tp,pp_size=1,
            npu_mem=dict(mem_size=140 if model_config else 1,mem_bw=1500,mem_latency=0),pd_type=None,
            max_num_seqs=8,max_num_batched_tokens=batch_tokens,cudagraph=dict(mode='NONE'))
        instances = [deepcopy(instance) for _ in range(replicas)]
        if moe:
            for inst in instances:
                inst['ep_size'] = tp * engine_dp if enable_ep else 1
        if engine_dp > 1:
            for i, inst in enumerate(instances):
                inst['dp_group'] = f'engine{i // engine_dp}'
        cluster=dict(num_nodes=1,link_bw=100,link_latency=25,endpoint_delay_ns=10,collective_links={},
            nodes=[dict(num_instances=replicas,cpu_mem=dict(mem_size=4,mem_bw=100,mem_latency=0),
                        instances=instances)])
        if inherited_h200_links:
            for key in ('link_bw','link_latency','endpoint_delay_ns','collective_links'):
                cluster.pop(key)
            for inst in instances:
                inst['hardware'] = 'NVIDIA H200 NVL'
        if physical_network is not None:
            cluster["physical_network"] = physical_network
        cluster_path=directory/'cluster.json';cluster_path.write_text(json.dumps(cluster))
        generation=LLMServingSimInference(SERVING,dict(cluster_config=str(cluster_path),model_config_root=str(directory/'models'),
            max_num_seqs=8,max_num_batched_tokens=batch_tokens,gpu_memory_utilization=0.5,routing_seed=42,task=task,
            vision_config=vision_config, vision_encoder_budget={'compute_tokens':encoder_tokens,'cache_tokens':encoder_tokens,'source':'explicit test budget'},
            serving_data_parallel_size=engine_dp, managed_residency=task=='classify',
            moe=dict(routing_policy='BALANCED',backend='triton',dispatcher='allgather_reducescatter') if moe else None),
            directory/'generation',cost_provider=cost_provider or SyntheticLayers(),host_delays_ns=host_delays_ns)
        native = None
        if vision_config is not None:
            inputs(directory, ranks=replicas*tp)
            resources = {f'pcie{rank}':dict(bandwidth_bytes_per_s=1e9,latency_ns=5) for rank in generation.ranks}
            paths = {str(rank):[f'pcie{rank}'] for rank in generation.ranks}
            native = SimAIDagBackend(SimAISimulation(BINARY),directory/'topology.txt',directory/'network.conf',
                directory/'media_backend',transfer_resources=resources)
            cast_costs = {('gpu_cast_fp32_bf16','fp32',(
                math.prod(item.grid_thw)*vision_config['in_channels']
                *vision_config['temporal_patch_size']*vision_config['patch_size']**2,1),()):100 for item in media}
            generation.media_inputs = MediaInputs(generation,cast_costs,paths)
        backend=SynchronousBackends(NativeAstraBackend(SERVING,directory/'backend',ranks=replicas*tp,configs=generation.configs),
            training_backend=native)
        generation.backend=backend
        storage=StorageLedger({'cpu:0':2**30,**{f'gpu:{rank}':generation.capacity_bytes for rank in generation.ranks}})
        if task == 'classify':
            generation.attach_storage(storage)  # RM starts asleep; residency is checked after wake.
            probe = OutcomePlan(Request('probe','g',0,prompt_tokens,0),0,'complete scoring sequence')
            with self.assertRaises(StateConflict):
                generation.prepare(Command('probe.score','score',0,('probe',),0),(probe,),{})
        for rank,view in zip(generation.ranks,generation.weight_views):
            storage.allocate(view,f'gpu:{rank}',generation.weight_bytes);storage.bind(view,view)
            if generation.static_buffer_bytes:
                static = generation.static_views[rank]
                storage.allocate(static,f'gpu:{rank}',generation.static_buffer_bytes)
                storage.bind(static,static)
        if task == 'classify':
            with self.assertRaises(StateConflict):
                generation.prepare(Command('probe.score','score',0,('probe',),0),(probe,),{})
            for rank, view in zip(generation.ranks,generation.kv_views):
                storage.allocate(view,f'gpu:{rank}',generation.kv_pool_bytes)
                storage.bind(view,view)
        generation.attach_storage(storage)
        try:
            completions=[]
            for round_id in range(2):
                outcomes=tuple(OutcomePlan(Request(f's{i}','g',round_id,prompt_tokens,round_id,media),n,'synthetic lengths')
                               for i,n in enumerate(outputs))
                role = 'score' if task == 'classify' else 'generate'
                command=Command(f'round{round_id}.{role}',role,round_id,tuple(f's{i}' for i in range(len(outputs))),round_id)
                plan,=generation.prepare(command,outcomes,{})
                admission=storage.admit(plan.execution_id,plan.memory,plan.read_views,plan.write_views,plan.completed_bindings,plan.required_devices)
                completion=generation.execute(plan,outcomes)
                storage.finish(admission,completed=True)
                completions.append(completion)
                if generation.media_inputs is not None:
                    self.assertFalse(generation.media_inputs.views)
                    self.assertEqual(storage.used('cpu:0'),0)
                    self.assertFalse(any(':media:' in view for view in storage.views))
            return generation.report(),completions
        finally:
            backend.close()

    def test_vision_tp_runs_at_media_spans_and_retains_cache_between_chunks(self):
        from postsim.cost_database import CostDatabase
        database = CostDatabase.from_path(ROOT/'profiles/estimated/cost_database.json',
                                          target_hardware=ROOT/'profiles/hardware/h200_nvl.json')
        provider = SyntheticLayers()
        provider.costs = database.costs
        architecture = json.loads((ROOT/'configs/models/architectures/qwen3_vl_8b.json').read_text())
        media = (MediaInput('video0','video',(2,2,4),((6,2),(18,2))),)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result, completed = self.run_generation(root,replicas=1,tp=2,outputs=[2,2],
                model_config=architecture['text_config'],vision_config=architecture['vision_config'],
                media=media,prompt_tokens=24,batch_tokens=16,encoder_tokens=4,cost_provider=provider)
            self.assertEqual(len(result['requests']),4)
            vision = result['vision'][0]
            self.assertEqual(vision['final_encoder_cache_bytes_per_rank'],0)
            calls = [batch for batch in vision['calls'] if batch['new_media']]
            self.assertEqual(len(calls),4)  # once per request, not per prefill chunk
            self.assertTrue(any(batch['retained_cache_bytes']>0 for batch in calls))
            self.assertEqual(sum(len(batch['released_media']) for batch in vision['calls']),4)
            self.assertEqual(vision['peak_encoder_cache_bytes_per_rank'],4*4096*2*4)
            # The second request can advance its text prefix, but cannot
            # enter its image span until the first request releases its cache.
            self.assertTrue(any(6 in batch['scheduled_tokens'].values() for batch in result['batches']))
            self.assertTrue(all(call['costs'][0]['tensor_parallel_size']==2 for call in calls))
            self.assertTrue(result['memory']['instances'][0]['static_buffer_bytes']>0)
            self.assertEqual(completed[0].end_ns,completed[1].start_ns)
            for round_id in range(2):
                # A visual batch has extra workspace/cache while running, after media upload.
                media_peak = result['media_input']['round_peak_bytes'][round_id]['gpu:0']
                self.assertGreater(result['round_peak_bytes'][round_id]['gpu:0'],media_peak)
            from chakra.schema.protobuf.et_def_pb2 import GlobalMetadata, Node, COMM_COLL_NODE
            from chakra.src.third_party.utils.protolib import decodeMessage
            counts=[]
            for path in (root/'generation/inputs/workload').rglob('llm.0.et'):
                with path.open('rb') as stream:
                    decodeMessage(stream,GlobalMetadata())
                    node=Node(); names=[]; communication=0
                    while decodeMessage(stream,node):
                        names.append(node.name)
                        communication += int(node.type==COMM_COLL_NODE and '_vision_' in node.name)
                        node=Node()
                if any('_vision_' in name for name in names):
                    counts.append(communication)
                    self.assertTrue(any('_deepstack_add_0_' in name for name in names))
            self.assertEqual(counts,[58]*4)  # 27 attention+MLP ARs, four merger ARs

    def test_classification_prefill_chunks_finish_without_policy_tokens(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result, completed = self.run_generation(root,replicas=2,tp=2,outputs=[0,0,0],
                prompt_tokens=17,batch_tokens=8,task='classify',engine_dp=2,host_delays_ns={'batch_prepare':100,'submit':20})
            self.assertEqual(result['task'],'classify')
            self.assertEqual(result['role'],'score')
            self.assertEqual(result['routing']['policy'],'least_inflight_first_tie')
            self.assertEqual(result['engine_data_parallel_size'],2)
            self.assertEqual(result['rollout_replicas'],((0,1),))
            self.assertFalse(any(batch['dummy'] or batch['engine_dp_tokens'] for batch in result['batches']))
            first = [next(batch for batch in result['batches'] if batch['instance_id']==i) for i in (0,1)]
            self.assertLess(max(batch['completion']['start_ns'] for batch in first),
                            min(batch['completion']['end_ns'] for batch in first))
            self.assertEqual(result['generated_tokens'],0)
            self.assertEqual(result['prompt_tokens'],6*17)
            self.assertEqual(len(result['requests']),6)
            self.assertTrue(all('output_tokens' not in row and 'ttft_ns' not in row for row in result['requests']))
            self.assertTrue(all(row['input_tokens']==17 and row['latency_ns']>0 for row in result['requests']))
            self.assertEqual(completed[0].end_ns,completed[1].start_ns)
            self.assertTrue(all(batch['cudagraph_mode']==0 for batch in result['batches']))
            from chakra.schema.protobuf.et_def_pb2 import GlobalMetadata, Node
            from chakra.src.third_party.utils.protolib import decodeMessage
            names = []
            for path in (root/'generation/inputs/workload').rglob('llm.0.et'):
                with path.open('rb') as stream:
                    decodeMessage(stream,GlobalMetadata())
                    node=Node()
                    while decodeMessage(stream,node):
                        names.append(node.name)
                        node=Node()
            self.assertGreater(sum('_score_head_' in name for name in names),0)
            self.assertEqual(sum(len(batch['finished_sample_ids']) for batch in result['batches']),6)
            self.assertFalse(any('_lm_head_' in name or '_sampler_' in name for name in names))
            self.assertTrue(all(memory['final_kv_used_blocks']==0 for memory in result['memory']['instances']))

    def test_estimated_ep_graphs_execute_without_reusing_tp2_curves(self):
        import yaml
        provider = SyntheticLayers()
        profile = ROOT/'profiles/estimated/communication/llmservingsim_ring.json'
        provider.communication_profile = json.loads(profile.read_text())
        provider.communication_source = str(profile)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pair, _ = self.run_generation(root/'pair',replicas=1,tp=2,outputs=[2],moe=True,
                cost_provider=provider,inherited_h200_links=True)
            self.assertEqual(pair['communication']['kind'],'calibrated_parameters')
            self.assertEqual(pair['communication']['collective_links']['all_gather']['link_bw'],42.318491)
            for engine_dp in (2,4):
                with self.subTest(ep=2*engine_dp):
                    directory = root/f'ep{2*engine_dp}'
                    hardware_file = ('h200_nvl_uniform_4gpu.json' if engine_dp == 2
                                     else 'h200_nvl_8gpu_graph_example.json')
                    graph = json.loads((ROOT/'configs/hardware'/hardware_file).read_text())['interconnect']
                    physical = {key: graph[key] for key in ('nodes','links')}
                    physical['rank_to_node'] = list(range(2*engine_dp))
                    result, completed = self.run_generation(directory,replicas=engine_dp,tp=2,
                        outputs=[2,3],moe=True,engine_dp=engine_dp,cost_provider=provider,
                        inherited_h200_links=True,physical_network=physical)
                    communication = result['communication']
                    self.assertEqual(communication['kind'],'estimated')
                    self.assertEqual(communication['rank_dimensions'],[2,engine_dp])
                    self.assertEqual(communication['collective_domain_sizes'],[2*engine_dp])
                    self.assertEqual(communication['endpoint_delay_ns'],1300)
                    self.assertEqual(len(result['requests']),4)
                    self.assertTrue(all(len(c.per_rank)==2*engine_dp for c in completed))
                    network_path = directory/'generation/inputs/network/network.yml'
                    network = yaml.safe_load(network_path.read_text())
                    self.assertNotIn('collective_networks',network)
                    self.assertEqual(network['npus_count'],[2,engine_dp])
                    self.assertEqual(network['physical_network']['rank_to_node'],list(range(2*engine_dp)))
                    for edge, original in zip(network['physical_network']['links'],graph['links']):
                        self.assertEqual({key:edge[key] for key in original},original)
                        for effective in edge['collective_overrides'].values():
                            self.assertEqual(effective['bandwidth_bytes_per_s'],original['bandwidth_bytes_per_s'])
                            self.assertEqual(effective['latency_ns'],original['latency_ns'])
                    self.assertNotIn('collective_scope',json.loads((directory/'generation/resolved_cluster.json').read_text()))

    def test_two_tp_replicas_overlap_and_preserve_each_response_across_rounds(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); outputs=[2,3,12,13]
            parallel, completions=self.run_generation(root/'parallel',replicas=2,tp=2,outputs=outputs)
            self.assertEqual(parallel['data_parallel_size'],2)
            self.assertEqual(len(parallel['requests']),8)
            self.assertEqual(sorted(r['output_tokens'] for r in parallel['requests']),sorted(outputs*2))
            self.assertEqual({r['instance_id'] for r in parallel['requests']},{0,1})
            self.assertEqual([m['ranks'] for m in parallel['memory']['instances']],[(0,1),(2,3)])
            self.assertTrue(all(m['final_kv_used_blocks']==0 for m in parallel['memory']['instances']))
            batches=[b for b in parallel['batches'] if b['command_id']=='round0.generate']
            first=[next(b for b in batches if b['instance_id']==i) for i in (0,1)]
            self.assertLess(max(b['completion']['start_ns'] for b in first),min(b['completion']['end_ns'] for b in first))
            # Independent instances do not wait at every decode batch boundary.
            ends=[{b['completion']['end_ns'] for b in batches if b['instance_id']==i} for i in (0,1)]
            self.assertNotEqual(ends[0],ends[1])
            self.assertEqual(completions[1].start_ns,completions[0].end_ns)
            for round_id in range(2):
                selected=[b for b in parallel['batches'] if b['command_id']==f'round{round_id}.generate']
                serial_work=sum(b['completion']['end_ns']-b['completion']['start_ns'] for b in selected)
                self.assertLess(completions[round_id].end_ns-completions[round_id].start_ns,serial_work)

    @unittest.skipUnless(BINARY.is_file(), 'Requires native SimAI for host transfers')
    def test_media_upload_targets_routed_tp_ranks_and_precedes_native_batches(self):
        from postsim.cost_database import CostDatabase
        database = CostDatabase.from_path(ROOT/'profiles/estimated/cost_database.json',
                                          target_hardware=ROOT/'profiles/hardware/h200_nvl.json')
        provider = SyntheticLayers()
        provider.costs = database.costs
        architecture = json.loads((ROOT/'configs/models/architectures/qwen3_vl_8b.json').read_text())
        media = (MediaInput('image','image',(1,2,2),((2,1),)),)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result, completed = self.run_generation(root,replicas=2,tp=2,outputs=[2],
                model_config=architecture['text_config'],vision_config=architecture['vision_config'],
                media=media,cost_provider=provider)
            inputs = result['media_input']
            self.assertEqual(len(inputs['records']),2)
            config = architecture['vision_config']
            pixels = 4*config['in_channels']*config['temporal_patch_size']*config['patch_size']**2
            for round_id, record in enumerate(inputs['records']):
                self.assertEqual(record['transfer_bytes'],2*(4*pixels+24))
                self.assertEqual(len(record['inputs']),2)
                instance, = {row['instance_id'] for row in record['inputs']}
                self.assertEqual({row['rank'] for row in record['inputs']},{2*instance,2*instance+1})
                self.assertTrue(all(row['bf16_bytes']==2*pixels for row in record['inputs']))
                self.assertGreater(record['end_ns'],record['start_ns'])
                batches = [batch for batch in result['batches'] if batch['command_id']==f'round{round_id}.generate']
                self.assertTrue(all(batch['start_ns']>=record['end_ns'] for batch in batches))
                self.assertEqual(completed[round_id].start_ns,record['start_ns'])
                for rank in (2*instance,2*instance+1):
                    self.assertGreater(inputs['round_peak_bytes'][round_id][f'gpu:{rank}'],
                                       result['memory']['instances'][instance]['weight_bytes'])
            self.assertIn('DP preparation barrier',inputs['scope'])

    def test_single_rank_replicas_and_idle_four_rank_replica_resume(self):
        for tp, outputs in ((1,[2,3]),(4,[2])):
            with self.subTest(tp=tp), tempfile.TemporaryDirectory() as temporary:
                report, completions = self.run_generation(Path(temporary),replicas=2,tp=tp,outputs=outputs)
                self.assertEqual(len(report['requests']),2*len(outputs))
                self.assertTrue(all(memory['final_kv_used_blocks']==0 for memory in report['memory']['instances']))
                self.assertEqual(len(completions[0].per_rank),2*tp)
                self.assertEqual(completions[0].end_ns,completions[1].start_ns)
                for completion in completions:
                    self.assertLess(completion.end_ns-completion.start_ns,1_000_000)

    def test_moe_ep_waves_include_idle_members_and_keep_all_expert_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            single, _ = self.run_generation(root/'single', replicas=1, tp=2, outputs=[2,3], moe=True)
            parallel, completions = self.run_generation(root/'parallel', replicas=2, tp=2,
                outputs=[2,7,3], moe=True, engine_dp=2)
            self.assertEqual(parallel['expert_parallel_size'], 4)
            self.assertEqual(len(parallel['requests']), 6)
            self.assertTrue(any(b['dummy'] for b in parallel['batches']))
            self.assertTrue(all(len(b['engine_dp_tokens']) == 2 for b in parallel['batches']))
            self.assertTrue(all(m['final_kv_used_blocks'] == 0 for m in parallel['memory']['instances']))
            # All E/EP experts reside, rather than top-k or this batch's active subset.
            difference = single['memory']['instances'][0]['weight_bytes'] - parallel['memory']['instances'][0]['weight_bytes']
            self.assertEqual(difference, (8//2 - 8//4) * 3 * 16 * 32 * 2)
            self.assertEqual(completions[0].end_ns, completions[1].start_ns)
            self.assertTrue(all(c.end_ns - c.start_ns < 1_000_000 for c in completions))
            from postsim.report import _inference_work
            self.assertEqual(parallel['work'], _inference_work(root/'parallel',
                {key: value for key, value in parallel.items() if key != 'work'}, 'generation'))
            self.assertEqual(set(parallel['work']['by_rank']), {'0', '1', '2', '3'})

    def test_separate_moe_servers_scope_ep_to_their_own_group(self):
        with tempfile.TemporaryDirectory() as temporary:
            report, completions = self.run_generation(Path(temporary),replicas=4,tp=1,
                outputs=[2,7,3,4],moe=True,engine_dp=2)
            self.assertEqual(report['rollout_replicas'], ((0,1),(2,3)))
            self.assertEqual(len(report['requests']),8)
            self.assertTrue(all(len(c.per_rank)==4 for c in completions))
            self.assertTrue(all(c.end_ns-c.start_ns<1_000_000 for c in completions))
            from chakra.schema.protobuf.et_def_pb2 import GlobalMetadata, Node, COMM_COLL_NODE, ALL_GATHER, REDUCE_SCATTER
            from chakra.src.third_party.utils.protolib import decodeMessage
            path = next(p for p in (Path(temporary)/'generation/inputs/workload').rglob('llm.0.et')
                        if p.parent.name != 'event_handler')
            collectives = []
            with path.open('rb') as stream:
                decodeMessage(stream, GlobalMetadata())
                node = Node()
                while decodeMessage(stream, node):
                    if node.type == COMM_COLL_NODE:
                        attrs = {a.name:a for a in node.attr}
                        self.assertEqual(tuple(attrs['involved_dim'].bool_list.values),(False,True,False))
                        collectives.append(attrs['comm_type'].int64_val)
                    node = Node()
            self.assertEqual(collectives,[ALL_GATHER]*3+[REDUCE_SCATTER])

    def test_moe_tp_shards_every_expert_without_expert_parallelism(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ep, _ = self.run_generation(root/'ep',replicas=2,tp=2,outputs=[2,4],moe=True,engine_dp=2)
            tp, completed = self.run_generation(root/'tp',replicas=2,tp=2,outputs=[2,4],moe=True,
                engine_dp=2,enable_ep=False)
            self.assertEqual(tp['expert_parallel_size'],1)
            difference = tp['memory']['instances'][0]['weight_bytes'] - ep['memory']['instances'][0]['weight_bytes']
            self.assertEqual(difference,(8//2 - 8//4)*3*16*32*2)
            self.assertEqual(len(tp['requests']),4)
            self.assertTrue(all(c.end_ns-c.start_ns<1_000_000 for c in completed))
