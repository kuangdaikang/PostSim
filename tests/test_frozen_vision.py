"""Frozen vision work and storage boundaries, without GPU execution."""
from copy import deepcopy
import unittest

from fixtures import CONTROL_PRESETS_NS, small_source
from postsim.contracts import Command, GeneratedSample, Request
from postsim.frozen_components import frozen_vision_states, vision_input_work
from postsim.preparation import add_fsdp_preparation
from postsim.policy import FSDP2ForwardModel
from postsim.state import StorageLedger
from postsim.training import FSDP2OperatorWorkload, FSDP2TrainingModel
from postsim.training_state import Qwen3ActivationBudget, merge_states
from postsim.vision import vision_graph, vision_layout


def source_with_vision():
    source = small_source()
    source['transfer_paths'] = {'0':['pcie0'], '1':['pcie1']}
    source['model']['vision_config'] = dict(depth=3,hidden_size=16,intermediate_size=32,num_heads=2,hidden_act='gelu_pytorch_tanh',
        patch_size=2,temporal_patch_size=2,spatial_merge_size=2,in_channels=3,out_hidden_size=16,
        num_position_embeddings=16,deepstack_visual_indexes=[0])
    def tensor(name):
        return dict(name=name,trainable=False,shape=[16,16],shard_shape=[8,16],local_shapes=[[8,16],[8,16]])
    for name in ['model.visual.pos_embed',*[f'model.visual.blocks.{i}' for i in range(3)]]:
        source['model']['units'].append(dict(name=name,parameters=1,numel=256,shard_numel=128,
            local_numel=[128,128],tensors=[tensor(name+'.weight')]))
    root = next(u for u in source['model']['units'] if u['name']=='root')
    root['tensors'].append(tensor('model.visual.patch_embed.weight'))
    root.update(parameters=root['parameters']+1,numel=root['numel']+256,shard_numel=root['shard_numel']+128,
                local_numel=[n+128 for n in root['local_numel']])
    for rank in source['steps'][0]['ranks']:
        for batch in rank['micro_batches']:
            batch['media']=[dict(media_id='i',kind='image',grid_thw=[1,2,2],token_spans=[[0,1]]),
                            dict(media_id='v',kind='video',grid_thw=[1,2,2],token_spans=[[1,1]])]
    return source


class FrozenVisionTests(unittest.TestCase):
    def test_forward_media_transfers_are_distinct_from_reference_parameter_copies(self):
        source=source_with_vision()
        source['settings']['analytic_transfers']=True
        source['forwards']=[dict(round_id=0,role=role,ranks=deepcopy(source['steps'][0]['ranks']))
                            for role in ('old_log_prob','reference')]
        work=FSDP2OperatorWorkload(source)
        samples={s:GeneratedSample(Request(s,'g',0,4,0),batch['tokens']-4,'synthetic')
                 for rank in source['steps'][0]['ranks'] for batch in rank['micro_batches'] for s in batch['sample_ids']}
        for role in ('old_log_prob','reference'):
            tasks=work.forward_tasks(0,role)
            costs={t.cost_key:100 for t in tasks if t.kind=='compute'}
            model=FSDP2ForwardModel(work,costs,'synthetic',role=role,
                preparation_delays_ns=CONTROL_PRESETS_NS['preparation'])
            plan=model.prepare(Command(role,role,0,tuple(samples),0),(),samples)[0]
            uploads=[op for op in plan.operations if op.operation_id.endswith('/vision/input/h2d')]
            self.assertEqual(len(uploads),4)
            self.assertTrue(all(op.kind=='transfer' and op.memory_bytes==816 for op in uploads))
            ledger=StorageLedger({'gpu:0':10**8,'gpu:1':10**8,'cpu:0':10**8})
            allocations=model.parameter_allocations() if role=='reference' else model.layout.parameter_allocations()
            for a in allocations:
                ledger.allocate(a['id'],a['device'],a['bytes'])
                for view in a['views']: ledger.bind(view,a['id'])
            for op in plan.operations:
                state=op.state
                if state:
                    admission=ledger.admit(op.operation_id,state.memory,state.read_views,state.write_views,state.completed_bindings,
                        state.required_devices,state.completed_aliases,state.released_views)
                    ledger.finish(admission,completed=True)
            self.assertTrue(all(':parameter:' in view for view in ledger.views))

    def test_wrapped_frozen_frontend_has_compute_gathers_but_no_optimizer_or_gradients(self):
        source=source_with_vision()
        work=FSDP2OperatorWorkload(source)
        tasks=work.tasks(0)
        first=[t for t in tasks if t.rank==0 and '/micro0/' in t.task_id]
        budget=vision_input_work(source['steps'][0]['ranks'][0]['micro_batches'][0],source['model']['vision_config'])
        upload=next(t for t in first if t.task_id.endswith('/vision/input/h2d'))
        cast=next(t for t in first if t.task_id.endswith('/vision/input/cast'))
        self.assertEqual(upload.memory_bytes,2*4*24*4+2*24)
        self.assertEqual(cast.shape,(budget['pixel_elements'],2))
        self.assertEqual(cast.depends_on,(upload.task_id,))
        self.assertEqual(upload.transfer_path,('pcie0',))
        self.assertLess(first.index(cast),next(i for i,t in enumerate(first) if t.kernel=='embedding'))
        self.assertLess(next(i for i,t in enumerate(first) if t.kernel=='embedding'),
                        next(i for i,t in enumerate(first) if t.vision_metadata and 'operator' in t.vision_metadata))
        self.assertEqual(sum(t.kind=='all_gather' and t.unit=='model.visual.pos_embed' for t in first),2)
        self.assertFalse(any(t.phase=='backward' and t.unit.startswith('model.visual.') for t in tasks))
        self.assertEqual(next(t for t in tasks if t.task_id.endswith('/root/backward/reduce_scatter')).communication_bytes,16*4)
        self.assertEqual(next(t for t in tasks if t.kernel=='adamw').shape,(1692,14))
        visual_tasks=[t for t in tasks if t.vision_metadata and 'operator' in t.vision_metadata]
        self.assertTrue(all(t.shape and t.kernel!='frozen_vision' for t in visual_tasks))
        self.assertTrue(any(t.kernel=='gemm_nt_bias' for t in visual_tasks))
        self.assertTrue(any(t.kernel=='torch/flash_attention_varlen_noncausal' for t in visual_tasks))
        # Execute node storage actions in dependency-valid insertion order.
        model=FSDP2TrainingModel(work,{},'synthetic storage check')
        layout=model.layout
        ledger=StorageLedger({'gpu:0':10**8,'gpu:1':10**8})
        for a in layout.parameter_allocations():
            ledger.allocate(a['id'],a['device'],a['bytes'])
            for view in a['views']: ledger.bind(view,a['id'])
        weights,buffers=layout.weight_states(tasks),layout.gradient_buffer_states(tasks)
        activations=Qwen3ActivationBudget(source).states(tasks,training=True)
        features=frozen_vision_states(tasks,training=True)
        self.assertEqual(features[upload.task_id].memory[0][2],budget['fp32_bytes'])
        self.assertEqual(features[cast.task_id].memory[0][2],budget['bf16_bytes'])
        self.assertIn(upload.task_id+':fp32_pixels',features[cast.task_id].released_views)
        self.assertFalse(any(view.endswith(':vision_input') for state in features.values() for view,_,_ in state.memory))
        operations=work.bind_costs(tasks,{t.cost_key:100 for t in tasks if t.kind=='compute'})
        prepared=add_fsdp_preparation(tasks,operations,CONTROL_PRESETS_NS['preparation'])
        self.assertTrue(any(op.operation_id==upload.task_id+'/operator_submit' for op in prepared))
        self.assertFalse(any(op.operation_id==upload.task_id+'/reference_copy_prepare' for op in prepared))
        pending,gradients={},set()
        for t in tasks:
            state=merge_states(model._state(t,pending,gradients),weights.get(t.task_id),buffers.get(t.task_id),
                               activations.get(t.task_id),features.get(t.task_id))
            if state:
                admission=ledger.admit(t.task_id,state.memory,state.read_views,state.write_views,state.completed_bindings,
                    state.required_devices,state.completed_aliases,state.released_views)
                ledger.finish(admission,completed=True)
        self.assertTrue(all(':parameter:' in v or ':exp_avg' in v for v in ledger.views))
        self.assertFalse(any('visual' in v and ':exp_avg' in v for v in ledger.views))
        # Vision TP shards projections, while patch/position and output features remain replicated.
        config=source['model']['vision_config']
        full=vision_graph(config,[[1,4,4]])
        tp=vision_graph(config,[[1,4,4]],tp=2)
        self.assertLess(full['static_bytes']//2,tp['static_bytes'])
        self.assertLess(tp['static_bytes'],full['static_bytes'])
        self.assertEqual(tp['output_bytes'],full['output_bytes'])
        self.assertEqual(tp['static_bytes'],vision_layout(config,tp=2)['static_bytes'])
        self.assertTrue(any(op.all_reduce_bytes for op in tp['operators']))

        checkpoint=deepcopy(source)
        checkpoint['settings']['gradient_checkpointing']=True
        repeated=FSDP2OperatorWorkload(checkpoint).tasks(0)
        self.assertEqual(sum(t.task_id.endswith('/vision/input/h2d') for t in repeated),
                         sum(len(r['micro_batches']) for r in source['steps'][0]['ranks']))
        text_only=deepcopy(source)
        for rank in text_only['steps'][0]['ranks']:
            for batch in rank['micro_batches']: batch['media']=[]
        dummy_work=FSDP2OperatorWorkload(text_only)
        dummy=dummy_work.tasks(0)
        self.assertFalse(any('/vision/input/' in t.task_id for t in dummy))
        self.assertTrue(any(t.vision_metadata and 'operator' in t.vision_metadata for t in dummy))
        self.assertTrue(any(t.kernel=='torch/zero' for t in dummy))
        dummy_model=FSDP2TrainingModel(dummy_work,{},'dummy storage check')
        ledger=StorageLedger({'gpu:0':10**8,'gpu:1':10**8})
        for allocation in dummy_model.layout.parameter_allocations():
            ledger.allocate(allocation['id'],allocation['device'],allocation['bytes'])
            for view in allocation['views']: ledger.bind(view,allocation['id'])
        weights=dummy_model.layout.weight_states(dummy)
        buffers=dummy_model.layout.gradient_buffer_states(dummy)
        activations=Qwen3ActivationBudget(text_only).states(dummy,training=True)
        features=frozen_vision_states(dummy,training=True)
        pending,gradients={},set()
        for task in dummy:
            state=merge_states(dummy_model._state(task,pending,gradients),weights.get(task.task_id),
                buffers.get(task.task_id),activations.get(task.task_id),features.get(task.task_id))
            if state:
                admission=ledger.admit(task.task_id,state.memory,state.read_views,state.write_views,
                    state.completed_bindings,state.required_devices,state.completed_aliases,state.released_views)
                ledger.finish(admission,completed=True)
        self.assertTrue(all(':parameter:' in view or ':exp_avg' in view for view in ledger.views))
