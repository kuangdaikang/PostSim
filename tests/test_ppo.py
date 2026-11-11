"""Synchronous PPO mechanism checks; synthetic costs, real native execution."""
from collections import defaultdict
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from fixtures import ASTRA, BINARY, CONTROL_PRESETS_NS, SERVING, add_forwards, inputs, publication_source
from postsim.backends.astra import NativeAstraBackend
from postsim.backends.simai import SimAISimulation
from postsim.backends.simai_dag import SimAIDagBackend
from postsim.backends.synchronous import SynchronousBackends
from postsim.contracts import ExecutionPlan, Operation
from postsim.errors import CoverageMissing
from postsim.models import RoleModels
from postsim.policy import FSDP2ForwardModel, SyncControllerRoles
from postsim.publication import FSDP2PublicationModel, Qwen3TPWeightLayout, RolloutResidency, RolloutSleepModel, TransitionCosts
from postsim.runner import Simulator
from postsim.training import FSDP2OperatorWorkload, FSDP2TrainingModel
from postsim.training_state import FSDP2StorageLayout
from postsim.workload import Workload


def sources():
    actor = publication_source()
    actor['algorithm'] = 'ppo'
    actor['steps'].append(deepcopy(actor['steps'][0]) | {'round_id': 1})
    add_forwards(actor)
    critic = deepcopy(actor)
    critic['component'] = 'critic'
    del critic['publication']
    critic['model']['units'] = [u for u in critic['model']['units'] if u['name'] != 'lm_head']
    critic['model']['head'] = dict(kind='value', name='score', unit='root', out_features=1, bias=True)
    root = next(u for u in critic['model']['units'] if u['name'] == 'root')
    root['tensors'] += [dict(name='score.weight', shape=(1,16), shard_shape=(1,16),
                            local_shapes=[(1,16),(0,16)]),
                        dict(name='score.bias', shape=(1,), shard_shape=(1,), local_shapes=[(1,),(0,)])]
    root.update(parameters=3, numel=33, shard_numel=25, local_numel=[25,8])
    critic['settings'].update(use_kl_loss=False, temperature=1, logprob_kernel=None)
    critic['forwards'] = [deepcopy(f) | {'role': 'values'} for f in critic['forwards'] if f['role']=='old_log_prob']
    # Independent critic minibatches: two critic updates for each actor update.
    critic['steps'] = [dict(round_id=step['round_id'], epoch_id=0, minibatch_id=micro,
        ranks=[dict(rank=r['rank'], sample_ids=r['micro_batches'][micro]['sample_ids'],
                    micro_batches=[r['micro_batches'][micro]]) for r in step['ranks']])
        for step in critic['steps'] for micro in range(2)]
    return actor, critic


class CriticWorkTests(unittest.TestCase):
    def test_value_head_work_and_logical_shards_are_independent_from_padding(self):
        actor, critic = sources()
        work = FSDP2OperatorWorkload(critic)
        tasks = work.tasks(0)
        self.assertEqual({t.kernel for t in tasks} & {'value_loss','value_loss_backward','gemm_nt_bias','value_bias_backward'},
                         {'value_loss','value_loss_backward','gemm_nt_bias','value_bias_backward'})
        self.assertFalse(any(t.kernel.startswith(('grpo_', 'flash_cross_entropy', 'entropy_')) for t in tasks))
        self.assertEqual([t.communication_bytes for t in tasks if t.task_id.endswith('micro0/root/gather')], [50,50])
        self.assertEqual([t.communication_bytes for t in tasks if t.task_id.endswith('micro0/root/backward/reduce_scatter')], [200,200])
        self.assertEqual(next(t for t in tasks if t.kernel=='gemm_nt_bias').shape, (8,1,16))
        self.assertEqual(next(t for t in tasks if t.kernel=='value_loss').shape, (1,4))
        layout = FSDP2StorageLayout(critic)
        reservations = [layout.optimizer_reservation(rank,'test')[0] for rank in range(2)]
        head = [[item[2] for item in entries if ':score.' in item[0]] for entries in reservations]
        self.assertEqual(head, [[64,64,4,4],[0,0,0,0]])
        self.assertTrue(all(a['id'].startswith('critic:') for a in layout.parameter_allocations()))
        with self.assertRaises(CoverageMissing):
            work.operations(0, {t.cost_key:100 for t in tasks if t.kind=='compute' and t.kernel!='value_loss'})


@unittest.skipUnless(BINARY.is_file() and ASTRA.is_file() and importlib.util.find_spec('chakra'),
                     'Requires native SimAI and serving ASTRA')
class PPONativeTests(unittest.TestCase):
    def test_two_rounds_keep_actor_critic_versions_states_and_order_independent(self):
        self._check_two_rounds(critic_warmup=0)

    def test_critic_warmup_keeps_forwards_and_publication_without_actor_update(self):
        self._check_two_rounds(critic_warmup=2)

    def _check_two_rounds(self, *, critic_warmup):
        actor_source, critic_source = sources()
        actor_source['steps'] = [step for step in actor_source['steps']
                                 if step['round_id'] + 1 >= critic_warmup]
        work, critic_work = map(FSDP2OperatorWorkload, (actor_source, critic_source))
        costs = defaultdict(lambda: 100)  # Explicit synthetic compute, never a formal fallback.
        preparation, role_io = (CONTROL_PRESETS_NS[k] for k in ('preparation','role_io'))
        actor = FSDP2TrainingModel(work,costs,'synthetic',preparation_delays_ns=preparation,role_io_delays_ns=role_io)
        critic = FSDP2TrainingModel(critic_work,costs,'synthetic',preparation_delays_ns=preparation,role_io_delays_ns=role_io)
        old = FSDP2ForwardModel(work,costs,'synthetic',role='old_log_prob',preparation_delays_ns=preparation,role_io_delays_ns=role_io)
        ref = FSDP2ForwardModel(work,costs,'synthetic',role='reference',preparation_delays_ns=preparation,role_io_delays_ns=role_io)
        values = FSDP2ForwardModel(critic_work,costs,'synthetic',role='values',preparation_delays_ns=preparation,role_io_delays_ns=role_io)
        transitions = TransitionCosts(CONTROL_PRESETS_NS['management'], 'generic presets')
        residency = RolloutResidency((0,1),Qwen3TPWeightLayout(actor_source,2).weight_bytes,40000)
        publication = FSDP2PublicationModel(actor_source,costs,'synthetic',residency=residency,
            transition_costs=transitions,operator_submit_ns=CONTROL_PRESETS_NS['management']['publication_parameter_submit'])
        samples = [dict(sample_id=f'r{r}m{m}',group_id=f's{r}{m}',prompt_tokens=4,output_tokens=n-4)
                   for r in range(2) for m,n in enumerate((8,12))]
        entry = dict(samples=samples,training=dict(epochs=[[[s['sample_id'] for s in samples]]]))
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary); inputs(output,ranks=2)
            native=SimAIDagBackend(SimAISimulation(BINARY, network_backend='flowsim'),output/'topology.txt',output/'network.conf',output/'training')
            backend=SynchronousBackends(NativeAstraBackend(SERVING,output/'backend',ranks=2),training_backend=native)
            class GenerationFixture:
                def prepare(self,command,outcomes,samples):
                    return (ExecutionPlan(command,tuple(Operation(f'{command.command_id}:r{r}','compute',r,1000) for r in (0,1)),
                        (),(*residency.weight_views,*residency.kv_views),(),'synthetic generation'),)
            controller=SyncControllerRoles(backend,CONTROL_PRESETS_NS['advantage'],algorithm='ppo',
                score_ns=CONTROL_PRESETS_NS['rule_score'],
                cpu_memory_bandwidth_bytes_per_s=100e9,submission_ns=preparation['operator_submit'])
            config=dict(scope='Synthetic-cost PPO state and dependency validation',limitations=['Not GPU accuracy'],
                workflow=dict(algorithm='ppo',reference=True,rollout_sleep=True,critic_steps=critic_source['steps'],
                              critic_warmup=critic_warmup),
                storage=dict(capacities={'gpu:0':200000,'gpu:1':200000,'cpu:0':200000},allocations=[
                    *actor.layout.parameter_allocations(),*critic.layout.parameter_allocations(),*ref.parameter_allocations(),*residency.initial_allocations()]))
            models=RoleModels(dict(generate=GenerationFixture(),sleep=RolloutSleepModel(residency,transitions),old_log_prob=old,
                reference=ref,values=values,update_critic=critic,update=actor,publish=publication))
            simulator=Simulator(config,backend,Workload([entry,entry],algorithm='ppo'),models,
                role_executors={'score':controller,'advantage':controller})
            summary=simulator.run(output)
            self.assertEqual(summary['status'],'completed',summary['diagnosis'])
            actor_versions = [int(round_id + 1 >= critic_warmup) for round_id in range(2)]
            actor_updates = sum(actor_versions)
            self.assertEqual((summary['versions']['training_version'],summary['versions']['critic_version'],summary['versions']['published_version']),
                             (actor_updates,4,actor_updates))
            completed=[e for e in simulator.events if e['event']=='completed']
            order=['generate','sleep','score','old_log_prob','reference','values','advantage','update_critic','update','publish']
            round_orders = [[role for role in order if role != 'update' or actor_versions[r]] for r in range(2)]
            self.assertEqual([e['command']['role'] for e in completed],sum(round_orders,[]))
            self.assertEqual([e['command']['input_version'] for e in completed if e['command']['role']=='values'],[0,2])
            self.assertEqual([e['command']['input_version'] for e in completed if e['command']['role']=='publish'],
                             [sum(actor_versions[:r+1]) for r in range(2)])
            self.assertEqual([e['component'] for e in summary['versions']['updates']],
                             sum([['critic','critic']+(['actor'] if actor_versions[r] else []) for r in range(2)],[]))
            if critic_warmup > 1:
                first_publish = next(e for e in completed if e['command']['role']=='publish')
                self.assertFalse(any(v.startswith('actor:') and ':exp_avg:' in v for v in first_publish['storage']['views']))
            self.assertTrue(any(v.startswith('actor:') and ':exp_avg:' in v for v in simulator.storage.views))
            self.assertTrue(any(v.startswith('critic:') and ':exp_avg:' in v for v in simulator.storage.views))
            self.assertFalse(any(a.readers or a.writer for a in simulator.storage.allocations.values()))
            gae=controller.report()['gae']
            self.assertEqual(len(gae),2)
            self.assertEqual(backend.now_ns,native.now_ns+backend.event_backend.now_ns
                +2*(CONTROL_PRESETS_NS['rule_score']+CONTROL_PRESETS_NS['advantage'])+sum(e['duration_ns'] for e in gae))
            report=json.loads((output/'report.json').read_text())
            self.assertEqual(report['key_metrics']['algorithm'],'ppo')
            self.assertEqual(report['work']['controller']['gae_returns'],gae)
            for round_id in range(2):
                self.assertEqual(list(report['timing']['rounds'][round_id]['phase_s']),round_orders[round_id])
            self.assertNotIn('reward',json.dumps(simulator.events))
