"""Cost preflight must cover all actual rank-local shapes without execution DAGs."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from fixtures import add_forwards, small_source
from postsim.costs import OperatorCostTable
from postsim.megatron import MegatronOperatorWorkload
from postsim.megatron_state import parameter_layout
from postsim.training import FSDP2OperatorWorkload
from test_frozen_vision import source_with_vision
from test_megatron import source as megatron_source
from test_ppo import sources as ppo_sources


def expanded_keys(work):
    keys = {}
    for index in range(len(work.source['steps'])):
        keys.update(dict.fromkeys(task.cost_key for task in work.tasks(index) if task.kind == 'compute'))
    for row in work.source['forwards']:
        keys.update(dict.fromkeys(task.cost_key for task in work.forward_tasks(row['round_id'], row['role'])
                                  if task.kind == 'compute'))
    return tuple(keys)


class CostPrecheckTests(unittest.TestCase):
    def test_descriptors_match_full_dags_for_rank_batch_and_precision_variants(self):
        fsdp = add_forwards(small_source())
        fsdp['settings'].update(portable_costs=True, analytic_transfers=True)
        fsdp['transfer_paths'] = {'0': ['pcie0'], '1': ['pcie1']}
        fsdp['steps'][0]['ranks'][1]['micro_batches'][1].update(
            tokens=16, sequence_lengths=[7, 9], sample_ids=['a', 'b'], response_tokens=8)
        deferred = deepcopy(fsdp)
        deferred['settings']['defer_gradient_sync'] = True
        for entry in deferred['steps'][0]['ranks']:
            entry['micro_batches'][0]['sync_gradients'] = False
        visual_fsdp = add_forwards(source_with_vision())
        uniform = megatron_source(True)
        for row in uniform['steps'] + uniform['forwards']:
            for entry in row['ranks']:
                for batch in entry['micro_batches']:
                    batch.update(tokens=8, execution_tokens=8, sequence_lengths=[8], execution_lengths=[8])
        low_precision = megatron_source(True)
        low_precision['settings']['precision_aware_optimizer'] = True
        low_precision['settings']['state_dtypes'].update(gradient='bf16', exp_avg='bf16', exp_avg_sq='bf16')
        visual_megatron = megatron_source(False)
        visual_megatron['model'].update(model_type='qwen3_vl', vision_config=dict(
            hidden_size=8, intermediate_size=16, depth=1, num_heads=2, hidden_act='gelu_pytorch_tanh',
            out_hidden_size=16, spatial_merge_size=2, temporal_patch_size=2, patch_size=2,
            in_channels=3, num_position_embeddings=16, deepstack_visual_indexes=[0]),
            vision_parameters=[dict(name='model.visual.patch_embed.proj.weight', shape=[8, 3, 2, 2, 2], tp_axis=None)])
        visual_megatron['model'].update(parameter_layout(visual_megatron['model'], visual_megatron['parallel']))
        visual_megatron['transfer_paths'] = {str(rank): [f'pcie{rank}'] for rank in range(4)}
        visual_megatron['settings']['gradient_checkpointing'] = True
        for row in visual_megatron['steps'] + visual_megatron['forwards']:
            for entry in row['ranks']:
                for batch in entry['micro_batches']:
                    batch.update(media=[dict(media_id='image', kind='image', grid_thw=[1, 4, 4], token_spans=[[2, 4]])],
                                 visual_token_spans=[[2, 4]])
        critic = megatron_source(False)
        critic['component'] = 'critic'
        critic['model']['head'] = dict(kind='value', bias=False)
        critic['model'].update(parameter_layout(critic['model'], critic['parallel']))
        for row in critic['forwards']:
            row['role'] = 'values'
        cases = [('fsdp', fsdp), ('deferred', deferred), ('visual_fsdp', visual_fsdp),
                 ('fsdp_critic', ppo_sources()[1]),
                 ('dense', megatron_source(False)), ('ragged_ep', megatron_source(True)),
                 ('uniform_ep', uniform), ('low_precision', low_precision),
                 ('visual_megatron', visual_megatron), ('critic', critic)]
        for name, data in cases:
            with self.subTest(name=name):
                cls = FSDP2OperatorWorkload if data['engine'] == 'fsdp2' else MegatronOperatorWorkload
                work = cls(data)
                expected = expanded_keys(work)
                with patch.object(work, 'tasks', side_effect=AssertionError('preflight built a training DAG')), \
                     patch.object(work, 'forward_tasks', side_effect=AssertionError('preflight built a forward DAG')):
                    actual = work.cost_keys()
                self.assertEqual(set(actual), set(expected))
                entries = [dict(kernel=key[0], dtype=key[1], shape=key[2], sequence_lengths=key[3],
                                duration_ns=100, source='synthetic') for key in expected[:-1]]
                costs = OperatorCostTable('synthetic', entries)
                previous = costs.coverage_keys(expected)
                current = costs.coverage_keys(actual)
                def description(row):
                    return row['kernel'], row['dtype'], tuple(row['shape']), tuple(row['sequence_lengths'])
                self.assertEqual({description(row) for row in previous['missing']},
                                 {description(row) for row in current['missing']})
                self.assertEqual(len(previous['covered']), len(current['covered']))
                if data['engine'] == 'megatron' and data['model']['experts']:
                    for row in data['steps'] + data['forwards']:
                        for micro in range(len(row['ranks'][0]['micro_batches'])):
                            batches = {rank: entry['micro_batches'][micro]
                                       for entry in row['ranks'] for rank in entry['physical_ranks']}
                            for group in {data['parallel']['by_rank'][str(rank)]['ep'] for rank in batches}:
                                routes = work._cost_routing(group, batches)
                                for rank, route in routes.items():
                                    old = work._routing(row['ranks'], micro, rank)
                                    for field in ('local_assignments', 'received', 'expert_tokens'):
                                        self.assertEqual(route[field], old[field])


if __name__ == '__main__':
    unittest.main()
