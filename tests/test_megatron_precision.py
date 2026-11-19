"""State bytes, precision transitions and reference tensor offload."""
import unittest

from postsim.costs import PortableOperatorCosts
from postsim.cost_database import CostDatabase
from postsim.hardware import GPUHardware
from postsim.megatron import MegatronOperatorWorkload
from postsim.megatron_state import MegatronStorageLayout, parameter_layout
from postsim.operator_work import operator_work
from postsim.state import StorageLedger
from test_megatron import source
from test_portable_costs import BASE, measured_table
from fixtures import ROOT


def ancestors(tasks, identifier):
    nodes = {task.task_id: task for task in tasks}
    result, pending = set(), list(nodes[identifier].depends_on)
    while pending:
        parent = pending.pop()
        if parent not in result:
            result.add(parent)
            pending.extend(nodes[parent].depends_on)
    return result


class MegatronPrecisionTests(unittest.TestCase):
    def test_fp32_outputs_keep_bf16_heads_and_local_critic_casts(self):
        for value in (False, True):
            data = source(False)
            if value:
                data['model']['head']['kind'] = 'value'
                data['model'].update(parameter_layout(data['model'], data['parallel']))
            tasks = MegatronOperatorWorkload(data).tasks(0)
            nodes = {t.task_id: t for t in tasks}
            outputs = [t for t in tasks if t.task_id.endswith('/head_output_cast')]
            self.assertTrue(outputs)
            for cast in outputs:
                prefix = cast.task_id.rsplit('/', 1)[0]
                head = nodes[prefix + '/head']
                back = nodes[prefix + '/head_gradient_cast']
                self.assertEqual(head.dtype, 'bf16')
                self.assertEqual(cast.cost_key[:2], ('gradient_cast_bf16_fp32', 'fp32'))
                self.assertEqual(back.cost_key, ('gpu_cast_fp32_bf16', 'fp32', (*cast.shape, 1), ()))
                self.assertEqual(cast.shape[0], head.shape[0] * head.shape[1])
                if value:
                    self.assertIn(cast.task_id, ancestors(tasks, prefix + '/values_gather'))
            self.assertTrue(all(t.dtype == 'fp32' for t in tasks if t.kernel in (
                'temperature_scale', 'vocab_parallel_cross_entropy', 'vocab_parallel_cross_entropy_backward')))

    def test_catalog_covers_low_precision_moe_and_reference(self):
        data = source(True)
        data['settings'].update(grad_reduce_in_fp32=False, precision_aware_optimizer=True, reference_param_offload=True)
        data['settings']['state_dtypes'].update(gradient='bf16', exp_avg='bf16', exp_avg_sq='bf16')
        data['transfer_paths'] = {str(rank): [f'pcie{rank}'] for rank in range(4)}
        work = MegatronOperatorWorkload(data)
        database = CostDatabase.from_path(ROOT/'profiles/estimated/cost_database.json',
            target_hardware=ROOT/'profiles/hardware/h200_nvl.json')
        coverage = database.costs.coverage((*work.tasks(0), *work.forward_tasks(0, 'reference')))
        self.assertTrue(coverage['covered'])
        self.assertEqual(coverage['missing'], [])
        self.assertTrue(all(row['duration_ns'] > 0 for row in coverage['covered']))

    def test_gradient_messages_and_master_cast_follow_storage_precision(self):
        full = MegatronOperatorWorkload(source(True)).tasks(0)
        data = source(True)
        data['settings'].update(grad_reduce_in_fp32=False, precision_aware_optimizer=True)
        data['settings']['state_dtypes'].update(gradient='bf16', exp_avg='bf16', exp_avg_sq='bf16')
        work = MegatronOperatorWorkload(data)
        tasks = work.tasks(0)
        full_grad = {t.task_id: t for t in full if '/grad_sync/' in t.task_id or t.task_id.endswith('/sequence_parameter_grads')}
        for task in tasks:
            if task.task_id in full_grad:
                self.assertEqual(task.communication_bytes * 2, full_grad[task.task_id].communication_bytes)
        for task in (t for t in tasks if t.kernel == 'adamw'):
            count, parameters = task.shape[:2]
            self.assertEqual(task.shape[2:], (2, 2, 2))
            actual = operator_work(task.cost_key)
            self.assertEqual(actual.compute_path, 'fp32')
            self.assertEqual(actual.memory_bytes, 18 * count + 4 * parameters)
            self.assertIn(task.task_id.rsplit('/', 1)[0] + '/master_init', ancestors(tasks, task.task_id))
        casts = [t for t in tasks if t.task_id.endswith('/optimizer/cast')]
        self.assertTrue(all(t.state.read_views and t.state.write_views for t in casts))
        self.assertTrue(all(t.dtype == 'bf16' for t in tasks if t.kernel == 'gradient_zero'))

    def test_reference_tensor_transfers_move_storage_between_host_and_gpu(self):
        data = source(True)
        data['settings']['reference_param_offload'] = True
        data['transfer_paths'] = {str(rank): [f'pcie{rank}'] for rank in range(4)}
        work = MegatronOperatorWorkload(data)
        layout = MegatronStorageLayout(data, reference=True)
        ledger = StorageLedger({'cpu:0': 10**8, **{f'gpu:{r}': 10**8 for r in range(4)}})
        for allocation in layout.parameter_allocations():
            ledger.allocate(allocation['id'], allocation['device'], allocation['bytes'])
            for view in allocation['views']:
                ledger.bind(view, allocation['id'])
        cpu_bytes = ledger.used('cpu:0')
        for round_id in (0, 1):
            tasks = work.forward_tasks(round_id, 'reference')
            for rank in range(4):
                local = [t for t in tasks if t.rank == rank]
                copies = {direction: [t for t in local if t.kind == 'transfer'
                    and f'/reference/{direction}/parameter' in t.task_id] for direction in ('load', 'unload')}
                for direction, rows in copies.items():
                    self.assertGreater(len(rows), 1)
                    self.assertEqual(sum(t.memory_bytes for t in rows), layout.parameter_bytes(rank))
                    self.assertTrue(all(t.transfer_path == (f'pcie{rank}',) for t in rows))
                self.assertEqual([t.memory_bytes for t in copies['load']], [t.memory_bytes for t in copies['unload']])
                self.assertTrue({t.task_id for t in local if t.kind == 'compute'} <=
                                ancestors(local, copies['unload'][-1].task_id))
            for task in tasks:
                state = task.state
                if state:
                    lease = ledger.admit(task.task_id, state.memory, state.read_views, state.write_views,
                        state.completed_bindings, state.required_devices, state.completed_aliases, state.released_views)
                    ledger.finish(lease, completed=True)
                    if task.kind == 'transfer' and '/reference/load/' in task.task_id and state.completed_aliases:
                        self.assertEqual(ledger.used('cpu:0'), cpu_bytes - layout.parameter_bytes(task.rank))
            self.assertEqual(ledger.used('cpu:0'), cpu_bytes)
            self.assertTrue(all(ledger.used(f'gpu:{rank}') == 0 for rank in range(4)))

    def test_precision_and_hardware_scaling_preserve_optimizer_arithmetic(self):
        keys = [(kernel, 'fp32', (count, 8), ()) for kernel in ('adamw', 'grad_norm', 'grad_clip')
                for count in (2048, 4096, 8192)]
        keys += [('gemm_nt', 'bf16', (n, n, n), ()) for n in (128, 256, 512)]
        target = GPUHardware('target', 50e9, {'bf16_tensor': 1e15, 'fp32': 0.5e12})
        costs = PortableOperatorCosts(measured_table(keys), baseline_hardware=BASE, target_hardware=target)
        for key in [('adamw', 'fp32', (4096, 8, 2, 2, 2), ()),
                    ('grad_norm', 'bf16', (4096, 8), ()), ('grad_clip', 'bf16', (4096, 8), ()),
                    ('gemm_nt', 'fp32', (256, 256, 256), ())]:
            result = costs.lookup(key)
            actual = operator_work(key)
            self.assertTrue(result['approximate'])
            self.assertEqual(result['compute_path'], 'fp32')
            self.assertAlmostEqual(result['duration_ns'], 1000 + 2 * target.roofline_ns(
                actual.flops, actual.memory_bytes, actual.compute_path), delta=5)
        sparse = PortableOperatorCosts(measured_table([('gradient_zero', 'fp32', (4096,), ())]),
            baseline_hardware=BASE, target_hardware=target)
        coarse = sparse.lookup(('gradient_zero', 'bf16', (8192,), ()))
        self.assertTrue(coarse['approximate'] and coarse['unseparated_fixed'])
        self.assertEqual(coarse['scaling_method'], 'unseparated_roofline_ratio')
        with self.assertRaises(KeyError):
            costs.lookup(('flash_attention_varlen', 'fp32', (4, 2, 2, 8), (4,)))


if __name__ == '__main__':
    unittest.main()
