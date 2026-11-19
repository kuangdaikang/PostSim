"""State precision changes bytes and residency without changing model structure."""
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import unittest

from test_megatron import source
from postsim.megatron_state import MegatronStorageLayout
from postsim.state import StorageLedger


def finish(ledger, owner, state):
    admission = ledger.admit(owner, state.memory, state.read_views, state.write_views,
        state.completed_bindings, state.required_devices, state.completed_aliases, state.released_views)
    ledger.finish(admission, completed=True)


class MegatronStatePrecisionTests(unittest.TestCase):
    def test_native_state_dtypes_and_lazy_precision_aware_master(self):
        normal = source(True)
        low = deepcopy(normal)
        low['settings'].update(precision_aware_optimizer=True, grad_reduce_in_fp32=False)
        low['settings']['state_dtypes'].update(gradient='bf16', exp_avg='bf16', exp_avg_sq='bf16')
        for data in (normal, low):
            layout = MegatronStorageLayout(data)
            ledger = StorageLedger({f'gpu:{rank}': 1 << 30 for rank in range(4)})
            for row in layout.parameter_allocations():
                ledger.allocate(row['id'], row['device'], row['bytes'])
                for view in row['views']:
                    ledger.bind(view, row['id'])
            for rank, categories in layout.by_rank.items():
                with self.subTest(precision_aware=data['settings']['precision_aware_optimizer'], rank=rank):
                    master = [layout.view(rank, 'master', category) for category in categories]
                    if data is low:
                        self.assertTrue(all(view not in ledger.views for view in master))
                    else:
                        self.assertTrue(all(view in ledger.views for view in master))
                    finish(ledger, f'first_step:r{rank}', layout.optimizer_initialization(rank, f'init:r{rank}'))
                    buffer = sum(row['buffer_numel'] for row in categories.values())
                    owned = sum(row['optimizer_numel'] for row in categories.values())
                    expected = 4 * buffer + 8 * owned if data is low else 6 * buffer + 12 * owned
                    self.assertEqual(ledger.used(f'gpu:{rank}'), expected)
                    self.assertTrue(all(view in ledger.views for view in layout.optimizer_views(rank)))

    def test_cpu_reference_loads_and_returns_whole_native_rank_parameters(self):
        data = source(True)
        data['settings']['reference_param_offload'] = True
        layout = MegatronStorageLayout(data, reference=True)
        ledger = StorageLedger({'cpu:0': 1 << 30} | {f'gpu:{rank}': 1 << 30 for rank in range(4)})
        for row in layout.parameter_allocations():
            self.assertEqual(row['device'], 'cpu:0')
            ledger.allocate(row['id'], row['device'], row['bytes'])
            for view in row['views']:
                ledger.bind(view, row['id'])
        host_bytes = ledger.used('cpu:0')
        for round_id in range(2):
            for rank in range(4):
                owner = f'round{round_id}:r{rank}'
                views = layout.parameter_views(rank)
                count = layout.parameter_bytes(rank)
                begin, end = layout.reference_transfer_states(rank, owner + ':load', load=True)
                finish(ledger, owner + ':load_begin', begin)
                self.assertEqual(ledger.used(f'gpu:{rank}'), count)
                self.assertEqual(ledger.used('cpu:0'), host_bytes)
                self.assertTrue(all(view not in ledger.views and view + ':cpu' in ledger.views for view in views))
                finish(ledger, owner + ':load_end', end)
                self.assertEqual(ledger.used('cpu:0'), host_bytes - count)
                self.assertTrue(all(view in ledger.views and view + ':cpu' not in ledger.views for view in views))
                self.assertFalse(any(view.endswith(':loading') for view in ledger.views))
                begin, end = layout.reference_transfer_states(rank, owner + ':unload', load=False)
                finish(ledger, owner + ':unload_begin', begin)
                self.assertEqual(ledger.used(f'gpu:{rank}'), count)
                self.assertEqual(ledger.used('cpu:0'), host_bytes)
                self.assertTrue(all(view in ledger.views and view + ':cpu' not in ledger.views for view in views))
                finish(ledger, owner + ':unload_end', end)
                self.assertEqual(ledger.used(f'gpu:{rank}'), 0)
                self.assertEqual(ledger.used('cpu:0'), host_bytes)
                self.assertTrue(all(view not in ledger.views and view + ':cpu' in ledger.views for view in views))
                self.assertFalse(any(view.endswith(':unloading') for view in ledger.views))
            self.assertEqual(len(ledger.allocations), len(layout.parameter_allocations()))


@unittest.skipUnless(os.environ.get('POSTSIM_MEGATRON_PYTHON'), 'Requires real verl/Core CPU environment')
class MegatronOptimizerConfigurationTests(unittest.TestCase):
    def test_resolves_native_low_precision_fields_and_rejects_remainders(self):
        root = Path(__file__).resolve().parents[1]
        code = '''
from types import SimpleNamespace
import torch
from postsim.backends._verl_megatron import optimizer_settings
engine = SimpleNamespace(use_distributed_optimizer=True, override_ddp_config={})
optim = dict(optimizer='adam', use_precision_aware_optimizer=False,
    main_grads_dtype='fp32', exp_avg_dtype='fp32', exp_avg_sq_dtype='fp32', override_optimizer_config=None)
normal = optimizer_settings(optim, engine)
assert normal['grad_reduce_in_fp32'] and normal['state_dtypes']['master'] == 'fp32'
optim.update(use_precision_aware_optimizer=True, main_grads_dtype='bf16',
    exp_avg_dtype='bf16', exp_avg_sq_dtype='bf16', override_optimizer_config={'store_param_remainders':False})
low = optimizer_settings(optim, engine)
assert low['state_dtypes'] == dict(parameter='bf16',gradient='bf16',master='fp32',exp_avg='bf16',exp_avg_sq='bf16')
assert not low['grad_reduce_in_fp32'] and low['precision_aware_optimizer'] and not low['store_param_remainders']
optim['override_optimizer_config']['store_param_remainders'] = True
try:
    optimizer_settings(optim, engine)
except ValueError as error:
    assert 'store_param_remainders=False' in str(error)
else:
    raise AssertionError('Unsupported remainder storage was accepted')
assert not torch.cuda.is_initialized()
'''
        env = os.environ | {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
            'PYTHONPATH': os.pathsep.join((str(root / 'src'), str(root / 'related_work_code/verl'),
                                          str(root / 'related_work_code/megatron_bridge/src')))}
        result = subprocess.run([os.environ['POSTSIM_MEGATRON_PYTHON'], '-c', code], env=env,
            capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
