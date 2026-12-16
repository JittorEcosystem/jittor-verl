"""Pure HOST metadata contracts; no numerical or device qualification."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class Base:
    def __init__(self, parameters, defaults):
        self.param_groups = []
        parameters = list(parameters)
        for group in (parameters if parameters and isinstance(parameters[0], dict)
                      else [dict(params=parameters)]):
            self.param_groups.append(dict(defaults, **group))


class NoGrad:
    def __call__(self, function):
        return function

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class Tensor:
    def __init__(self, shape=(2,), dtype='f32', device='cpu'):
        self.shape, self.dtype = shape, dtype
        self.device = types.SimpleNamespace(type=device)

    def copy_(self, other):
        if self.shape != other.shape:
            raise ValueError('HOST shape mismatch')
        return self

    def detach(self):
        return self

    def clone(self):
        return Tensor(self.shape, self.dtype, self.device.type)

    def to(self, *, device, dtype):
        return Tensor(self.shape, dtype, device.type)


def load():
    torch = types.ModuleType('torch')
    torch.optim = types.SimpleNamespace(Optimizer=Base)
    torch.Tensor, torch.float32 = Tensor, 'f32'
    torch.no_grad = NoGrad
    torch.empty = lambda shape, *, dtype, device: Tensor(shape, dtype, device.type)
    torch.device = lambda value: types.SimpleNamespace(type=value)
    name = '_host_fp32_master_optimizer'
    spec = importlib.util.spec_from_file_location(name, ROOT/'jittor_verl/fp32_master_optimizer.py')
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'torch': torch}):
        spec.loader.exec_module(module)
    return module


class TestFP32MasterMetadata(unittest.TestCase):
    def setUp(self):
        self.module = load()
        self.parameter = Tensor()
        self.optimizer = self.module.OffloadedFP32MasterAdamW([self.parameter])

    def slot(self):
        return dict(step=2, fp32_master=Tensor(), exp_avg=Tensor(), exp_avg_sq=Tensor())

    def test_current_parameter_rotation_keeps_stable_slot(self):
        self.optimizer.state[self.parameter] = self.slot()
        replacement = Tensor()
        self.optimizer.param_groups[0]['params'][0] = replacement
        self.assertEqual(self.optimizer.state[replacement]['step'], 2)
        with self.assertRaises(KeyError):
            self.optimizer.state[self.parameter]

    def test_state_dict_has_ordered_ids_and_master(self):
        self.optimizer.state[self.parameter] = self.slot()
        result = self.optimizer.state_dict()
        self.assertEqual(result['param_groups'][0]['params'], [0])
        self.assertEqual(set(result['state'][0]), {'step', 'fp32_master', 'exp_avg', 'exp_avg_sq'})
        self.assertIsNot(result['state'][0]['fp32_master'], self.optimizer.state[self.parameter]['fp32_master'])

    def test_restore_keeps_cpu_f32_master(self):
        self.optimizer.state[self.parameter] = self.slot()
        restored = self.module.OffloadedFP32MasterAdamW([Tensor()])
        restored.load_state_dict(self.optimizer.state_dict())
        result = restored.state_dict()['state'][0]
        self.assertEqual(result['step'], 2)
        for key in ('fp32_master', 'exp_avg', 'exp_avg_sq'):
            self.assertEqual(result[key].dtype, 'f32')
            self.assertEqual(result[key].device.type, 'cpu')

    def test_missing_master_restore_rejected_before_mutation(self):
        self.optimizer.state[self.parameter] = self.slot()
        result = self.optimizer.state_dict()
        del result['state'][0]['fp32_master']
        result['param_groups'][0]['lr'] = 123
        old = self.optimizer.param_groups[0]['lr']
        with self.assertRaises(ValueError):
            self.optimizer.load_state_dict(result)
        self.assertEqual(self.optimizer.param_groups[0]['lr'], old)
        self.assertEqual(self.optimizer.state[self.parameter]['step'], 2)

    def test_wrong_shape_and_step_rejected(self):
        for change in ({'step': -1}, {'exp_avg': Tensor((3,))}):
            slot = self.slot()
            slot.update(change)
            with self.assertRaises(ValueError):
                self.module.OffloadedFP32MasterAdamW._validate_slot(slot, (2,))

    def test_jittor_gradient_reads_raw_holder_without_bound_proxy(self):
        gradient, last_micro = Tensor(), Tensor()
        gradient.to_local = lambda: last_micro
        self.module.torch.compat_report_torch_api_version = lambda: '2.9'
        # Raw detach is public, unbound, and independent of the proxy's value.
        self.assertIs(self.module.local_gradient(gradient), gradient)
        self.assertIs(self.module._local(gradient), last_micro)

    def test_native_torch_gradient_preserves_public_local_contract(self):
        gradient, local = Tensor(), Tensor()
        gradient.to_local = lambda: local
        self.assertIs(self.module.local_gradient(gradient), local)
        self.assertIs(self.module.local_gradient(self.parameter), self.parameter)

    def test_direct_state_copy_uses_slice_addresses_and_reports_driver_errors(self):
        self.module.torch.compat_report_torch_api_version = lambda: '2.9'
        host, value = Tensor((3,)), Tensor((3,), device='cuda')
        host.data_ptr = lambda: 120
        value.data_ptr = lambda: 440
        host.is_contiguous = value.is_contiguous = lambda: True
        value.numel = lambda: 3
        calls = []
        with patch.object(self.module, '_device_to_host', return_value=lambda *a: calls.append(a) or 0):
            self.module._store_chunk(host, value)
        self.assertEqual(calls, [(120, 440, 12)])
        with patch.object(self.module, '_device_to_host', return_value=lambda *a: 7):
            with self.assertRaisesRegex(RuntimeError, 'driver status 7'):
                self.module._store_chunk(host, value)

    def test_strided_state_slice_uses_tensor_copy(self):
        self.module.torch.compat_report_torch_api_version = lambda: '2.9'
        host, value = Tensor(), Tensor(device='cuda')
        host.is_contiguous = lambda: False
        with patch.object(self.module, '_copy') as copy:
            self.module._store_chunk(host, value)
        copy.assert_called_once_with(host, value)

    def test_unqualified_options_and_invalid_chunk_rejected(self):
        for options in ({'amsgrad': True}, {'fused': True}, {'foreach': True},
                        {'chunk_elements': 0}, {'betas': (1, .9)}):
            with self.assertRaises((NotImplementedError, ValueError)):
                self.module.OffloadedFP32MasterAdamW([self.parameter], **options)


if __name__ == '__main__':
    unittest.main()
