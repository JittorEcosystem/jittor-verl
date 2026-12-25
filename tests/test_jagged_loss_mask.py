"""HOST-only ownership and geometry contracts; no real tensors, JIT or devices."""
import ast
import contextlib
import copy
import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest


class Device:
    def __init__(self, value, index=None):
        if isinstance(value, Device):
            self.type, self.index = value.type, value.index
        else:
            parts = str(value).split(':')
            self.type = parts[0]
            self.index = index if index is not None else (int(parts[1]) if len(parts) > 1 else None)
    def __str__(self):
        return self.type + (':' + str(self.index) if self.index is not None else '')
    def __eq__(self, other):
        return str(self) == str(other)


class Scalar:
    def __init__(self, value, dtype, device, events):
        self.value, self.dtype, self.device, self.events = value, dtype, Device(device), events
    def to(self, device):
        self.events.append('scalar.to')
        return Scalar(self.value, self.dtype, Device('cuda', device) if type(device) is int else device, self.events)
    def item(self):
        return self.value


class Dense:
    def __init__(self, data, dtype='int64', device='cpu', events=None):
        self.data, self.dtype, self.device = list(data), dtype, Device(device)
        self.events = [] if events is None else events
        self.requires_grad = False
    @property
    def shape(self):
        return (len(self.data),)
    def dim(self):
        return 1
    def detach(self):
        return self
    def cpu(self):
        return Dense(self.data, self.dtype, 'cpu', self.events)
    def tolist(self):
        return list(self.data)
    def to(self, target):
        self.events.append('values.to')
        return Dense(self.data, self.dtype, target, self.events)
    def sum(self):
        self.events.append('dense.sum')
        return Scalar(sum(self.data), 'int64' if self.dtype in ('bool', 'uint8', 'int64') else self.dtype,
                      self.device, self.events)


class NativeDense:
    """Independent metadata carrier: canonical public unbound .to must be used."""
    def __init__(self, data, dtype='int64', device='cpu', events=None):
        self.data, self.dtype, self.device = list(data), dtype, Device(device)
        self.events = [] if events is None else events
        self.requires_grad = False
    @property
    def shape(self):
        return (len(self.data),)
    def dim(self):
        return 1
    def detach(self):
        return self
    def cpu(self):
        return Dense(self.data, self.dtype, 'cpu', self.events)
    def tolist(self):
        return list(self.data)


class Nested:
    def __init__(self, values, offsets=None, lengths=None):
        self.buffer = values
        self.starts = Dense([0, 2, len(values.data)] if offsets is None else offsets)
        self.counts = None if lengths is None else Dense(lengths)
        self.shape = (len(self.starts.data) - 1, -1)
        self.rows = [Dense(values.data[a:b], values.dtype, values.device, values.events)
                     for a, b in zip(self.starts.data, self.starts.data[1:])]
    def dim(self):
        return 2
    @property
    def dtype(self):
        return self.buffer.dtype
    @property
    def device(self):
        return self.buffer.device
    def values(self):
        return self.buffer
    def offsets(self):
        return self.starts
    def lengths(self):
        return self.counts
    def unbind(self, dim=0):
        if dim != 0:
            raise ValueError('HOST only sample unbind')
        return tuple(self.rows)


class Torch:
    Tensor = Dense
    int64 = 'int64'
    device = Device
    SymInt = type('SymInt', (), {})
    cuda = types.SimpleNamespace(current_device=lambda: 0)
    def __init__(self, events):
        self.events = events
    def sum(self, values):
        self.events.append('torch.sum')
        return Scalar(sum(values.data), 'int64' if values.dtype in ('bool', 'uint8', 'int64') else values.dtype,
                      values.device, self.events)


class TestJaggedLossMask(unittest.TestCase):
    def setUp(self):
        self.original_modules = dict(sys.modules)
        self.original_flag = os.environ.pop('JITTOR_VERL_JAGGED_LOSS_MASK_SUM', None)
        self.temp = tempfile.TemporaryDirectory(prefix='HOST-loss-mask-')
        self.root = Path(self.temp.name)
        here = Path(__file__).resolve().parent
        product = next(p for p in [here.parent/'jittor_verl/jagged_loss_mask.py',
                                  here.parent/'product/jittor_verl/jagged_loss_mask.py'] if p.is_file())
        self.fixture = here/'fixtures/verl_fsdp_transformer_impl.original.txt'
        package = types.ModuleType('jittor_verl'); package.__path__ = []
        sys.modules[package.__name__] = package
        common = types.ModuleType('jittor_verl._common')
        class UnsupportedAdapterVersion(ImportError):
            pass
        self.Unsupported = UnsupportedAdapterVersion
        common.UnsupportedAdapterVersion = UnsupportedAdapterVersion
        def version(name, allowed):
            if sys.modules[name].__version__ not in allowed:
                raise UnsupportedAdapterVersion('unsupported exact version')
        def required(function):
            function._jittor_required_patch = True
            return function
        common.require_version, common.required_patch = version, required
        common.replace = self.replace
        sys.modules[common.__name__] = common
        positions = types.ModuleType('jittor_verl.jagged_positions')
        positions._position_is_dense = lambda value, torch: isinstance(value, (Dense, NativeDense))
        def grad(value, torch):
            if isinstance(value, Nested):
                return any(grad(row, torch) for row in (value.values(),) + value.unbind(0))
            flag = value.requires_grad
            if type(flag) is not bool:
                raise ValueError('invalid actual HOST grad metadata')
            return flag
        positions._position_requires_grad = grad
        positions._ragged_dimension = lambda value, torch: type(value) is int and value == -1
        sys.modules[positions.__name__] = positions
        for name in ('jittor', 'jittor.compat', 'jittor.compat.torch'):
            module = types.ModuleType(name); module.__path__ = []
            sys.modules[name] = module
        sys.modules['jittor.compat.torch'].nested_tensor_type = lambda: Nested
        spec = importlib.util.spec_from_file_location('jittor_verl.jagged_loss_mask', product)
        self.adapter = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.adapter
        spec.loader.exec_module(self.adapter)
        verl = types.ModuleType('verl'); verl.__version__ = '0.9.1'; sys.modules['verl'] = verl
        # Load the real public Python transaction/patcher under an independent
        # HOST alias, without executing a real Jittor package initializer.
        paths_file = here/'_paths.py'
        spec = importlib.util.spec_from_file_location('_loss_mask_host_paths', paths_file)
        paths = importlib.util.module_from_spec(spec); spec.loader.exec_module(paths)
        public = types.ModuleType('_loss_mask_host_compat'); public.__path__ = [str(paths.compat_source())]
        sys.modules[public.__name__] = public
        self.patcher = importlib.import_module(public.__name__ + '.module_patcher')
        self.handles = []
        self.events = []
        self.torch = Torch(self.events)
        self.module = self.engine_module()

    def tearDown(self):
        for handle in reversed(self.handles):
            self.patcher.restore_method(handle)
        for name in tuple(sys.modules):
            if name not in self.original_modules:
                del sys.modules[name]
        for name, module in self.original_modules.items():
            sys.modules[name] = module
        os.environ.pop(self.adapter.FLAG, None)
        if self.original_flag is not None:
            os.environ[self.adapter.FLAG] = self.original_flag
        self.temp.cleanup()

    def replace(self, owner, name, replacement, original):
        self.handles.append(self.patcher.patch_method(owner, name, replacement, expected=original))

    def engine_module(self):
        filename = self.root/'transformer_impl.py'
        shutil.copyfile(self.fixture, filename)
        module = types.ModuleType(self.adapter.MODULE); module.__file__ = str(filename)
        module.torch = self.torch
        code = self.adapter._method_code(filename.read_bytes(), str(filename))
        original = types.FunctionType(code, vars(module), 'forward_backward_batch', (False,))
        module.FSDPEngine = type('FSDPEngine', (), {'__module__': module.__name__, 'forward_backward_batch': original})
        sys.modules[module.__name__] = module
        return module

    def target(self):
        self.events.append('device_getter')
        return 0

    def enable(self):
        os.environ[self.adapter.FLAG] = '1'

    def test_dense_preserves_original_sum_getter_to_order_and_identity_errors(self):
        value = Dense([1, 0, 1], events=self.events)
        result = self.adapter._loss_mask_sum(value, self.torch, self.target)
        self.assertEqual(result.item(), 2)
        self.assertEqual(self.events, ['dense.sum', 'device_getter', 'scalar.to'])
        failure = RuntimeError('original sum error')
        def broken():
            raise failure
        value.sum = broken
        with self.assertRaises(RuntimeError) as actual:
            self.adapter._loss_mask_sum(value, self.torch, self.target)
        self.assertIs(actual.exception, failure)

    def test_canonical_CPU_and_CUDA_bool_integer_public_promotion_and_native_carrier(self):
        for cls in (Dense, NativeDense):
            for device in ('cpu', 'cuda:0'):
                for dtype in ('bool', 'uint8', 'int64', 'float32'):
                    with self.subTest(carrier=cls, device=device, dtype=dtype):
                        self.events.clear()
                        values = cls([1, 0, 1, 1], dtype, device, self.events)
                        mask = Nested(values)
                        before = copy.deepcopy(values.data), str(values.device), list(mask.offsets().data)
                        result = self.adapter._loss_mask_sum(mask, self.torch, self.target)
                        self.assertEqual((result.item(), result.dtype, str(result.device)),
                                         (3, 'float32' if dtype == 'float32' else 'int64', 'cuda:0'))
                        self.assertEqual(self.events, ['device_getter', 'values.to', 'torch.sum'])
                        self.assertEqual((values.data, str(values.device), mask.offsets().data), before)
                        self.assertFalse(hasattr(mask, 'sum'))

    def test_acl_integer_target_is_an_npu_device(self):
        from unittest.mock import patch
        values = Dense([1, 0, 1, 1], 'int64', 'cpu', self.events)
        with patch.dict(os.environ, JT_BACKEND='acl'):
            result = self.adapter._loss_mask_sum(Nested(values), self.torch, self.target)
        self.assertEqual((result.item(), str(result.device)), (3, 'npu:0'))
        self.assertEqual(str(values.device), 'cpu')

    def test_metadata_device_mismatch_and_exact_lengths_do_not_move_mask(self):
        mask = Nested(Dense([1, 0, 1, 1], events=self.events), lengths=[2, 2])
        mask.offsets().device = Device('cuda:0')
        self.assertEqual(self.adapter._loss_mask_sum(mask, self.torch, self.target).item(), 3)
        self.assertEqual(str(mask.device), 'cpu')
        self.assertEqual(str(mask.offsets().device), 'cuda:0')

    def test_incomplete_offsets_holes_grad_or_rows_rejected_before_device_getter(self):
        for damage in ('start', 'order', 'end', 'count', 'dtype', 'offset_grad', 'holes', 'values_grad', 'row_grad', 'row_size'):
            with self.subTest(damage=damage):
                self.events.clear()
                mask = Nested(Dense([1, 0, 1, 1], events=self.events))
                if damage == 'start': mask.offsets().data[0] = 1
                elif damage == 'order': mask.offsets().data[1] = 5
                elif damage == 'end': mask.offsets().data[-1] = 3
                elif damage == 'count': mask.offsets().data.append(4)
                elif damage == 'dtype': mask.offsets().dtype = 'float32'
                elif damage == 'offset_grad': mask.offsets().requires_grad = True
                elif damage == 'holes': mask.counts = Dense([1, 2])
                elif damage == 'values_grad': mask.values().requires_grad = True
                elif damage == 'row_grad': mask.rows[0].requires_grad = True
                elif damage == 'row_size': mask.rows[0].data.append(0)
                with self.assertRaises(ValueError):
                    self.adapter._loss_mask_sum(mask, self.torch, self.target)
                self.assertEqual(self.events, [])

    def test_CPU_target_rejected_and_public_conversion_error_not_swallowed(self):
        mask = Nested(Dense([1, 0, 1, 1], events=self.events))
        with self.assertRaises(ValueError):
            self.adapter._loss_mask_sum(mask, self.torch, lambda: 'cpu')
        failure = RuntimeError('real public conversion failure')
        def broken(target): raise failure
        mask.values().to = broken
        with self.assertRaises(RuntimeError) as actual:
            self.adapter._loss_mask_sum(mask, self.torch, self.target)
        self.assertIs(actual.exception, failure)

    def test_default_off_and_flag_registration_exact_scope(self):
        original = self.module.FSDPEngine.forward_backward_batch
        calls = []
        self.adapter.register(lambda *args: calls.append(args))
        self.assertFalse(self.adapter.patch_engine(self.module))
        self.assertIs(self.module.FSDPEngine.forward_backward_batch, original)
        self.assertEqual(calls, [])
        self.enable(); self.adapter.register(lambda *args: calls.append(args))
        self.assertEqual(calls, [(self.adapter.MODULE, self.adapter.patch_engine)])
        os.environ[self.adapter.FLAG] = 'yes'
        with self.assertRaises(self.Unsupported): self.adapter.register(lambda *args: None)

    def test_complete_original_module_and_runtime_source_guards(self):
        self.enable()
        filename = Path(self.module.__file__)
        filename.write_bytes(filename.read_bytes() + b'\n# foreign source\n')
        with self.assertRaises(self.Unsupported): self.adapter.patch_engine(self.module)
        self.module = self.engine_module()
        self.module.FSDPEngine.forward_backward_batch.__code__ = (lambda self, data, fn, forward_only=False: None).__code__
        with self.assertRaises(self.Unsupported): self.adapter.patch_engine(self.module)
        self.module = self.engine_module()
        original = self.module.FSDPEngine.forward_backward_batch
        if hasattr(original.__code__, 'co_exceptiontable'):
            original.__code__ = original.__code__.replace(co_exceptiontable=b'\x01')
            with self.assertRaises(self.Unsupported): self.adapter.patch_engine(self.module)
        self.module = self.engine_module()
        sys.modules['verl'].__version__ = '0.9.2'
        with self.assertRaises(self.Unsupported): self.adapter.patch_engine(self.module)

    def test_exact_original_normalization_RHS_and_other_call_surface_preserved(self):
        self.enable()
        original = self.module.FSDPEngine.forward_backward_batch
        self.assertTrue(self.adapter.patch_engine(self.module))
        result = self.module.FSDPEngine.forward_backward_batch
        self.assertIs(result.__wrapped__, original)
        self.assertEqual(result.__defaults__, original.__defaults__)
        self.assertEqual(result.__code__.co_freevars, ('_jittor_loss_mask_sum',))
        for name in ('assign_non_tensor', 'all_reduce', 'get_data_parallel_group', 'prepare_micro_batches',
                     'forward_step', 'scale', 'backward', 'postprocess_batch_func'):
            self.assertIn(name, result.__code__.co_names)
        source = self.fixture.read_bytes()
        self.assertEqual(hashlib.sha256(source).hexdigest(), self.adapter.MODULE_SHA256)
        tree = ast.parse(source)
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'FSDPEngine')
        fn = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == 'forward_backward_batch')
        rhs = ast.dump(ast.parse(self.adapter._RHS, mode='eval').body)
        self.assertEqual(sum(isinstance(node, ast.Assign) and ast.dump(node.value) == rhs for node in ast.walk(fn)), 1)

    def test_owned_idempotency_external_replacement_and_real_public_rollback(self):
        self.enable(); original = self.module.FSDPEngine.forward_backward_batch
        self.assertTrue(self.adapter.patch_engine(self.module))
        self.assertFalse(self.adapter.patch_engine(self.module))
        self.assertTrue(self.patcher.restore_method(self.handles[-1]))
        self.assertIs(self.module.FSDPEngine.forward_backward_batch, original)
        self.assertTrue(self.adapter.patch_engine(self.module))
        external = lambda *args: None
        self.module.FSDPEngine.forward_backward_batch = external
        with self.assertRaises(self.Unsupported): self.adapter.patch_engine(self.module)
        self.assertIs(self.module.FSDPEngine.forward_backward_batch, external)
        self.assertFalse(self.patcher.restore_method(self.handles[-1]))

    def test_owned_defaults_and_code_tampering_refused(self):
        self.enable(); self.adapter.patch_engine(self.module)
        self.module.FSDPEngine.forward_backward_batch.__defaults__ = (True,)
        with self.assertRaises(self.Unsupported): self.adapter.patch_engine(self.module)
        self.module.FSDPEngine.forward_backward_batch.__defaults__ = (False,)
        self.module.FSDPEngine.forward_backward_batch.__code__ = (lambda closure: lambda: closure)(self.adapter._loss_mask_sum).__code__
        with self.assertRaises(self.Unsupported): self.adapter.patch_engine(self.module)


if __name__ == '__main__':
    unittest.main()
