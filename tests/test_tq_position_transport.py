# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# _LINKED_SOURCE is the unchanged LinkedList excerpt from TensorDict0.10.0
# tensordict/utils.py (classSHA48de935e...), preserved under its original MIT notice.
# Other code is this adapter HOST-only contract.

"""HOST-only transport contracts; stand-in tensors are not numerical acceptance."""
import copy
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
from typing import Any
import unittest
import weakref

_LINKED_SOURCE = 'class LinkedList(list):\n    """A thin wrapper around a list that automatically updates a tensordict when the list is modified."""\n\n    def __init__(self, *args, td: TensorDictBase, **kwargs):\n        super().__init__(*args, **kwargs)\n        self._td = weakref.ref(td)\n\n    def __setitem__(self, key, value):\n        super().__setitem__(key, value)\n        td = self._td()\n        if td is not None:\n            td[key] = value\n\n    def append(self, object: Any) -> None:\n        self._td = lambda: None\n        return super().append(object)\n\n    def extend(self, object: Any) -> None:\n        self._td = lambda: None\n        return super().extend(object)\n\n    def insert(self, index: int, object: Any) -> None:\n        self._td = lambda: None\n        return super().insert(index, object)\n\n    def pop(self, index: int = -1) -> Any:\n        self._td = lambda: None\n        return super().pop(index)\n\n    def remove(self, value: Any) -> None:\n        self._td = lambda: None\n        return super().remove(value)\n\n    def clear(self) -> None:\n        self._td = lambda: None\n        return super().clear()\n\n    def __delitem__(self, index: int) -> None:\n        self._td = lambda: None\n        return super().__delitem__(index)\n\n    def __repr__(self) -> str:\n        return f"LinkedList({super().__repr__()})"\n\n    def __str__(self) -> str:\n        return f"LinkedList({super().__str__()})"\n\n    def __eq__(self, other: Any) -> bool:\n        return list(self) == other\n\n    def __ne__(self, other: Any) -> bool:\n        return list(self) != other\n\n    def __getstate__(self) -> object:\n        return list(self).__getstate__()\n\n    def __iadd__(self, other: Any) -> Any:\n        self._td = lambda: None\n        return super().__iadd__(other)\n\n    def __imul__(self, other: Any) -> Any:\n        self._td = lambda: None\n        return super().__imul__(other)\n'


class Dense:
    is_nested = False
    def __init__(self, data, dtype='int64', device='cpu', contiguous=True):
        self.data = data
        self.dtype, self.device = dtype, device
        self.requires_grad = False
        self.contiguous = contiguous
    @property
    def shape(self):
        return (len(self.data), len(self.data[0]) if self.data else 0) if self.data and isinstance(self.data[0], list) else (len(self.data),)
    def dim(self):
        return len(self.shape)
    def data_ptr(self):
        return id(self.data)
    def is_contiguous(self):
        return self.contiguous
    def stride(self):
        return (self.shape[1], 1) if self.dim() == 2 else (1,)
    def detach(self):
        return self
    def cpu(self):
        return self
    def tolist(self):
        return copy.deepcopy(self.data)


class NativeCarrier:
    """HOST model of real dense Var metadata, not a Torch subclass or backend."""
    def __init__(self, data, dtype='int64', device='cpu', contiguous=True):
        self.data, self.dtype, self.device = data, dtype, device
        self.contiguous = contiguous
        self.stopped, self.disabled = True, False
        self.sync_calls = []
    @property
    def requires_grad(self):
        return not self.stopped and not self.disabled
    @requires_grad.setter
    def requires_grad(self, value):
        self.stopped = not value
    @property
    def shape(self):
        return ((len(self.data), len(self.data[0])) if self.data and isinstance(self.data[0], list)
                else (len(self.data),))
    def dim(self):
        return len(self.shape)
    def sync(self, *args):
        self.sync_calls.append(args)
    def location(self):
        return 'host' if self.device == 'cpu' else 'device'
    def detach(self):
        return self
    def cpu(self):
        return self
    def tolist(self):
        return copy.deepcopy(self.data)


class SymInt(str):
    pass


class Nested:
    is_nested = True
    def __init__(self, values, offsets, axis=1, lengths=None):
        self.payload, self.starts, self.lens = values, offsets, lengths
        self.shape = ((len(offsets.data)-1, SymInt('tokens')) if axis == 1
                      else (len(offsets.data)-1, values.shape[0], SymInt('tokens')))
    def values(self):
        return self.payload
    def offsets(self):
        return self.starts
    def lengths(self):
        return self.lens
    def dim(self):
        return len(self.shape)
    def unbind(self, dim=0):
        if dim != 0:
            raise ValueError('HOST nested only unbinds samples')
        if hasattr(self, 'sample_rows'):
            return tuple(self.sample_rows)
        offsets = self.starts.data
        result = []
        for start, end in zip(offsets, offsets[1:]):
            data = ([row[start:end] for row in self.payload.data]
                    if len(self.payload.shape) == 2 else self.payload.data[start:end])
            row = Dense(data, self.payload.dtype, self.payload.device)
            row.requires_grad = self.payload.requires_grad
            result.append(row)
        return tuple(result)
    @property
    def device(self):
        return self.payload.device
    @property
    def dtype(self):
        return self.payload.dtype


class Torch:
    Tensor = Dense
    uint8, int8, int16, int32, int64 = 'uint8', 'int8', 'int16', 'int32', 'int64'
    SymInt = SymInt
    def __init__(self):
        self.calls = []
        self.corrupt = None
        self.nested = types.SimpleNamespace(nested_tensor_from_jagged=self.construct)
    def tensor(self, values, dtype, device):
        return Dense(list(values), dtype=dtype, device=device)
    def cat(self, rows, dim):
        self.calls.append(('cat', dim))
        if dim != 1:
            raise AssertionError('position row concatenation must use actual token axis')
        return Dense([sum((row.data[channel] for row in rows), []) for channel in range(4)],
                     dtype=rows[0].dtype, device=rows[0].device)
    def construct(self, values, offsets, lengths=None, jagged_dim=None):
        self.calls.append(('nested', jagged_dim))
        if self.corrupt == 'offsets':
            offsets = Dense(offsets.data[:], device=offsets.device)
        if self.corrupt == 'values':
            values = Dense(copy.deepcopy(values.data), device=values.device)
        return Nested(values, offsets, 1 if self.corrupt == 'axis' else jagged_dim, lengths)


class TestTQPositionTransport(unittest.TestCase):
    def setUp(self):
        keys = ('jittor', 'jittor.compat', 'jittor.compat.torch', 'jittor.compat.torch.nested', 'jittor_verl', 'jittor_verl._common', 'jittor_verl.jagged_positions',
                'tensordict', 'tensordict.utils')
        self.keys = keys
        self.saved = {key: sys.modules[key] for key in keys if key in sys.modules}
        self.tmp = tempfile.TemporaryDirectory(prefix='HOST-position-transport-')
        root = Path(self.tmp.name)
        for name in ('jittor_verl', 'tensordict'):
            module = types.ModuleType(name)
            module.__path__ = []
            sys.modules[name] = module
        sys.modules['tensordict'].__version__ = '0.10.0'
        for name in ('jittor', 'jittor.compat', 'jittor.compat.torch'):
            module = types.ModuleType(name)
            module.__path__ = []
            sys.modules[name] = module
        sys.modules['jittor'].Var = NativeCarrier
        nested_module = types.ModuleType('jittor.compat.torch.nested')
        nested_module.nested_tensor_type = lambda: Nested
        sys.modules['jittor.compat.torch'].nested_tensor_type = nested_module.nested_tensor_type
        sys.modules[nested_module.__name__] = nested_module
        common = types.ModuleType('jittor_verl._common')
        class UnsupportedAdapterVersion(ImportError):
            pass
        self.Unsupported = UnsupportedAdapterVersion
        def require_version(name, supported, **kwargs):
            if getattr(sys.modules.get(name), '__version__', None) not in supported:
                raise UnsupportedAdapterVersion('unsupported version')
        common.require_version = require_version
        common.required_patch = lambda value: value
        common.UnsupportedAdapterVersion = UnsupportedAdapterVersion
        def unused(*args, **kwargs):
            raise AssertionError('HOST tensor contract must not patch a real framework')
        common.replace, common.replace_bound_aliases = unused, unused
        sys.modules[common.__name__] = common
        self.linked_file = root/'utils.py'
        self.linked_file.write_text(_LINKED_SOURCE)
        spec = importlib.util.spec_from_file_location('tensordict.utils', self.linked_file)
        linked = importlib.util.module_from_spec(spec)
        linked.Any, linked.weakref, linked.TensorDictBase = Any, weakref, object
        sys.modules[linked.__name__] = linked
        exec(compile(_LINKED_SOURCE, str(self.linked_file), 'exec'), vars(linked))
        self.LinkedList = linked.LinkedList
        here = Path(__file__).resolve().parent.parent
        product = next(path for path in [here/'jittor_verl/jagged_positions.py',
                       here/'product/jittor_verl/jagged_positions.py'] if path.is_file())
        spec = importlib.util.spec_from_file_location('jittor_verl.jagged_positions', product)
        self.adapter = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.adapter
        exec(compile(product.read_text(), str(product), 'exec'), vars(self.adapter))
        class Parent:
            pass
        self.parent = Parent()
        self.torch = Torch()

    def tearDown(self):
        for key in self.keys:
            sys.modules.pop(key, None)
        sys.modules.update(self.saved)
        self.tmp.cleanup()

    def data(self, device='cpu'):
        self.rows = [Dense([[sample*1000000+channel*100000+token for token in range(length)]
                            for channel in range(4)], device=device, contiguous=False)
                     for sample, length in enumerate((244, 577))]
        self.positions = self.LinkedList(self.rows, td=self.parent)
        ids = Nested(Dense(list(range(821)), device=device), Dense([0, 244, 821], device=device))
        return {'position_ids': self.positions, 'input_ids': ids, 'other_metadata': self.parent}

    def test_pointer_public_Tensor_and_native_no_method_keep_residency(self):
        class Native(Dense):
            data_ptr = None
            def __init__(self, data, device):
                super().__init__(data, device=device)
                self.sync_calls = []
            def sync(self, *args):
                self.sync_calls.append(args)
            def location(self):
                return 'host' if self.device == 'cpu' else 'device'
        native_module = types.ModuleType('jittor')
        native_module.Var = Native
        sys.modules['jittor'] = native_module
        for device in ('cpu', 'cuda:0'):
            with self.subTest(device=device):
                normal = Dense([0, 244, 821], device=device)
                normal_pointer = self.adapter._position_storage_pointer(normal, self.torch)
                self.assertEqual(normal_pointer, id(normal.data))
                self.assertEqual(normal.device, device)
                native = Native([0, 244, 821], device=device)
                self.assertIsNone(native.data_ptr)
                before = native.device, native.location(), id(native.data)
                actual = self.adapter._position_storage_pointer(native, self.torch)
                self.assertEqual(actual, id(native.data))
                self.assertEqual((native.device, native.location(), id(native.data)), before)
                self.assertEqual(native.sync_calls, [(False, False)])

    def test_pointer_unknown_owner_or_public_binding_error_not_hidden(self):
        class Native(Dense):
            data_ptr = None
            def sync(self, *args):
                pass
            def location(self):
                return 'host'
        native_module = types.ModuleType('jittor')
        native_module.Var = Native
        sys.modules['jittor'] = native_module
        with self.assertRaises(TypeError):
            self.adapter._position_storage_pointer(object(), self.torch)
        failure = TypeError('real public binding rejected owner')
        def reject(value):
            raise failure
        rejected_api = types.SimpleNamespace(Tensor=types.SimpleNamespace(data_ptr=reject))
        with self.assertRaises(TypeError) as result:
            self.adapter._position_storage_pointer(Native([0, 1]), rejected_api)
        self.assertIs(result.exception, failure)

    def test_pointer_device_migration_is_rejected(self):
        value = Dense([0, 1], device='cuda:0')
        def move_on_read():
            value.device = 'cpu'
            return id(value.data)
        value.data_ptr = move_on_read
        with self.assertRaisesRegex(ValueError, 'changed its tensor device'):
            self.adapter._position_storage_pointer(value, self.torch)
        class Native(Dense):
            data_ptr = None
            def sync(self, *args):
                pass
            def location(self):
                return 'host' if self.device == 'cpu' else 'device'
        native_module = types.ModuleType('jittor')
        native_module.Var = Native
        sys.modules['jittor'] = native_module
        native = Native([0, 1], device='cuda:0')
        migrating = Native([0, 1], device='cuda:0')
        def migrate_during_sync(*args):
            migrating.device = 'cpu'
        migrating.sync = migrate_during_sync
        with self.assertRaisesRegex(ValueError, 'synchronization changed'):
            self.adapter._position_storage_pointer(migrating, self.torch)
        def native_move_on_read(value):
            value.device = 'cpu'
            return id(value.data)
        changed_api = types.SimpleNamespace(Tensor=types.SimpleNamespace(data_ptr=native_move_on_read))
        with self.assertRaisesRegex(ValueError, 'changed native storage residency'):
            self.adapter._position_storage_pointer(native, changed_api)

    def test_real_nested_has_no_aggregate_grad_flag_and_reads_actual_dense_flags(self):
        data = self.data()
        nested = data['input_ids']
        self.assertFalse(hasattr(nested, 'requires_grad'))
        self.assertIs(self.adapter._position_requires_grad(nested, self.torch), False)
        nested.values().requires_grad = True
        self.assertIs(self.adapter._position_requires_grad(nested, self.torch), True)
        nested.values().requires_grad = None
        with self.assertRaisesRegex(ValueError, 'jagged position gradient metadata'):
            self.adapter._position_requires_grad(nested, self.torch)
        nested.values().requires_grad = False
        sample = NativeCarrier([0], device='cpu')
        sample.requires_grad = True
        nested.sample_rows = [sample]
        self.assertIs(self.adapter._position_requires_grad(nested, self.torch), True)
        sample.disabled = True  # Native getter includes requires-grad-disabled.
        self.assertIs(self.adapter._position_requires_grad(nested, self.torch), False)
        with self.assertRaises(TypeError):
            self.adapter._position_requires_grad(object(), self.torch)
        with self.assertRaises(TypeError):
            self.adapter._position_is_nested(object(), self.torch)
        with self.assertRaises(TypeError):
            self.adapter._position_is_contiguous(object(), self.torch)
        with self.assertRaises(TypeError):
            self.adapter._position_stride(object(), self.torch)

    def test_native_dense_without_Torch_methods_completes_real_transport_contract(self):
        for device in ('cpu', 'cuda:0'):
            with self.subTest(device=device):
                data = self.data(device)
                native_rows = [NativeCarrier(copy.deepcopy(row.data), row.dtype, row.device, False)
                               for row in self.rows]
                data['position_ids'] = self.LinkedList(native_rows, td=self.parent)
                ids = data['input_ids']
                ids.payload = NativeCarrier(ids.payload.data, ids.payload.dtype, device)
                ids.starts = NativeCarrier(ids.starts.data, ids.starts.dtype, device)
                for row in native_rows:
                    self.assertFalse(hasattr(row, 'is_nested'))
                    self.assertFalse(hasattr(row, 'is_contiguous'))
                    self.assertFalse(hasattr(row, 'stride'))
                    self.assertFalse(hasattr(row, 'data_ptr'))
                    self.assertFalse(self.adapter._position_is_nested(row, self.torch))
                    self.assertFalse(self.adapter._position_is_contiguous(row, self.torch))
                    self.assertEqual(self.adapter._position_stride(row, self.torch), (row.shape[1], 1))
                self.adapter._validate_positions(data, self.torch)
                output = data['position_ids']
                self.assertIsInstance(output, Nested)
                self.assertIs(output.offsets(), ids.offsets())
                self.assertEqual(output.device, device)
                self.assertFalse(hasattr(output, 'requires_grad'))
                self.assertEqual(output.values().data,
                                 [native_rows[0].data[c] + native_rows[1].data[c] for c in range(4)])
                self.assertTrue(self.adapter._position_is_contiguous(ids.values(), self.torch))
                self.assertEqual(ids.starts.device, device)

    def test_CPU_wire_offsets_are_normalized_only_after_full_integer_token_contract(self):
        data = self.data('cpu')
        original_ids, original_positions = data['input_ids'], data['position_ids']
        original_ids.offsets().device = 'cuda:0'
        old_offsets = original_ids.offsets()
        original_values = original_ids.values()
        rows_before = copy.deepcopy([row.data for row in self.rows])
        self.adapter._validate_positions(data, self.torch)
        self.assertIsNot(data['input_ids'], original_ids)
        self.assertIsNot(data['input_ids'].offsets(), old_offsets)
        self.assertIs(data['input_ids'].values(), original_values)
        self.assertIs(data['position_ids'].offsets(), data['input_ids'].offsets())
        self.assertEqual(data['input_ids'].offsets().device, 'cpu')
        self.assertEqual(data['input_ids'].offsets().tolist(), [0, 244, 821])
        self.assertEqual(old_offsets.device, 'cuda:0')
        self.assertIs(original_ids.offsets(), old_offsets)
        self.assertEqual([row.data for row in original_positions], rows_before)
        self.assertEqual(data['position_ids'].values().data,
                         [rows_before[0][c] + rows_before[1][c] for c in range(4)])

    def canonical_CPU_with_rebuilt_token_offsets(self):
        data = self.data('cpu')
        self.adapter._validate_positions(data, self.torch)
        ids, positions = data['input_ids'], data['position_ids']
        rebuilt = Nested(ids.values(), Dense(ids.offsets().tolist(), device='cuda:0'), axis=1)
        data['input_ids'] = rebuilt
        return data, rebuilt, positions

    def test_canonical_CPU_rebuilt_token_offsets_preserve_position_object_and_all_values(self):
        data, original_ids, positions = self.canonical_CPU_with_rebuilt_token_offsets()
        values, offsets = original_ids.values(), original_ids.offsets()
        position_values = copy.deepcopy(positions.values().data)
        self.torch.calls.clear()
        self.adapter._validate_positions(data, self.torch)
        self.assertIsNot(data['input_ids'], original_ids)
        self.assertIs(data['input_ids'].values(), values)
        self.assertIs(data['position_ids'], positions)
        self.assertEqual(data['input_ids'].offsets().device, 'cpu')
        self.assertEqual(data['input_ids'].offsets().tolist(), positions.offsets().tolist())
        self.assertIs(original_ids.offsets(), offsets)
        self.assertEqual(offsets.device, 'cuda:0')
        self.assertEqual(positions.values().data, position_values)
        self.assertEqual(self.torch.calls, [('nested', 1)])

    def test_canonical_CPU_valid_offsets_are_an_identity_preserving_noop(self):
        data = self.data('cpu')
        self.adapter._validate_positions(data, self.torch)
        ids, positions = data['input_ids'], data['position_ids']
        self.torch.calls.clear()
        self.adapter._validate_positions(data, self.torch)
        self.assertIs(data['input_ids'], ids)
        self.assertIs(data['position_ids'], positions)
        self.assertEqual(self.torch.calls, [])

    def test_canonical_CPU_inconsistent_token_contract_or_CUDA_values_never_commit(self):
        for damage in ('length', 'dtype', 'grad', 'CUDA_values', 'row_length'):
            with self.subTest(damage=damage):
                data, ids, positions = self.canonical_CPU_with_rebuilt_token_offsets()
                if damage == 'length': ids.offsets().data[1] += 1
                elif damage == 'dtype': ids.offsets().dtype = 'float32'
                elif damage == 'grad': ids.values().requires_grad = True
                elif damage == 'CUDA_values': ids.values().device = 'cuda:1'
                elif damage == 'row_length':
                    positions.sample_rows = positions.unbind(0)
                    positions.sample_rows[0].data[0].pop()
                with self.assertRaises(ValueError): self.adapter._validate_positions(data, self.torch)
                self.assertIs(data['input_ids'], ids)
                self.assertIs(data['position_ids'], positions)

    def test_canonical_CPU_public_factory_errors_preserve_both_original_fields(self):
        for stage in ('offset_factory', 'ids_factory'):
            with self.subTest(stage=stage):
                data, ids, positions = self.canonical_CPU_with_rebuilt_token_offsets()
                failure = RuntimeError('real public constructor failure: ' + stage)
                old_tensor = self.torch.tensor
                old_nested = self.torch.nested.nested_tensor_from_jagged
                def tensor(*args, **kwargs):
                    if stage == 'offset_factory': raise failure
                    return old_tensor(*args, **kwargs)
                def nested(*args, **kwargs): raise failure
                self.torch.tensor = tensor
                if stage == 'ids_factory': self.torch.nested.nested_tensor_from_jagged = nested
                try:
                    with self.assertRaises(RuntimeError) as caught: self.adapter._validate_positions(data, self.torch)
                    self.assertIs(caught.exception, failure)
                    self.assertIs(data['input_ids'], ids)
                    self.assertIs(data['position_ids'], positions)
                finally:
                    self.torch.tensor = old_tensor
                    self.torch.nested.nested_tensor_from_jagged = old_nested

    def test_CPU_wire_invalid_metadata_or_mixed_CUDA_is_rejected_before_assignment(self):
        for damage in ('mixed_CUDA', 'CUDA_rows', 'offset_float', 'offset_int32',
                       'offset_grad', 'offset_rank', 'offset_zero', 'offset_order',
                       'offset_count', 'offset_end', 'lengths', 'row_length', 'row_float', 'row_grad'):
            with self.subTest(damage=damage):
                data = self.data('cpu')
                ids, positions = data['input_ids'], data['position_ids']
                ids.offsets().device = 'cuda:0'
                if damage == 'mixed_CUDA':
                    ids.values().device = 'cuda:1'
                    for row in self.rows:
                        row.device = 'cuda:1'
                elif damage == 'CUDA_rows':
                    self.rows[0].device = 'cuda:0'
                elif damage in ('offset_float', 'offset_int32'):
                    ids.offsets().dtype = 'float32' if damage == 'offset_float' else 'int32'
                elif damage == 'offset_grad':
                    ids.offsets().requires_grad = True
                elif damage == 'offset_rank':
                    ids.offsets().data = [[0, 244, 821]]
                elif damage == 'offset_zero':
                    ids.offsets().data[0] = 1
                elif damage == 'offset_order':
                    ids.offsets().data[1] = 900
                elif damage == 'offset_count':
                    ids.offsets().data.append(821)
                elif damage == 'offset_end':
                    ids.offsets().data[-1] = 820
                elif damage == 'lengths':
                    ids.lens = Dense([244, 577])
                elif damage == 'row_length':
                    self.rows[0].data = [row[:-1] for row in self.rows[0].data]
                elif damage == 'row_float':
                    self.rows[0].dtype = 'float32'
                elif damage == 'row_grad':
                    self.rows[0].requires_grad = True
                with self.assertRaises(ValueError):
                    self.adapter._validate_positions(data, self.torch)
                self.assertIs(data['input_ids'], ids)
                self.assertIs(data['position_ids'], positions)

    def test_CPU_wire_public_factory_failures_do_not_partially_commit_either_field(self):
        for stage in ('offset_factory', 'ids_factory', 'positions_factory'):
            with self.subTest(stage=stage):
                data = self.data('cpu')
                ids, positions = data['input_ids'], data['position_ids']
                ids.offsets().device = 'cuda:0'
                failure = RuntimeError('actual public constructor failure: ' + stage)
                original_tensor, original_nested = self.torch.tensor, self.torch.nested.nested_tensor_from_jagged
                def tensor(*args, **kwargs):
                    if stage == 'offset_factory':
                        raise failure
                    return original_tensor(*args, **kwargs)
                def nested(*args, **kwargs):
                    if ((stage == 'ids_factory' and kwargs['jagged_dim'] == 1)
                            or (stage == 'positions_factory' and kwargs['jagged_dim'] == 2)):
                        raise failure
                    return original_nested(*args, **kwargs)
                self.torch.tensor = tensor
                self.torch.nested.nested_tensor_from_jagged = nested
                try:
                    with self.assertRaises(RuntimeError) as result:
                        self.adapter._validate_positions(data, self.torch)
                    self.assertIs(result.exception, failure)
                    self.assertIs(data['input_ids'], ids)
                    self.assertIs(data['position_ids'], positions)
                finally:
                    self.torch.tensor = original_tensor
                    self.torch.nested.nested_tensor_from_jagged = original_nested

    def test_real_LinkedList_fixture_origin_and_read_protocol(self):
        self.assertEqual(hashlib.sha256(_LINKED_SOURCE.encode()).hexdigest(),
                         '48de935ebfbbd92f21fc48a60e8f884cd7cf85301781738d1b8efa9a8454696e')
        self.assertIs(self.LinkedList.__iter__, list.__iter__)
        self.assertIs(self.LinkedList.__getitem__, list.__getitem__)
        self.assertIs(self.LinkedList.__len__, list.__len__)

    def test_exact_244_577_four_channel_values_and_atomic_real_nested_assignment(self):
        for device in ('cpu', 'cuda:0'):
            with self.subTest(device=device):
                data = self.data(device)
                snapshots = [copy.deepcopy(row.data) for row in self.rows]
                self.torch.calls.clear()
                self.adapter._validate_positions(data, self.torch)
                output = data['position_ids']
                self.assertIsInstance(output, Nested)
                self.assertEqual(output.shape, (2, 4, SymInt('tokens')))
                self.assertEqual(output.offsets().tolist(), [0, 244, 821])
                self.assertIs(output.offsets(), data['input_ids'].offsets())
                for channel in range(4):
                    self.assertEqual(output.values().data[channel], snapshots[0][channel] + snapshots[1][channel])
                self.assertEqual([row.data for row in self.rows], snapshots)
                self.assertIs(data['other_metadata'], self.parent)
                self.assertEqual(self.torch.calls, [('cat', 1), ('nested', 2)])
                self.adapter._validate_positions(data, self.torch)
                self.assertIs(data['position_ids'], output)
                self.assertEqual(len(self.torch.calls), 2)

    def test_bad_actual_row_token_contract_rejected_without_mutation(self):
        modes = ('missing_ids', 'empty', 'row_count', 'channels', 'length', 'float',
                 'bool', 'grad', 'mixed_dtype', 'device', 'ids_float', 'ids_grad',
                 'ids_offsets', 'ids_holes', 'dense_ids')
        for mode in modes:
            with self.subTest(mode=mode):
                data = self.data()
                original = data['position_ids']
                if mode == 'missing_ids':
                    data.pop('input_ids')
                elif mode == 'empty':
                    data['position_ids'] = original = self.LinkedList([], td=self.parent)
                elif mode == 'row_count':
                    data['position_ids'] = original = self.LinkedList(self.rows[:1], td=self.parent)
                elif mode == 'channels':
                    self.rows[0].data = self.rows[0].data[:3]
                elif mode == 'length':
                    self.rows[0].data = [row[:-1] for row in self.rows[0].data]
                elif mode in ('float', 'bool'):
                    self.rows[0].dtype = 'float32' if mode == 'float' else 'bool'
                elif mode == 'grad':
                    self.rows[0].requires_grad = True
                elif mode == 'mixed_dtype':
                    self.rows[0].dtype = 'int32'
                elif mode == 'device':
                    self.rows[0].device = 'cuda:1'
                elif mode == 'ids_float':
                    data['input_ids'].values().dtype = 'float32'
                elif mode == 'ids_grad':
                    data['input_ids'].values().requires_grad = True
                elif mode == 'ids_offsets':
                    data['input_ids'].offsets().data[1] = 243
                elif mode == 'ids_holes':
                    data['input_ids'].lens = Dense([243, 578])
                elif mode == 'dense_ids':
                    data['input_ids'] = Dense(list(range(821)))
                with self.assertRaises(ValueError):
                    self.adapter._validate_positions(data, self.torch)
                self.assertIs(data['position_ids'], original)

    def test_unknown_list_owner_version_or_read_protocol_rejected(self):
        data = self.data()
        data['position_ids'] = original = list(self.rows)
        with self.assertRaises(self.Unsupported):
            self.adapter._validate_positions(data, self.torch)
        self.assertIs(data['position_ids'], original)
        data = self.data()
        sys.modules['tensordict'].__version__ = '0.11.0'
        with self.assertRaises(self.Unsupported):
            self.adapter._validate_positions(data, self.torch)
        sys.modules['tensordict'].__version__ = '0.10.0'
        for name in ('jittor', 'jittor.compat', 'jittor.compat.torch'):
            module = types.ModuleType(name)
            module.__path__ = []
            sys.modules[name] = module
        sys.modules['jittor'].Var = NativeCarrier
        nested_module = types.ModuleType('jittor.compat.torch.nested')
        nested_module.nested_tensor_type = lambda: Nested
        sys.modules['jittor.compat.torch'].nested_tensor_type = nested_module.nested_tensor_type
        sys.modules[nested_module.__name__] = nested_module
        self.LinkedList.__iter__ = lambda instance: iter([])
        with self.assertRaises(self.Unsupported):
            self.adapter._validate_positions(data, self.torch)

    def test_broken_public_constructor_rejected_before_TD_assignment(self):
        for corrupt in ('axis', 'offsets', 'values'):
            with self.subTest(corrupt=corrupt):
                data = self.data()
                original = data['position_ids']
                self.torch.corrupt = corrupt
                with self.assertRaises(ValueError):
                    self.adapter._validate_positions(data, self.torch)
                self.assertIs(data['position_ids'], original)


if __name__ == '__main__':
    unittest.main()
