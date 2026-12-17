"""Pinned private TQ tensor-leaf dispatch for the real public NestedTensor.

Only leaf classification and explicit same-storage frontend projection at the
original wire boundary change. Original TQ transport, metadata and packing run.
"""
import ast
from functools import update_wrapper
import hashlib
import importlib.metadata
from importlib.machinery import ModuleSpec
import os
import operator
from pathlib import Path
import sys
import types
import weakref

from ._common import (UnsupportedAdapterVersion, required_patch, require_version,
                      replace, replace_bound_aliases)
from .jagged_engine_fields import _original_code
from .jagged_loss_mask import _code_contract
from .jagged_positions import (_position_storage_pointer, _position_is_dense,
                               _position_requires_grad, _ragged_dimension)

FLAG = 'JITTOR_VERL_JAGGED_ENGINE_FIELDS'
UPDATER = 'verl.utils.transferqueue_utils'
SCHEMA = 'transfer_queue.metadata'
MANAGER = 'transfer_queue.storage.managers.simple_storage_manager'
PINS = {
    UPDATER: '5c6bd084352811194e23f21920d4ab2a5bfbb3c0be3faf960126f143425e71ae',
    SCHEMA: 'a890a668a96184d9316d84e7b723420922fa17d50ebaccfa6340622501823e65',
    MANAGER: 'daaec1aac7d764351cba608ba3137bc841f73fed59582c2b183b03caf369e6ad',
}
_COMPAT_PINS = {
    UPDATER: ('c84a35da724afa34cdc0d834395a793e69c6d05a4f1d05639da71430c7b141ea',),
}
SPECS = {UPDATER: (None, '_async_update_meta_with_output', (None,)),
         SCHEMA: (None, 'extract_field_schema', None),
         MANAGER: ('AsyncSimpleStorageManager', '_select_by_positions', None)}
_OWNED = weakref.WeakKeyDictionary()


def _nested_type():
    from jittor.compat.torch import nested_tensor_type
    result = nested_tensor_type()
    if not isinstance(result, type):
        raise UnsupportedAdapterVersion('public nested_tensor_type is not a type')
    return result


def _integer_metadata(value, torch):
    if (not _position_is_dense(value, torch) or value.dim() != 1
            or value.dtype != torch.int64 or _position_requires_grad(value, torch) is not False):
        raise ValueError('TQ nested offsets/lengths must be actual no-grad int64 vectors')
    result = value.detach().cpu().tolist()
    if any(type(item) is not int for item in result):
        raise ValueError('TQ nested offsets/lengths must contain actual integers')
    return result


def _qualified_nested(value, torch):
    if not isinstance(value, _nested_type()):
        raise TypeError('TQ private nested transport requires the canonical public type')
    values = value.values(); shape = value.shape
    if (value.dim() != 2 or len(shape) != 2 or type(shape[0]) is not int
            or not _ragged_dimension(shape[1], torch) or not _position_is_dense(values, torch)
            or values.dim() != 1 or values.dtype != value.dtype or values.device != value.device
            or _position_requires_grad(value, torch) is not False):
        raise ValueError('TQ canonical nested transport requires complete rank2 no-grad fields')
    offsets = _integer_metadata(value.offsets(), torch)
    if (len(offsets) != shape[0] + 1 or not offsets or offsets[0] != 0
            or any(a > b for a, b in zip(offsets, offsets[1:]))
            or offsets[-1] != values.shape[0]):
        raise ValueError('TQ canonical offsets must cover every original value')
    sizes = [b - a for a, b in zip(offsets, offsets[1:])]
    if value.lengths() is not None and _integer_metadata(value.lengths(), torch) != sizes:
        raise ValueError('TQ canonical transport does not infer holes or truncated lengths')
    rows = value.unbind()
    if len(rows) != shape[0]:
        raise ValueError('TQ canonical row count differs from real batch metadata')
    for row, length in zip(rows, sizes):
        if (not _position_is_dense(row, torch) or tuple(row.shape) != (length,)
                or row.dtype != values.dtype or row.device != values.device
                or _position_requires_grad(row, torch) is not False):
            raise ValueError('TQ canonical actual row dtype/device/length/gradient differs')
    return value


def _is_transport_tensor(value, torch):
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, _nested_type()):
        _qualified_nested(value, torch)
        return True
    return False


def _project_tensor(value, torch):
    """Use public as_tensor with explicit real dtype/device; never fake a class."""
    if isinstance(value, torch.Tensor):
        return value
    import jittor as jt
    if not isinstance(value, jt.Var):
        raise TypeError('TQ nested wire row is not an actual native dense Var')
    if _position_requires_grad(value, torch) is not False:
        raise ValueError('TQ native wire projection does not transport a trainable graph')
    name = str(value.dtype).removeprefix('torch.')
    if name not in ('bool', 'uint8', 'int8', 'int16', 'int32', 'int64',
                    'float16', 'bfloat16', 'float32', 'float64', 'complex64', 'complex128'):
        raise ValueError('TQ native wire dtype has no qualified public equivalent')
    dtype = getattr(torch, name)
    if str(dtype).removeprefix('torch.') != name:
        raise ValueError('TQ public dtype export differs from its native name')
    shape, device, gradient = tuple(value.shape), str(value.device), value.requires_grad
    pointer = _position_storage_pointer(value, torch)
    result = torch.as_tensor(value, dtype=dtype, device=value.device)
    if (not isinstance(result, torch.Tensor) or tuple(result.shape) != shape
            or str(result.device) != device or str(result.dtype).removeprefix('torch.') != name
            or result.requires_grad is not gradient
            or _position_storage_pointer(result, torch) != pointer
            or tuple(value.shape) != shape or str(value.device) != device
            or value.requires_grad is not gradient):
        raise ValueError('public TQ wire projection changed storage/dtype/device/gradient/shape')
    return result


def _project_rows(rows, torch):
    projected = [_project_tensor(value, torch) for value in rows]
    return rows if all(a is b for a, b in zip(rows, projected)) else projected


def _transport_sample_shape(shape):
    """Plain integer DTO metadata, only at original tensor schema.shape RHS."""
    return tuple(operator.index(dimension) for dimension in shape)


def _rewrite(scope, mapping):
    patterns = {ast.dump(ast.parse(old, mode='eval').body): (old, new) for old, new in mapping.items()}
    counts = {old: 0 for old in mapping}
    class Rewrite(ast.NodeTransformer):
        def generic_visit(self, node):
            match = patterns.get(ast.dump(node))
            if match is not None:
                old, new = match; counts[old] += 1
                return ast.copy_location(ast.parse(new, mode='eval').body, node)
            return super().generic_visit(node)
    Rewrite().visit(scope)
    if any(n != 1 for n in counts.values()):
        raise UnsupportedAdapterVersion('TQ tensor leaf expression count changed: ' + repr(counts))


def _prepare(original, source, filename, owner_name, name):
    tree = ast.parse(source)
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner_name) if owner_name else tree
    function = next(n for n in owner.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)
    decorators = [ast.dump(d) for d in function.decorator_list]
    if decorators != ([ast.dump(ast.Name(id='staticmethod', ctx=ast.Load()))] if owner_name else []):
        raise UnsupportedAdapterVersion('TQ tensor consumer decorator changed')
    function.decorator_list = []
    if name == '_async_update_meta_with_output':
        _rewrite(function, {'isinstance(v, torch.Tensor | NonTensorStack)':
                            '_jittor_is_transport_tensor(v, torch) or isinstance(v, NonTensorStack)'})
    elif name == 'extract_field_schema':
        _rewrite(function, {'isinstance(value, torch.Tensor)': '_jittor_is_transport_tensor(value, torch)',
                            'unbound[0]': '_jittor_project_tensor(unbound[0], torch)',
                            'first_item.shape': '_jittor_transport_sample_shape(first_item.shape)'})
    elif name == '_select_by_positions':
        outer = next(n for n in function.body if isinstance(n, ast.If)
                     and ast.dump(n.test) == ast.dump(ast.parse('isinstance(field_data, torch.Tensor)', mode='eval').body))
        nested = outer.body[0]
        if not isinstance(nested, ast.If) or ast.unparse(nested.test) != 'field_data.is_nested':
            raise UnsupportedAdapterVersion('TQ nested selection branch changed')
        _rewrite(nested, {'list(selected)': '_jittor_project_rows(list(selected), torch)'})
        _rewrite(function, {'isinstance(field_data, torch.Tensor)': '_jittor_is_transport_tensor(field_data, torch)'})
    else:
        raise UnsupportedAdapterVersion('unknown TQ tensor leaf consumer')
    function.returns = None
    for arg in list(function.args.posonlyargs) + function.args.args + function.args.kwonlyargs:
        arg.annotation = None
    function.args.defaults = [ast.Constant(None) for _ in function.args.defaults]
    factory = ast.parse('def _capture(_jittor_is_transport_tensor, _jittor_project_tensor, _jittor_project_rows, _jittor_transport_sample_shape):\n    pass\n')
    factory.body[0].body = [function, ast.Return(ast.Name(name, ast.Load()))]
    ast.fix_missing_locations(factory)
    namespace = {}
    exec(compile(factory, filename, 'exec', dont_inherit=True), original.__globals__, namespace)
    result = namespace['_capture'](_is_transport_tensor, _project_tensor, _project_rows, _transport_sample_shape)
    update_wrapper(result, original)
    result.__defaults__, result.__kwdefaults__ = original.__defaults__, original.__kwdefaults__
    return result


@required_patch
def patch_module(module):
    flag = os.environ.get(FLAG, '0')
    if flag not in ('0', '1'):
        raise UnsupportedAdapterVersion(FLAG + ' must be absent, 0 or 1')
    if flag != '1':
        return False
    name = vars(module).get('__name__')
    if name not in SPECS or sys.modules.get(name) is not module:
        raise UnsupportedAdapterVersion('unknown TQ tensor leaf module owner')
    version = importlib.metadata.version('transferqueue')
    require_version('transfer_queue', {'0.1.9'}, source_version=version)
    if name == UPDATER:
        require_version('verl', {'0.9.1'})
    filename = Path(module.__file__); source = filename.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != PINS[name] and digest not in _COMPAT_PINS.get(name, ()):
        raise UnsupportedAdapterVersion('TQ tensor leaf complete source changed')
    owner_name, function_name, defaults = SPECS[name]
    owner = vars(module).get(owner_name) if owner_name else module
    if owner_name and (not isinstance(owner, type) or owner.__module__ != name):
        raise UnsupportedAdapterVersion('TQ manager owner changed')
    descriptor = vars(owner).get(function_name)
    current = descriptor.__func__ if isinstance(descriptor, staticmethod) else descriptor
    if owner_name and not isinstance(descriptor, staticmethod):
        raise UnsupportedAdapterVersion('TQ selection static descriptor changed')
    previous = _OWNED.get(module)
    if previous is not None:
        old_descriptor, new_descriptor, original, replacement, contract, cells = previous
        if descriptor is new_descriptor:
            if (_code_contract(current.__code__) != contract or current.__globals__ is not vars(module)
                    or current.__defaults__ != defaults or current.__kwdefaults__ is not None
                    or tuple(c.cell_contents for c in (current.__closure__ or ())) != cells):
                raise UnsupportedAdapterVersion('owned TQ tensor leaf runtime changed')
            return False
        if descriptor is not old_descriptor:
            raise UnsupportedAdapterVersion('external TQ tensor leaf owner must not be overwritten')
    qualname = owner_name + '.' + function_name if owner_name else function_name
    if (not isinstance(current, types.FunctionType) or current.__module__ != name
            or current.__qualname__ != qualname or current.__globals__ is not vars(module)
            or current.__closure__ is not None or hasattr(current, '__wrapped__')
            or current.__defaults__ != defaults or current.__kwdefaults__ is not None
            or _code_contract(current.__code__) != _code_contract(
                _original_code(source, str(filename), owner_name, function_name))):
        raise UnsupportedAdapterVersion('original TQ tensor leaf runtime changed')
    replacement = _prepare(current, source, str(filename), owner_name, function_name)
    new_descriptor = staticmethod(replacement) if owner_name else replacement
    replace(owner, function_name, new_descriptor, current)
    if not owner_name:
        replace_bound_aliases('transfer_queue' if name != UPDATER else 'verl', function_name, current, replacement)
    _OWNED[module] = (descriptor, new_descriptor, current, replacement,
                      _code_contract(replacement.__code__), tuple(c.cell_contents for c in (replacement.__closure__ or ())))
    return True


@required_patch
def patch_verl_root(root):
    """The original protocol imports its TQ child before setting root version."""
    if os.environ.get(FLAG, '0') != '1':
        return False
    if (not isinstance(root, types.ModuleType) or root.__name__ != 'verl'
            or sys.modules.get('verl') is not root or root.__package__ != 'verl'):
        raise UnsupportedAdapterVersion('unknown canonical verl root for TQ outputs')
    require_version('verl', {'0.9.1'})
    filename = Path(root.__file__).resolve(); spec = root.__spec__
    if (filename.name != '__init__.py' or not isinstance(spec, ModuleSpec)
            or spec.name != 'verl' or spec.origin is None or Path(spec.origin).resolve() != filename
            or root.__loader__ is not spec.loader or not callable(getattr(spec.loader, 'exec_module', None))
            or hashlib.sha256(filename.read_bytes()).hexdigest() !=
               '513270d0f054e18b66dce36220d001df3030c94b6967864ad3824fbd9d742285'):
        raise UnsupportedAdapterVersion('original verl root source/loader changed for TQ outputs')
    child = sys.modules.get(UPDATER); expected = filename.parent / 'utils' / 'transferqueue_utils.py'
    if (not isinstance(child, types.ModuleType) or child.__name__ != UPDATER
            or child.__package__ != 'verl.utils' or child.__file__ is None
            or Path(child.__file__).resolve() != expected or not isinstance(child.__spec__, ModuleSpec)
            or child.__spec__.name != UPDATER or child.__spec__.origin is None
            or Path(child.__spec__.origin).resolve() != expected
            or getattr(child.__spec__, '_initializing', False)):
        raise UnsupportedAdapterVersion('completed TQ output child must belong to original verl root')
    return patch_module(child)


def register(register_module_patch):
    value = os.environ.get(FLAG, '0')
    if value not in ('0', '1'):
        raise UnsupportedAdapterVersion(FLAG + ' must be absent, 0 or 1')
    if value == '1':
        for name in (SCHEMA, MANAGER):
            register_module_patch(name, patch_module)
        register_module_patch('verl', patch_verl_root)
