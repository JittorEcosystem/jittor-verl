"""Opt-in private verl batch-token reduction for a fully covered ragged mask.

Only FSDPEngine.forward_backward_batch's exact normalization RHS is adapted.
No public Tensor/NestedTensor API, mask data, algorithm or collective is replaced.
"""
import ast
from functools import update_wrapper
import hashlib
import os
from pathlib import Path
import sys
import types
import weakref

from ._common import require_version, required_patch, replace, UnsupportedAdapterVersion
from .jagged_positions import _position_is_dense, _position_requires_grad, _ragged_dimension

MODULE = 'verl.workers.engine.fsdp.transformer_impl'
MODULE_SHA256 = '79d8779fb2a0b8a1ac7b3ec85fba2521ac8cae079925a497c4366fd77f8abfbe'
FLAG = 'JITTOR_VERL_JAGGED_LOSS_MASK_SUM'
POLICY = 'verl_v091_complete_ragged_loss_mask_public_sum_v1'
_RHS = "data['loss_mask'].sum().to(get_device_id())"
_PATCHES = weakref.WeakKeyDictionary()


def enabled():
    value = os.environ.get(FLAG, '0')
    if value not in ('0', '1'):
        raise UnsupportedAdapterVersion(FLAG + ' must be absent, 0 or 1')
    return value == '1'


def _integer_metadata(value, torch, name):
    if (not _position_is_dense(value, torch) or value.dim() != 1
            or value.dtype != torch.int64 or _position_requires_grad(value, torch) is not False):
        raise ValueError('jagged loss-mask ' + name + ' must be real no-grad int64 metadata')
    result = value.detach().cpu().tolist()
    if any(type(item) is not int for item in result):
        raise ValueError('jagged loss-mask ' + name + ' must contain actual integers')
    return result


def _loss_mask_sum(mask, torch, device_getter):
    """Preserve dense expression order; reduce proven ragged values on the active accelerator."""
    from jittor.compat.torch import nested_tensor_type
    if not isinstance(mask, nested_tensor_type()):
        return mask.sum().to(device_getter())
    values = mask.values()
    shape = mask.shape
    if (mask.dim() != 2 or len(shape) != 2 or type(shape[0]) is not int
            or not _ragged_dimension(shape[1], torch)
            or not _position_is_dense(values, torch) or values.dim() != 1
            or values.dtype != mask.dtype or values.device != mask.device
            or _position_requires_grad(mask, torch) is not False):
        raise ValueError('jagged loss-mask reduction requires real no-grad rank-two token rows')
    offsets = _integer_metadata(mask.offsets(), torch, 'offsets')
    if (len(offsets) != shape[0] + 1 or len(offsets) < 2 or offsets[0] != 0
            or any(a > b for a, b in zip(offsets, offsets[1:]))
            or offsets[-1] != values.shape[0]):
        raise ValueError('jagged loss-mask offsets must cover all actual packed values')
    sizes = [b - a for a, b in zip(offsets, offsets[1:])]
    lengths = mask.lengths()
    if lengths is not None and _integer_metadata(lengths, torch, 'lengths') != sizes:
        raise ValueError('jagged loss-mask holes or truncated rows are unsupported')
    rows = mask.unbind(0)
    if len(rows) != len(sizes):
        raise ValueError('jagged loss-mask actual row count differs from offsets')
    for row, size in zip(rows, sizes):
        if (not _position_is_dense(row, torch) or row.dim() != 1
                or row.shape[0] != size or row.dtype != values.dtype
                or row.device != values.device or _position_requires_grad(row, torch) is not False):
            raise ValueError('jagged loss-mask actual rows differ from packed token geometry')
    target = device_getter()  # Exactly once, after all metadata validation.
    backend = 'npu' if os.environ.get('JT_BACKEND') == 'acl' else 'cuda'
    target = torch.device(backend, target) if type(target) is int else torch.device(target)
    if target.type != backend:
        raise ValueError('jagged loss-mask normalization requires its real target ' + backend.upper() + ' device')
    if target.index is None:
        target = torch.device(backend, getattr(torch, backend).current_device())
    before = (str(values.device), values.dtype, tuple(values.shape))
    # Native Var has a different .to spelling; the public unbound frontend
    # method is the canonical device conversion, without dtype replacement.
    moved = (values.to(target) if isinstance(values, torch.Tensor)
             else torch.Tensor.to(values, target))
    if ((str(values.device), values.dtype, tuple(values.shape)) != before
            or str(moved.device) != str(target) or moved.dtype != values.dtype
            or tuple(moved.shape) != tuple(values.shape)
            or _position_requires_grad(moved, torch) is not False):
        raise ValueError('jagged loss-mask public device conversion changed original metadata')
    result = torch.sum(moved)  # Canonical bool/integer default accumulation promotion.
    if str(result.device) != str(target):
        raise ValueError('jagged loss-mask reduction did not remain on its actual target ' + backend.upper())
    return result


def _code_contract(code):
    def constant(value):
        return _code_contract(value) if isinstance(value, types.CodeType) else value
    return (code.co_code, getattr(code, "co_exceptiontable", b""),
            code.co_argcount, code.co_posonlyargcount,
            code.co_kwonlyargcount, code.co_nlocals, code.co_stacksize, code.co_flags,
            code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars,
            tuple(constant(value) for value in code.co_consts))


def _method_code(source, filename):
    # Compile the pinned complete module, never execute imports or class bodies.
    whole = compile(source, filename, 'exec', dont_inherit=True, optimize=sys.flags.optimize)
    owner = next(value for value in whole.co_consts
                 if isinstance(value, types.CodeType) and value.co_name == 'FSDPEngine')
    return next(value for value in owner.co_consts
                if isinstance(value, types.CodeType) and value.co_name == 'forward_backward_batch')


def _verified_original(module, original):
    filename = Path(module.__file__)
    source = filename.read_bytes()
    if module.__name__ != MODULE or hashlib.sha256(source).hexdigest() != MODULE_SHA256:
        raise UnsupportedAdapterVersion('original verl loss-mask engine source changed')
    if (not isinstance(original, types.FunctionType) or original.__globals__ is not vars(module)
            or original.__module__ != MODULE
            or original.__qualname__ != 'FSDPEngine.forward_backward_batch'
            or original.__closure__ is not None or hasattr(original, '__wrapped__')
            or original.__defaults__ != (False,) or original.__kwdefaults__ is not None
            or _code_contract(original.__code__) != _code_contract(_method_code(source, str(filename)))):
        raise UnsupportedAdapterVersion('original verl loss-mask method owner or runtime changed')
    return source


def _prepare(original, source, filename):
    tree = ast.parse(source)
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'FSDPEngine')
    method = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == 'forward_backward_batch')
    if method.decorator_list:
        raise UnsupportedAdapterVersion('original verl loss-mask decorators changed')
    expected = ast.dump(ast.parse(_RHS, mode='eval').body)
    assignments = [node for node in ast.walk(method) if isinstance(node, ast.Assign)
                   and ast.dump(node.value) == expected
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == 'batch_num_tokens']
    if len(assignments) != 1:
        raise UnsupportedAdapterVersion('original verl loss-mask normalization expression changed')
    assignments[0].value = ast.copy_location(ast.parse(
        "_jittor_loss_mask_sum(data['loss_mask'], torch, get_device_id)", mode='eval').body,
        assignments[0].value)
    method.returns = None
    for argument in list(method.args.posonlyargs) + method.args.args + method.args.kwonlyargs:
        argument.annotation = None
    method.args.defaults = [ast.Constant(False)]
    factory = ast.parse('def _make(_jittor_loss_mask_sum):\n    pass\n')
    factory.body[0].body = [method, ast.Return(ast.Name(id=method.name, ctx=ast.Load()))]
    ast.fix_missing_locations(factory)
    namespace = {}
    exec(compile(factory, filename, 'exec', dont_inherit=True), original.__globals__, namespace)
    replacement = namespace['_make'](_loss_mask_sum)
    update_wrapper(replacement, original)
    replacement.__defaults__ = original.__defaults__
    replacement.__kwdefaults__ = original.__kwdefaults__
    return replacement


@required_patch
def patch_engine(module):
    if not enabled():
        return False
    require_version('verl', frozenset(('0.9.1',)))
    owner = getattr(module, 'FSDPEngine', None)
    original = vars(owner).get('forward_backward_batch') if isinstance(owner, type) else None
    previous = _PATCHES.get(module)
    if previous is not None:
        old, replacement, contract = previous
        if original is replacement:
            if (_code_contract(original.__code__) != contract or original.__defaults__ != (False,)
                    or original.__kwdefaults__ is not None or original.__closure__ is None
                    or tuple(cell.cell_contents for cell in original.__closure__) != (_loss_mask_sum,)):
                raise UnsupportedAdapterVersion('owned verl loss-mask replacement changed')
            return False
        if original is not old:
            raise UnsupportedAdapterVersion('external verl loss-mask owner must not be overwritten')
    source = _verified_original(module, original)
    replacement = _prepare(original, source, module.__file__)
    replace(owner, 'forward_backward_batch', replacement, original)
    _PATCHES[module] = (original, replacement, _code_contract(replacement.__code__))
    return True


def register(register_module_patch):
    if enabled():
        register_module_patch(MODULE, patch_engine)
