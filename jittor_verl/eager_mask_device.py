"""Private HF eager-mask scalar placement for the verified verl consumer.

The original mask construction and public torch.where remain unchanged. Only
materialize its Python minimum scalar on the already selected mask device.
"""
import ast
from functools import update_wrapper
import hashlib
import inspect
import os
from pathlib import Path
import sys
import types
import weakref

from ._common import require_version, required_patch, replace, replace_bound_aliases, UnsupportedAdapterVersion
from .jagged_loss_mask import _code_contract

MODULE = 'transformers.masking_utils'
MODULE_SHA256 = '7b67dfcefd277585f804e2f04c212b3b44276f1f51e06133ab4316433c7cefcf'
FUNCTION_SHA256 = '3065c7dfbdac67178ac5fcda16c4095b1c2077ff394bd58365c19778ab93d774'
FLAG = 'JITTOR_VERL_EAGER_MASK_DEVICE'
_EXPRESSION = 'torch.where(mask, torch.tensor(0.0, device=mask.device, dtype=dtype), min_dtype)'
_RECORDS = weakref.WeakKeyDictionary()


def enabled():
    value = os.environ.get(FLAG, '0')
    if value not in ('0', '1'):
        raise UnsupportedAdapterVersion(FLAG + ' must be absent, 0 or 1')
    return value == '1'


def _materialize_mask_scalar(value, mask, dtype, torch):
    # The source-pinned consumer obtains this exact Python scalar from finfo.
    # No Tensor, mask values, attention algorithm, or public API is replaced.
    if type(value) is not float or value != torch.finfo(dtype).min:
        raise ValueError('private eager-mask scalar differs from its original dtype minimum')
    return torch.tensor(value, device=mask.device, dtype=dtype)


def _original_code(source, filename):
    code = compile(source, filename, 'exec', dont_inherit=True, optimize=sys.flags.optimize)
    return next(x for x in code.co_consts if isinstance(x, types.CodeType) and x.co_name == 'eager_mask')


def _prepare(original, source, filename):
    tree = ast.parse(source)
    function = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'eager_mask')
    expected = ast.dump(ast.parse(_EXPRESSION, mode='eval').body)
    calls = [x for x in ast.walk(function) if isinstance(x, ast.Call) and ast.dump(x) == expected]
    if function.decorator_list or len(calls) != 1:
        raise UnsupportedAdapterVersion('original HF eager-mask scalar call changed')
    call = calls[0]
    call.args[2] = ast.copy_location(ast.Call(
        func=ast.Name(id='_jittor_mask_scalar', ctx=ast.Load()),
        args=[call.args[2], ast.Name(id='mask', ctx=ast.Load()), ast.Name(id='dtype', ctx=ast.Load()),
              ast.Name(id='torch', ctx=ast.Load())], keywords=[]), call.args[2])
    function.returns = None
    for arg in function.args.posonlyargs + function.args.args + function.args.kwonlyargs:
        arg.annotation = None
    # Defaults are preserved from the original object, never re-evaluated.
    function.args.defaults = [ast.Constant(None) for _ in function.args.defaults]
    factory = ast.parse('def _make(_jittor_mask_scalar):\n    pass\n')
    factory.body[0].body = [function, ast.Return(ast.Name(id='eager_mask', ctx=ast.Load()))]
    ast.fix_missing_locations(factory)
    namespace = {}
    exec(compile(factory, filename, 'exec', dont_inherit=True), original.__globals__, namespace)
    replacement = namespace['_make'](_materialize_mask_scalar)
    update_wrapper(replacement, original)
    replacement.__defaults__, replacement.__kwdefaults__ = original.__defaults__, original.__kwdefaults__
    return replacement


def _check_defaults(function, module):
    defaults = function.__defaults__
    return (isinstance(defaults, tuple) and len(defaults) == 8
            and defaults[0:2] == (0, 0) and defaults[2] is module.causal_mask_function
            and defaults[3] is None and defaults[4] is module.torch.float32
            and defaults[5:] == (False, False, 'cpu') and function.__kwdefaults__ is None)


@required_patch
def patch_masking(module):
    if not enabled():
        return False
    require_version('transformers', frozenset(('5.9.0',)))
    if (not isinstance(module, types.ModuleType) or module.__name__ != MODULE
            or sys.modules.get(MODULE) is not module):
        raise UnsupportedAdapterVersion('unknown canonical HF masking module')
    source = Path(module.__file__).read_bytes()
    if hashlib.sha256(source).hexdigest() != MODULE_SHA256:
        raise UnsupportedAdapterVersion('original HF masking source changed')
    cls = vars(module).get('AttentionMaskInterface')
    registry = vars(module).get('ALL_MASK_ATTENTION_FUNCTIONS')
    mapping = vars(cls).get('_global_mapping') if isinstance(cls, type) else None
    if (not isinstance(cls, type) or cls.__module__ != MODULE or type(registry) is not cls
            or not isinstance(mapping, dict) or 'eager' not in mapping):
        raise UnsupportedAdapterVersion('original HF eager-mask registry owner changed')
    local_mapping = vars(registry).get('_local_mapping', {})
    if not isinstance(local_mapping, dict) or 'eager' in local_mapping:
        raise UnsupportedAdapterVersion('local HF eager-mask registry override must not be overwritten')
    current = vars(module).get('eager_mask')
    previous = _RECORDS.get(module)
    if previous is not None:
        original, replacement, contract = previous
        if current is replacement:
            if (mapping['eager'] is not replacement or registry['eager'] is not replacement
                    or replacement.__globals__ is not vars(module)
                    or _code_contract(replacement.__code__) != contract
                    or replacement.__defaults__ is not original.__defaults__
                    or replacement.__kwdefaults__ is not None
                    or replacement.__closure__ is None
                    or tuple(c.cell_contents for c in replacement.__closure__) != (_materialize_mask_scalar,)):
                raise UnsupportedAdapterVersion('owned HF eager-mask consumer or registry changed')
            return False
        if current is not original:
            raise UnsupportedAdapterVersion('external HF eager-mask consumer must not be overwritten')
    if (not isinstance(current, types.FunctionType) or current.__globals__ is not vars(module)
            or current.__module__ != MODULE or current.__qualname__ != 'eager_mask'
            or current.__closure__ is not None or hasattr(current, '__wrapped__')
            or not _check_defaults(current, module)
            or mapping['eager'] is not current or registry['eager'] is not current
            or hashlib.sha256(inspect.getsource(current).encode()).hexdigest() != FUNCTION_SHA256
            or _code_contract(current.__code__) != _code_contract(_original_code(source, module.__file__))):
        raise UnsupportedAdapterVersion('original HF eager-mask runtime, defaults, or registry changed')
    replacement = _prepare(current, source, module.__file__)
    new_mapping = dict(mapping)
    new_mapping['eager'] = replacement
    # The public patch transaction owns both aliases and the registry table.
    # Every other interface object is preserved verbatim in the shallow copy.
    replace(module, 'eager_mask', replacement, current)
    replace(cls, '_global_mapping', new_mapping, mapping)
    if registry['eager'] is not replacement:
        raise UnsupportedAdapterVersion('effective HF eager-mask registry did not install owned consumer')
    replace_bound_aliases('transformers', 'eager_mask', current, replacement)
    _RECORDS[module] = (current, replacement, _code_contract(replacement.__code__))
    return True


def register(register_module_patch):
    if enabled():
        register_module_patch(MODULE, patch_masking)
