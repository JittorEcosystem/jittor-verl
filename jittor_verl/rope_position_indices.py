"""Private position metadata consumers using public integer index coordinates.

Only two source-pinned tuple boolean assignment indices are normalized. The
original position construction, right-hand values and public Tensor APIs stay
unchanged; no model forward or attention formula is replaced.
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
from .jagged_engine_fields import _original_code
from .jagged_loss_mask import _code_contract
from .jagged_positions import _position_is_dense, _position_requires_grad

FLAG = 'JITTOR_VERL_ROPE_POSITION_INDICES'
HF = 'transformers.models.qwen3_vl.modeling_qwen3_vl'
AGENT = 'verl.experimental.agent_loop.agent_loop'
SPECS = {
    HF: ('transformers', '5.9.0', 'cd73d77f387529f2e766b9c1fba3ff9be06379336f90a5aedb3c3dec13160905',
         'Qwen3VLModel', 'get_rope_index', (None, None, None),
         'position_ids[:, batch_idx, attention_mask[batch_idx].bool()]', 2),
    AGENT: ('verl', '0.9.1', 'eb2196253a0b5392432b509fb4e4e21da8af4842e6f0a950f52bbd130d5834de',
            'AgentLoopWorker', '_compute_position_ids', (None,),
            'text_position_ids[0, valid_mask]', 1),
}
_RECORDS = weakref.WeakKeyDictionary()


def enabled():
    value = os.environ.get(FLAG, '0')
    if value not in ('0', '1'):
        raise UnsupportedAdapterVersion(FLAG + ' must be absent, 0 or 1')
    return value == '1'


def _boolean_positions(mask, torch):
    if (not _position_is_dense(mask, torch) or mask.dim() != 1
            or mask.dtype != torch.bool or _position_requires_grad(mask, torch) is not False):
        raise ValueError('private position index requires an actual no-grad boolean row')
    indices = torch.nonzero(mask, as_tuple=True)
    if not isinstance(indices, tuple) or len(indices) != 1:
        raise ValueError('public nonzero changed its one-dimensional coordinate contract')
    result = indices[0]
    if (not _position_is_dense(result, torch) or result.dim() != 1
            or result.dtype not in (torch.int32, torch.int64)
            or result.device != mask.device or _position_requires_grad(result, torch) is not False):
        raise ValueError('public nonzero changed integer coordinate device or gradient metadata')
    return result


def _prepare(original, source, filename, owner_name, name, expression, index):
    tree = ast.parse(source)
    owner = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == owner_name)
    function = next(x for x in owner.body if isinstance(x, ast.FunctionDef) and x.name == name)
    expected = ast.parse(expression, mode='eval').body
    expected.ctx = ast.Store()
    matches = [x for x in ast.walk(function) if isinstance(x, ast.Subscript)
               and ast.dump(x) == ast.dump(expected)]
    if function.decorator_list or len(matches) != 1:
        raise UnsupportedAdapterVersion('original private position assignment changed')
    item = matches[0].slice.elts[index]
    matches[0].slice.elts[index] = ast.copy_location(ast.Call(
        func=ast.Name(id='_jittor_boolean_positions', ctx=ast.Load()),
        args=[item, ast.Name(id='torch', ctx=ast.Load())], keywords=[]), item)
    function.returns = None
    for arg in function.args.posonlyargs + function.args.args + function.args.kwonlyargs:
        arg.annotation = None
    if function.args.vararg is not None:
        function.args.vararg.annotation = None
    if function.args.kwarg is not None:
        function.args.kwarg.annotation = None
    function.args.defaults = [ast.Constant(None) for _ in function.args.defaults]
    factory = ast.parse('def _make(_jittor_boolean_positions):\n    pass\n')
    factory.body[0].body = [function, ast.Return(ast.Name(id=name, ctx=ast.Load()))]
    ast.fix_missing_locations(factory)
    namespace = {}
    exec(compile(factory, filename, 'exec', dont_inherit=True), original.__globals__, namespace)
    result = namespace['_make'](_boolean_positions)
    update_wrapper(result, original)
    result.__defaults__, result.__kwdefaults__ = original.__defaults__, original.__kwdefaults__
    return result


@required_patch
def patch_module(module):
    if not enabled():
        return False
    if (not isinstance(module, types.ModuleType) or module.__name__ not in SPECS
            or sys.modules.get(module.__name__) is not module):
        raise UnsupportedAdapterVersion('unknown canonical position consumer module')
    package, version, digest, owner_name, name, defaults, expression, index = SPECS[module.__name__]
    require_version(package, frozenset((version,)))
    filename = Path(module.__file__)
    source = filename.read_bytes()
    if hashlib.sha256(source).hexdigest() != digest:
        raise UnsupportedAdapterVersion('original position consumer source changed')
    owner = vars(module).get(owner_name)
    current = vars(owner).get(name) if isinstance(owner, type) else None
    previous = _RECORDS.get(module)
    if previous is not None:
        original, replacement, contract = previous
        if current is replacement:
            if (current.__globals__ is not vars(module) or _code_contract(current.__code__) != contract
                    or current.__defaults__ != defaults or current.__kwdefaults__ is not None
                    or tuple(c.cell_contents for c in (current.__closure__ or ())) != (_boolean_positions,)):
                raise UnsupportedAdapterVersion('owned position consumer changed')
            return False
        if current is not original:
            raise UnsupportedAdapterVersion('external position consumer must not be overwritten')
    if (not isinstance(current, types.FunctionType) or current.__globals__ is not vars(module)
            or current.__module__ != module.__name__ or current.__qualname__ != owner_name + '.' + name
            or current.__closure__ is not None or hasattr(current, '__wrapped__')
            or current.__defaults__ != defaults or current.__kwdefaults__ is not None
            or _code_contract(current.__code__) != _code_contract(
                _original_code(source, str(filename), owner_name, name))):
        raise UnsupportedAdapterVersion('original position consumer runtime or owner changed')
    replacement = _prepare(current, source, str(filename), owner_name, name, expression, index)
    replace(owner, name, replacement, current)
    _RECORDS[module] = (current, replacement, _code_contract(replacement.__code__))
    return True


def register(register_module_patch):
    if enabled():
        for name in SPECS:
            register_module_patch(name, patch_module)
