"""Bridge a verified legacy custom-op registration to the public TF adapter.

This only transfers registration ownership. The public jittor_transformers
function is installed unchanged; no tensor calculation is implemented here.
"""
import hashlib
import importlib
import inspect
from pathlib import Path
import sys
import types

from ._common import UnsupportedAdapterVersion, required_patch

_CORE_MODULE = 'jittor.compat.integrations'
_CORE_FUNCTION = '_transformers_grouped_mm_fallback'
_CORE_SOURCE_SHA = '04c7de56fb4f415076fa9111681d8ff1b9ed3a9bf1d6855214983d01286f6d1d'
_TF_MODULE = 'jittor_transformers.custom_ops'
# The newer implementation accepts both the schema's offs and legacy offsets.
_CORE_OFFS_SHA = 'ef5539162d3d0af143f7a7a2a2bdab9aa0166dd61ba4373017528c3205e2857f'
# Jittor f722430a also scopes allocations to the input device.
_CORE_PLACEMENT_SHA = '6050a5fa8cbd7ff23cbe120c07e0f1a821df125196d43bed8021b74a840c3b8b'
# Audited variants differ only in how an existing core-owned op is handled.
_TF_MODULE_SOURCE_SHAS = frozenset({
    '0b8b92926126ced26968773e32feb6f896e84f897d681ebec257e6af1ff54600',
    'e8da27c9918b529c8be7a318eb342657a098eed6739854eab026c72cd1c14ff2',
})
_TF_FUNCTION_SOURCE_SHA = '995d8f6c0f80cffbd8e7dabed21fff37ad513efaaece647876b2038f2e066c41'
_OPERATOR = 'transformers::grouped_mm_fallback'


def _code_contract(code):
    constants = tuple(_code_contract(value) if isinstance(value, types.CodeType)
                      else value for value in code.co_consts)
    return (code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            code.co_nlocals, code.co_flags, code.co_code, constants,
            code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars,
            getattr(code, 'co_exceptiontable', b''))


def _reject(message):
    raise UnsupportedAdapterVersion('Transformers registration bridge: ' + message)


def _module_identity(module, expected_name):
    if (not isinstance(module, types.ModuleType)
            or vars(module).get('__name__') != expected_name
            or sys.modules.get(expected_name) is not module):
        _reject('unexpected module identity for ' + expected_name)


def _function_identity(module, name, source_sha):
    value = vars(module).get(name)
    if (not isinstance(value, types.FunctionType)
            or value.__module__ != module.__name__
            or value.__name__ != name or value.__qualname__ != name
            or value.__globals__ is not vars(module)
            or value.__closure__ or value.__annotations__):
        _reject('unexpected function owner for ' + name)
    try:
        source = inspect.getsource(value)
    except (OSError, TypeError) as error:
        raise UnsupportedAdapterVersion('Transformers registration source unavailable') from error
    digest = hashlib.sha256(source.encode()).hexdigest()
    current_core = (name == _CORE_FUNCTION and source_sha == _CORE_SOURCE_SHA
                    and digest in (_CORE_OFFS_SHA, _CORE_PLACEMENT_SHA))
    if not current_core and digest != source_sha:
        _reject('function source changed for ' + name)
    if current_core:
        defaults, keywords = value.__defaults__, value.__kwdefaults__
        if (type(defaults) is not tuple or len(defaults) != 1 or defaults[0] is not None
                or type(keywords) is not dict or list(keywords) != ['offsets']
                or keywords['offsets'] is not None):
            _reject('unexpected defaults for ' + name)
    elif value.__defaults__ is not None or value.__kwdefaults__ is not None:
        _reject('unexpected function owner for ' + name)
    # Only an already SHA-verified function definition is compiled, never its
    # body called. Runtime __code__ replacement cannot borrow a trusted file.
    namespace = {}
    exec(compile(source, '<verified-transformers-registration>', 'exec'), namespace)
    expected = namespace.get(name)
    if (not isinstance(expected, types.FunctionType)
            or _code_contract(value.__code__) != _code_contract(expected.__code__)
            or value.__defaults__ != expected.__defaults__
            or value.__kwdefaults__ != expected.__kwdefaults__):
        _reject('runtime function code changed for ' + name)
    return value


def _public_tf_function():
    module = importlib.import_module(_TF_MODULE)
    _module_identity(module, _TF_MODULE)
    filename = vars(module).get('__file__')
    spec = vars(module).get('__spec__')
    if not isinstance(filename, str) or not spec or spec.origin != filename:
        _reject('public TF source origin is unavailable')
    try:
        source = Path(filename).read_bytes()
    except OSError as error:
        raise UnsupportedAdapterVersion('Public TF source cannot be read') from error
    if hashlib.sha256(source).hexdigest() not in _TF_MODULE_SOURCE_SHAS:
        _reject('public TF custom_ops module source changed')
    function = _function_identity(module, 'grouped_mm', _TF_FUNCTION_SOURCE_SHA)
    if Path(inspect.getsourcefile(function)).resolve() != Path(filename).resolve():
        _reject('public TF function was loaded from another file')
    return function


@required_patch
def bridge_custom_ops(module):
    """Run before the public TF callback, inside its public patch transaction."""
    _module_identity(module, _CORE_MODULE)
    original = vars(module).get('_CUSTOM_OP_OVERRIDES')
    if type(original) is not dict:
        _reject('custom-op registry is not the expected dictionary')
    target = _public_tf_function()
    previous = original.get(_OPERATOR)
    # The canonical function is verified even on repeats: idempotency must not
    # conceal runtime replacement of its previously trusted code or metadata.
    canonical = _function_identity(module, _CORE_FUNCTION, _CORE_SOURCE_SHA)
    if previous is target:
        return False
    if previous is not canonical:
        _reject('custom-op registration has another owner')
    from jittor.compat.module_patcher import patch_method
    patch_method(module, '_CUSTOM_OP_OVERRIDES',
                 {**original, _OPERATOR: target}, expected=original)
    return True


def register():
    """Register before install_module_patches loads the public TF registrar."""
    from jittor.compat.module_patcher import register_module_patch
    register_module_patch(_CORE_MODULE, bridge_custom_ops)
