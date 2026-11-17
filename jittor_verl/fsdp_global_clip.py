"""Default-off private VERL CUDA consumer of public gradient clipping.

No clipping arithmetic or framework state belongs in this adapter. The original
CPU/empty/mixed-device path is delegated to the pinned upstream callable.
"""
from functools import wraps
import hashlib
import inspect
import os
from pathlib import Path
import sys
import types
import weakref

from ._common import (UnsupportedAdapterVersion, require_version, required_patch,
                      replace, replace_bound_aliases)
from .jagged_loss_mask import _code_contract

ROOT = 'verl'
MODULE = 'verl.utils.fsdp_utils'
SOURCE_SHA256 = '7cb46c36f46269ae89fd8be861ab37fdb05eaa3742fd96df74145989dfe9cd78'
FUNCTION = 'fsdp2_clip_grad_norm_'
FUNCTION_SHA256 = '256c4e4ed72add1c762341571d9363d0f5af8799390c3f10fe2c522d2ef17f7b'
SUPPORTED_VERSIONS = frozenset(('0.9.1',))
FLAG = 'JITTOR_VERL_FSDP_GLOBAL_CLIP'
_RECORDS = weakref.WeakKeyDictionary()


def enabled():
    flag = os.environ.get(FLAG, '0')
    if flag not in ('0', '1'):
        raise UnsupportedAdapterVersion(FLAG + ' must be absent, 0 or 1')
    return flag == '1'


def _original_code(source, filename):
    code = compile(source, filename, 'exec', dont_inherit=True,
                   optimize=sys.flags.optimize)
    return next(value for value in code.co_consts
                if isinstance(value, types.CodeType) and value.co_name == FUNCTION)


def _wrap(original, torch):
    @wraps(original)
    def clip(parameters, max_norm, norm_type=2.0,
             error_if_nonfinite=False, foreach=None):
        # The original function likewise consumes a generator exactly once.
        values = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
        if (callable(getattr(torch, 'compat_report_torch_api_version', None))
                and values and all(torch.device(str(value.device)).type == 'cuda' for value in values)):
            return torch.nn.utils.clip_grad_norm_(values, max_norm,
                norm_type=norm_type, error_if_nonfinite=error_if_nonfinite,
                foreach=foreach)
        return original(values, max_norm, norm_type, error_if_nonfinite, foreach)
    return clip


def _valid_defaults(function):
    return (function.__defaults__ == (2.0, False, None)
            and tuple(type(value) for value in function.__defaults__)
                == (float, bool, type(None))
            and function.__kwdefaults__ is None)


@required_patch
def patch_module(module):
    if not enabled():
        return False
    require_version(ROOT, SUPPORTED_VERSIONS)
    if (not isinstance(module, types.ModuleType) or module.__name__ != MODULE
            or sys.modules.get(MODULE) is not module
            or vars(module).get('torch') is not sys.modules.get('torch')):
        raise UnsupportedAdapterVersion('canonical VERL CUDA clip module/frontend changed')
    filename = Path(module.__file__)
    source = filename.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise UnsupportedAdapterVersion('original VERL CUDA clip module source changed')
    torch = vars(module)['torch']
    if not callable(torch.nn.utils.clip_grad_norm_):
        raise UnsupportedAdapterVersion('public gradient clip delegate is unavailable')
    current = vars(module).get(FUNCTION)
    previous = _RECORDS.get(module)
    if previous is not None:
        original, replacement, contract = previous
        if current is replacement:
            expected = _wrap(original, torch)
            if (current.__globals__ is not globals()
                    or current.__wrapped__ is not original
                    or _code_contract(current.__code__) != contract
                    or current.__code__ is not expected.__code__
                    or not _valid_defaults(current)
                    or tuple(cell.cell_contents for cell in current.__closure__ or ())
                        != tuple(cell.cell_contents for cell in expected.__closure__ or ())):
                raise UnsupportedAdapterVersion('owned VERL CUDA clip consumer changed')
            return False
        if current is not original:
            raise UnsupportedAdapterVersion('external VERL CUDA clip owner must not be overwritten')
    original = current
    if (not isinstance(original, types.FunctionType)
            or original.__globals__ is not vars(module)
            or original.__module__ != MODULE or original.__qualname__ != FUNCTION
            or original.__closure__ is not None or hasattr(original, '__wrapped__')
            or not _valid_defaults(original)
            or hashlib.sha256(inspect.getsource(original).encode()).hexdigest() != FUNCTION_SHA256
            or _code_contract(original.__code__) != _code_contract(_original_code(source, str(filename)))):
        raise UnsupportedAdapterVersion('original VERL CUDA clip runtime/owner changed')
    replacement = _wrap(original, torch)
    replace(module, FUNCTION, replacement, original)
    replace_bound_aliases(ROOT, FUNCTION, original, replacement)
    _RECORDS[module] = (original, replacement, _code_contract(replacement.__code__))
    return True


@required_patch
def patch_deferred(module):
    if not enabled():
        return False
    root = sys.modules.get(ROOT)
    if root is not None and '__version__' not in vars(root):
        return False
    return patch_module(module)


@required_patch
def patch_root(module):
    if not enabled():
        return False
    if module.__name__ != ROOT or sys.modules.get(ROOT) is not module:
        raise UnsupportedAdapterVersion('canonical VERL root changed')
    if '__version__' not in vars(module):
        return False
    require_version(ROOT, SUPPORTED_VERSIONS)
    helper = sys.modules.get(MODULE)
    return False if helper is None else patch_module(helper)


def register(register_module_patch):
    if enabled():
        register_module_patch(MODULE, patch_deferred)
        register_module_patch(ROOT, patch_root)
