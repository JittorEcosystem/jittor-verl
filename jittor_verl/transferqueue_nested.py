"""Opt-in verl V1 leaf dispatch for pinned TransferQueue sources.

Only the private Tensor predicates change: verl output routing, schema extraction and the encoder's
existing nested-tensor branch accept the frontend's independent nested type.
No Torch membership, payload, tensor computation or encoding format changes.
Source: Ascend/TransferQueue 690b01afb59d3e1a28516e66152a4577dbd66102.
"""
from functools import wraps
import hashlib
import importlib.util
import inspect
import os
from pathlib import Path
import sys
import types

from . import _clone_helper
from ._common import (require_version, required_patch, replace,
                      replace_bound_aliases, UnsupportedAdapterVersion)

FLAG = 'JITTOR_VERL_TRANSFERQUEUE_NESTED'
POLICY = 'verl_v091_transferqueue_nested_leaf_v1'
METADATA = 'transfer_queue.metadata'
SERIAL = 'transfer_queue.utils.serial_utils'
VERL_OUTPUT = 'verl.utils.transferqueue_utils'
MODULE_SHA256 = {
    METADATA: '036ef53637c7cd23fa2f57c7d598a462460e527f3dbcae34d00fab4176107526',
    SERIAL: '6553d726f800bdbcb4d77151122a6bb973e456df278b2c17c2e08556880c1b06',
    VERL_OUTPUT: '5c6bd084352811194e23f21920d4ab2a5bfbb3c0be3faf960126f143425e71ae',
}
VERL_OUTPUT_SHA256 = '39709a9978f3fd43a6be677b5f0702a774cfb1c664bd1df925bfc5ec736c63ed'
SCHEMA_SHA256 = 'f84ad55ae5498cfbc26c591c301cc406c4351c148df39bb81ac5de225c8f171b'
ENCODER_SHA256 = 'a7bcc2eee44a22353af7cad96702f0368aa6515ad93a44e4dcbd803475e533df'
ENCODER_INIT_SHA256 = 'a4f23ea5e3d6e9bda6b50c4ad526d6036c537a6742f55b5f990cd9cbe80b0d51'
VERL_ROOT_SHA256 = '513270d0f054e18b66dce36220d001df3030c94b6967864ad3824fbd9d742285'
VERL_VERSION_SHA256 = '179a5390966e85c2071a87c1b31de13df67460665196f6529f8c4986842f81e5'


def enabled():
    value = os.environ.get(FLAG, '0')
    if value not in ('0', '1'):
        raise UnsupportedAdapterVersion(FLAG + ' must be absent, 0 or 1')
    return value == '1'


def _verl_ready():
    root = sys.modules.get('verl')
    if root is not None:
        if (getattr(root, '__version__', None) is None
                and getattr(getattr(root, '__spec__', None), '_initializing', False)):
            return False
        require_version('verl', {'0.9.1'})
        return True
    # TQ-only storage/controller actors need not import the training package.
    # Admit their explicit opt-in using the actual import source, never a wheel
    # version or an inferred sibling checkout; find_spec does not execute verl.
    try:
        spec = importlib.util.find_spec('verl')
        source = Path(spec.origin) if spec is not None and spec.origin else None
        if source is None or source.name != '__init__.py':
            raise UnsupportedAdapterVersion('Pinned verl source is required for TQ-only actors')
        root_bytes = source.read_bytes()
        version_bytes = (source.parent/'version/version').read_bytes()
    except (OSError, TypeError, ValueError) as error:
        raise UnsupportedAdapterVersion('Pinned verl source is required for TQ-only actors') from error
    if (hashlib.sha256(root_bytes).hexdigest() != VERL_ROOT_SHA256
            or hashlib.sha256(version_bytes).hexdigest() != VERL_VERSION_SHA256):
        raise UnsupportedAdapterVersion('Installed verl source/version differs for TQ-only actor')
    require_version('verl', {'0.9.1'}, source_version=version_bytes.decode().strip())
    return True


def _ready():
    if not enabled() or not _verl_ready():
        return False
    for name, versions in (('transfer_queue', {'0.1.13.dev0'}),
                           ('tensordict', {'0.10.0'})):
        module = sys.modules.get(name)
        if module is None or (getattr(module, '__version__', None) is None
                              and getattr(getattr(module, '__spec__', None), '_initializing', False)):
            return False
        require_version(name, versions)
    return True


def _check_module(module, name):
    if module.__name__ != name or sys.modules.get(name) is not module:
        raise UnsupportedAdapterVersion('TransferQueue module ownership changed')
    try:
        source = inspect.getsourcefile(module)
        payload = Path(source).read_bytes() if source else b''
    except (OSError, TypeError) as error:
        raise UnsupportedAdapterVersion('TransferQueue source is required') from error
    if hashlib.sha256(payload).hexdigest() != MODULE_SHA256[name]:
        raise UnsupportedAdapterVersion('TransferQueue module source changed: ' + name)


def _check_function(function, module, digest):
    if (not isinstance(function, types.FunctionType) or function.__closure__
            or function.__globals__ is not vars(module)):
        raise UnsupportedAdapterVersion('TransferQueue function ownership changed')
    try:
        source = inspect.getsource(function)
    except (OSError, TypeError) as error:
        raise UnsupportedAdapterVersion('TransferQueue function source is required') from error
    if hashlib.sha256(source.encode()).hexdigest() != digest:
        raise UnsupportedAdapterVersion('TransferQueue function source changed')


def _nested_type():
    from jittor.compat.torch import nested_tensor_type
    result = nested_tensor_type()
    if not isinstance(result, type):
        raise UnsupportedAdapterVersion('Actual public nested tensor type required')
    return result


def _same_clone(current, expected):
    if not isinstance(current, types.FunctionType):
        return False
    a, b = current.__code__, expected.__code__
    return (a.co_code == b.co_code and a.co_consts == b.co_consts
            and a.co_names == b.co_names and a.co_freevars == b.co_freevars
            and current.__globals__ is expected.__globals__
            and tuple(c.cell_contents for c in current.__closure__ or ())
            == tuple(c.cell_contents for c in expected.__closure__ or ()))


@required_patch
def patch_metadata(module):
    if not _ready():
        return False
    _check_module(module, METADATA)
    nested = _nested_type()
    current = module.extract_field_schema
    owned = getattr(current, '_jittor_verl_tq_policy', None) == POLICY
    original = getattr(current, '_jittor_verl_original', None) if owned else current
    _check_function(original, module, SCHEMA_SHA256)
    replacement = _clone_helper(original, nested, SCHEMA_SHA256, 1)
    replacement._jittor_verl_tq_policy = POLICY
    if owned:
        if not _same_clone(current, replacement):
            raise UnsupportedAdapterVersion('Owned TransferQueue schema replacement changed')
        return False
    replace(module, 'extract_field_schema', replacement, original)
    replace_bound_aliases('transfer_queue', 'extract_field_schema', original, replacement)
    return True


def _make_encoder_hook(original, nested):
    @wraps(original)
    def enc_hook(self, obj):
        if isinstance(obj, nested):
            return self._encode_tensor(obj)
        return original(self, obj)
    enc_hook._jittor_verl_original = original
    enc_hook._jittor_verl_tq_policy = POLICY
    return enc_hook


@required_patch
def patch_verl_output(module):
    if not _ready():
        return False
    _check_module(module, VERL_OUTPUT)
    nested = _nested_type()
    name = '_async_update_meta_with_output'
    current = getattr(module, name)
    owned = getattr(current, '_jittor_verl_tq_policy', None) == POLICY
    original = getattr(current, '_jittor_verl_original', None) if owned else current
    _check_function(original, module, VERL_OUTPUT_SHA256)
    if not inspect.iscoroutinefunction(original):
        raise UnsupportedAdapterVersion('verl output writer must remain asynchronous')
    replacement = _clone_helper(original, nested, VERL_OUTPUT_SHA256, 1)
    replacement._jittor_verl_tq_policy = POLICY
    if owned:
        if not _same_clone(current, replacement):
            raise UnsupportedAdapterVersion('Owned verl output writer changed')
        return False
    replace(module, name, replacement, original)
    replace_bound_aliases('verl', name, original, replacement)
    return True


@required_patch
def patch_serializer(module):
    if not _ready():
        return False
    _check_module(module, SERIAL)
    nested = _nested_type()
    owner = module.MsgpackEncoder
    if not isinstance(owner, type) or owner.__module__ != SERIAL:
        raise UnsupportedAdapterVersion('TransferQueue encoder class ownership changed')
    _check_function(owner.__init__, module, ENCODER_INIT_SHA256)
    current = owner.enc_hook
    owned = getattr(current, '_jittor_verl_tq_policy', None) == POLICY
    original = getattr(current, '_jittor_verl_original', None) if owned else current
    _check_function(original, module, ENCODER_SHA256)
    replacement = _make_encoder_hook(original, nested)
    encoder = module._encoder
    if type(encoder) is not owner or module._encoder_aux_buffers.get() is not None:
        raise UnsupportedAdapterVersion('TransferQueue encoder is foreign or currently active')
    bound = getattr(encoder.encoder, 'enc_hook', None)
    if (not isinstance(bound, types.MethodType) or bound.__self__ is not encoder
            or bound.__func__ is not current):
        raise UnsupportedAdapterVersion('TransferQueue captured encoder callback changed')
    if owned:
        if not _same_clone(current, replacement):
            raise UnsupportedAdapterVersion('Owned TransferQueue encoder replacement changed')
        return False
    replace(owner, 'enc_hook', replacement, original)
    # msgspec captured a bound callback in __init__; keep the original instance
    # available to the transaction so uninstall restores it without rebuilding.
    updated = owner()
    replace(module, '_encoder', updated, encoder)
    return True


@required_patch
def patch_loaded(module):
    if not _ready():
        return False
    if module.__name__ not in ('verl', 'transfer_queue') or sys.modules.get(module.__name__) is not module:
        raise UnsupportedAdapterVersion('Unexpected TransferQueue integration root')
    changed = False
    for name, callback in ((METADATA, patch_metadata), (SERIAL, patch_serializer),
                           (VERL_OUTPUT, patch_verl_output)):
        target = sys.modules.get(name)
        if target is not None:
            changed = callback(target) or changed
    return changed


def register(register_module_patch):
    if not enabled():
        return
    register_module_patch(METADATA, patch_metadata)
    register_module_patch(SERIAL, patch_serializer)
    register_module_patch(VERL_OUTPUT, patch_verl_output)
    # Both packages may be in progress when the frontend first loads.
    register_module_patch('transfer_queue', patch_loaded)
    register_module_patch('verl', patch_loaded)
