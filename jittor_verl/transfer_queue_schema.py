"""Normalize only private TransferQueue notification shape metadata.

Tensor data, storage, indices, tags and the original serializer are untouched.
"""
import functools
import hashlib
import importlib.metadata
import inspect
import operator
from pathlib import Path
import sys
import types

from ._common import UnsupportedAdapterVersion, required_patch, require_version

_MODULE = 'transfer_queue.storage.managers.base'
_CLASS = 'StorageManager'
_METHOD = 'notify_data_update'
_SOURCE_SHA = '3fa69c8063c07a2fd267a2e8d70ecf2b405f2ec6f931a2cc0f93b888f6fff023'
_MODULE_SOURCE_SHA = 'fa01dc8c85587769882a423ec82e598989047e7dcbe5d56d2c96381d3f35813f'
_SUPPORTED = {'0.1.9'}
_OWNED = {}


def _reject(message):
    raise UnsupportedAdapterVersion('TransferQueue schema bridge: ' + message)


def _code_contract(code):
    constants = tuple(_code_contract(value) if isinstance(value, types.CodeType)
                      else value for value in code.co_consts)
    return (code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            code.co_nlocals, code.co_flags, code.co_code, constants,
            code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars,
            getattr(code, 'co_exceptiontable', b''))


def _verify_original(module, original):
    if (not isinstance(original, types.FunctionType)
            or not inspect.iscoroutinefunction(original)
            or original.__module__ != _MODULE
            or original.__name__ != _METHOD
            or original.__qualname__ != _CLASS + '.' + _METHOD
            or original.__globals__ is not vars(module)
            or original.__closure__
            or type(original.__defaults__) is not tuple
            or len(original.__defaults__) != 1 or original.__defaults__[0] is not None
            or original.__kwdefaults__ is not None):
        _reject('unexpected notification method owner or signature')
    try:
        source = inspect.getsource(original)
    except (OSError, TypeError) as error:
        raise UnsupportedAdapterVersion('TransferQueue notification source unavailable') from error
    if hashlib.sha256(source.encode()).hexdigest() != _SOURCE_SHA:
        _reject('notification method source changed')
    filename = vars(module).get('__file__')
    spec = vars(module).get('__spec__')
    if not isinstance(filename, str) or not spec or spec.origin != filename:
        _reject('storage-manager module source origin is unavailable')
    try:
        module_source = Path(filename).read_bytes()
    except OSError as error:
        raise UnsupportedAdapterVersion('TransferQueue module source unavailable') from error
    if hashlib.sha256(module_source).hexdigest() != _MODULE_SOURCE_SHA:
        _reject('storage-manager complete module source changed')
    if Path(inspect.getsourcefile(original)).resolve() != Path(filename).resolve():
        _reject('notification method was loaded from another file')
    # Compile the pinned complete original module without executing imports or
    # class bodies. Its symbol table and docstring constants are the real
    # upstream context; neither source nor runtime constants are normalized.
    compiled = compile(module_source, '<verified-TQ-module>', 'exec',
                       dont_inherit=True, optimize=sys.flags.optimize)
    class_code = next(value for value in compiled.co_consts
                      if isinstance(value, types.CodeType) and value.co_name == _CLASS)
    expected = next(value for value in class_code.co_consts
                    if isinstance(value, types.CodeType) and value.co_name == _METHOD)
    if _code_contract(original.__code__) != _code_contract(expected):
        _reject('notification runtime code changed')


def _schema_for_notification(field_schema):
    if type(field_schema) is not dict:
        _reject('field_schema must be the private dictionary contract')
    result = {}
    for name, field in field_schema.items():
        if type(field) is not dict:
            _reject('each field schema must be a dictionary')
        copied = field.copy()
        shape = copied.get('shape')
        if shape is not None:
            # operator.index preserves actual integer dimensions exactly; no
            # float truncation, inference, padding or invented sequence length.
            copied['shape'] = tuple(operator.index(dimension) for dimension in shape)
        result[name] = copied
    return result


def _make_wrapper(original):
    @functools.wraps(original)
    async def notify(self, partition_id, global_indexes, field_schema,
                     custom_backend_meta=None):
        # Preserve the original no-controller early return: it never consumes
        # field_schema, so the bridge must not inspect that unused payload.
        normalized = (_schema_for_notification(field_schema)
                      if self.controller_info else field_schema)
        return await original(self, partition_id, global_indexes, normalized,
                              custom_backend_meta=custom_backend_meta)
    return notify


@required_patch
def patch_storage_manager(module):
    version = importlib.metadata.version('transferqueue')
    if version not in _SUPPORTED:
        _reject('unsupported installed TransferQueue version: ' + version)
    require_version('transfer_queue', _SUPPORTED, source_version=version)
    if (not isinstance(module, types.ModuleType)
            or vars(module).get('__name__') != _MODULE
            or sys.modules.get(_MODULE) is not module):
        _reject('unexpected storage-manager module identity')
    owner = vars(module).get(_CLASS)
    if (not isinstance(owner, type) or owner.__module__ != _MODULE
            or owner.__qualname__ != _CLASS):
        _reject('unexpected storage-manager class identity')
    current = vars(owner).get(_METHOD)
    record = _OWNED.get(owner)
    if record is not None:
        original, wrapper, code, cells = record
        if current is wrapper:
            if (wrapper.__code__ is not code
                    or type(wrapper.__defaults__) is not tuple
                    or len(wrapper.__defaults__) != 1
                    or wrapper.__defaults__[0] is not None
                    or wrapper.__kwdefaults__ is not None
                    or len(wrapper.__closure__) != len(cells)
                    or any(cell.cell_contents is not expected for cell, expected
                           in zip(wrapper.__closure__, cells))):
                _reject('owned wrapper runtime code or closure changed')
            _verify_original(module, original)
            return False
        if current is not original:
            _reject('notification method was replaced by another owner')
    else:
        original = current
    _verify_original(module, original)
    wrapper = _make_wrapper(original)
    from jittor.compat.module_patcher import patch_method
    patch_method(owner, _METHOD, wrapper, expected=current)
    _OWNED[owner] = (original, wrapper, wrapper.__code__,
                     tuple(cell.cell_contents for cell in wrapper.__closure__))
    return True


def register(register_module_patch=None):
    """Register the owned private bridge through the public module patcher."""
    if register_module_patch is None:
        from jittor.compat.module_patcher import register_module_patch
    register_module_patch(_MODULE, patch_storage_manager)
