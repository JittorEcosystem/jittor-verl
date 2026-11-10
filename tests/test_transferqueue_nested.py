"""Private leaf routing and owned lifecycle; host fixtures are not device evidence."""
import ast
import asyncio
from contextvars import ContextVar
import hashlib
import inspect
import os
import pickle
from pathlib import Path
import sys
import types

import numpy as np
import pytest

from _verl_adapter_support import compat, patcher, transaction
from jittor_verl import transferqueue_nested as adapter
from jittor_verl._common import UnsupportedAdapterVersion

FIXTURE = Path(__file__).with_name('_transferqueue_fixture.py')


class Dense:
    is_nested = False
    def __init__(self, values):
        self.values = values
        self.shape = (len(values),)
        self.dtype = 'int64'
    def __len__(self):
        return len(self.values)


class Nested:
    is_nested = True
    def __init__(self, rows):
        self.rows = [Dense(row) for row in rows]
    def unbind(self):
        return tuple(self.rows)
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        return self.rows[index]
    def __reduce__(self):
        raise AssertionError('Nested leaf must not take unknown-type pickle fallback')


class TensorDict(dict):
    batch_size = (2,)
    def select(self, *keys):
        return TensorDict((key, self[key]) for key in keys)


class Encoder:
    def __init__(self, *, enc_hook):
        self.enc_hook = enc_hook
    def encode(self, value):
        return self.enc_hook(value)


@pytest.fixture
def environment(monkeypatch):
    tree = ast.parse(FIXTURE.read_text())
    torch = types.SimpleNamespace(Tensor=Dense)
    metadata = types.ModuleType(adapter.METADATA)
    serial = types.ModuleType(adapter.SERIAL)
    for module in (metadata, serial):
        module.__file__ = str(FIXTURE)
        module.torch = torch
        module.Any = object
        module.TensorDict = TensorDict
        module.TensorDictBase = TensorDict
        module.np = np
        module.pickle = pickle
        module.cloudpickle = types.SimpleNamespace(dumps=lambda obj: b'callable')
        module.msgpack = types.SimpleNamespace(Encoder=Encoder, Ext=lambda kind, payload: (kind, payload))
        module.CUSTOM_TYPE_PICKLE = 1
        module.CUSTOM_TYPE_CLOUDPICKLE = 2
        module.logger = types.SimpleNamespace(warning=lambda *args: None, info=lambda *args: None)
        selected = [node for node in tree.body if
                    isinstance(node, ast.FunctionDef) and module is metadata or
                    isinstance(node, ast.ClassDef) and module is serial]
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(FIXTURE), 'exec'), vars(module))
        monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setitem(adapter.MODULE_SHA256, module.__name__, hashlib.sha256(FIXTURE.read_bytes()).hexdigest())
    serial.MsgpackEncoder._encode_tensor = lambda self, obj: ('tensor', obj)
    serial.MsgpackEncoder._encode_tensordict = lambda self, obj: ('tensordict', obj)
    serial._encoder = serial.MsgpackEncoder()
    serial._encoder_aux_buffers = ContextVar('fixture_encoder_buffers', default=None)
    aliases = types.ModuleType('transfer_queue.client')
    aliases.extract_field_schema = metadata.extract_field_schema
    monkeypatch.setitem(sys.modules, aliases.__name__, aliases)
    for name, version in (('verl', '0.9.1'), ('transfer_queue', '0.1.13.dev0'), ('tensordict', '0.10.0')):
        root = types.ModuleType(name); root.__version__ = version
        monkeypatch.setitem(sys.modules, name, root)
    frontend = types.ModuleType('jittor.compat.torch')
    frontend.nested_tensor_type = lambda: Nested
    monkeypatch.setitem(sys.modules, 'jittor', types.ModuleType('jittor'))
    monkeypatch.setitem(sys.modules, 'jittor.compat', compat)
    monkeypatch.setitem(sys.modules, 'jittor.compat.module_patcher', patcher)
    monkeypatch.setitem(sys.modules, 'jittor.compat.torch', frontend)
    monkeypatch.setenv(adapter.FLAG, '1')
    saved = dict(patcher._REGISTRY)
    patcher._REGISTRY.clear()
    try:
        yield metadata, serial, aliases
    finally:
        patcher.uninstall_module_patches()
        # A required callback can fail before a finder was installed. Release
        # earlier successful callbacks in that failed installation as well.
        patcher.release_module_patch_hooks()
        patcher._REGISTRY.clear(); patcher._REGISTRY.update(saved)


def install():
    adapter.register(patcher.register_module_patch)
    return patcher.install_module_patches(load_entry_points=False)


def test_schema_preserves_original_checks_and_nested_identity(environment):
    metadata, serial, aliases = environment
    value = Nested([[1, 2], [3, 4, 5]])
    data = TensorDict(ids=value)
    assert metadata.extract_field_schema(data)['ids']['is_non_tensor'] is True
    old_schema = metadata.extract_field_schema
    install()
    result = aliases.extract_field_schema(data)['ids']
    assert aliases.extract_field_schema is metadata.extract_field_schema
    assert result == {'dtype': 'int64', 'shape': (2,), 'is_nested': True,
                      'is_non_tensor': False, 'per_sample_shapes': [(2,), (3,)]}
    assert not isinstance(value, Dense)
    with pytest.raises(ValueError, match='batch dimension'):
        metadata.extract_field_schema(TensorDict(ids=Nested([[1]])))
    patcher.uninstall_module_patches()
    assert metadata.extract_field_schema is aliases.extract_field_schema is old_schema


def test_encoder_rebuilds_captured_callback_and_restores_original_instance(environment):
    _, serial, _ = environment
    value = Nested([[1], [2, 3]])
    old_encoder, old_hook = serial._encoder, serial.MsgpackEncoder.enc_hook
    with pytest.raises(AssertionError, match='pickle fallback'):
        old_encoder.encoder.encode(value)
    install()
    updated = serial._encoder
    assert updated is not old_encoder
    assert updated.encoder.enc_hook.__self__ is updated
    assert updated.encoder.encode(value) == ('tensor', value)
    dense = Dense([1])
    assert updated.encoder.encode(dense) == old_encoder.encoder.encode(dense)
    assert updated.encoder.encode('plain') == old_encoder.encoder.encode('plain')
    install()
    assert serial._encoder is updated
    patcher.uninstall_module_patches()
    assert serial._encoder is old_encoder
    assert serial.MsgpackEncoder.enc_hook is old_hook


@pytest.mark.parametrize('damage', ['source', 'schema', 'hook', 'init', 'active', 'captured', 'version'])
def test_changed_sources_ownership_and_active_encoder_fail_closed(environment, monkeypatch, damage):
    metadata, serial, _ = environment
    if damage == 'source': monkeypatch.setitem(adapter.MODULE_SHA256, adapter.METADATA, '0'*64)
    elif damage == 'schema': metadata.extract_field_schema = lambda data: {}
    elif damage == 'hook': serial.MsgpackEncoder.enc_hook = lambda self, obj: None
    elif damage == 'init': serial.MsgpackEncoder.__init__ = lambda self: None
    elif damage == 'active': serial._encoder_aux_buffers.set([])
    elif damage == 'captured': serial._encoder.encoder.enc_hook = lambda obj: None
    elif damage == 'version': sys.modules['transfer_queue'].__version__ = '0.1.14'
    with pytest.raises(UnsupportedAdapterVersion):
        install()


@pytest.mark.parametrize('flag', [None, '0'])
def test_default_off_does_not_register(environment, monkeypatch, flag):
    if flag is None: monkeypatch.delenv(adapter.FLAG)
    else: monkeypatch.setenv(adapter.FLAG, flag)
    calls = []
    adapter.register(lambda *args: calls.append(args))
    assert calls == []


def test_bad_flag_and_partial_import(environment, monkeypatch):
    monkeypatch.setenv(adapter.FLAG, 'yes')
    with pytest.raises(UnsupportedAdapterVersion): adapter.register(lambda *args: None)
    monkeypatch.setenv(adapter.FLAG, '1')
    root = sys.modules['transfer_queue']
    root.__version__ = None; root.__spec__ = types.SimpleNamespace(_initializing=True)
    assert adapter.patch_metadata(environment[0]) is False
    root.__spec__._initializing = False
    with pytest.raises(UnsupportedAdapterVersion): adapter.patch_metadata(environment[0])


def test_forged_owned_markers_are_rejected(environment):
    metadata, serial, _ = environment
    install()
    original = metadata.extract_field_schema._jittor_verl_original
    def impostor(data): return {}
    impostor._jittor_verl_tq_policy = adapter.POLICY
    impostor._jittor_verl_original = original
    metadata.extract_field_schema = impostor
    with pytest.raises(UnsupportedAdapterVersion): adapter.patch_metadata(metadata)
    # Restore our installed reference before owned teardown.
    metadata.extract_field_schema = environment[2].extract_field_schema


@pytest.mark.parametrize('target', ['schema', 'encoder'])
def test_uninstall_preserves_later_external_replacements(environment, target):
    metadata, serial, _ = environment
    install()
    if target == 'schema':
        external = lambda data: {'external': True}
        metadata.extract_field_schema = external
    else:
        external = serial.MsgpackEncoder()
        serial._encoder = external
    with pytest.raises(transaction.TransactionConflict):
        patcher.uninstall_module_patches()
    assert (metadata.extract_field_schema if target == 'schema' else serial._encoder) is external


@pytest.mark.parametrize('damage', ['none', 'source', 'version', 'missing', 'no-spec'])
def test_tq_only_actor_uses_pinned_import_source_without_importing_verl(environment, monkeypatch, tmp_path, damage):
    package = tmp_path/'verl'
    (package/'version').mkdir(parents=True)
    root = package/'__init__.py'
    root.write_bytes(b'raise AssertionError("must not execute this source")\n')
    version = package/'version/version'
    version.write_bytes(b'0.9.1\n')
    monkeypatch.setattr(adapter, 'VERL_ROOT_SHA256', hashlib.sha256(root.read_bytes()).hexdigest())
    monkeypatch.delitem(sys.modules, 'verl')
    monkeypatch.setattr(adapter.importlib.util, 'find_spec', lambda name: SimpleSpec(root) if damage != 'no-spec' else None)
    if damage == 'source': root.write_bytes(b'changed')
    elif damage == 'version': version.write_bytes(b'0.9.2\n')
    elif damage == 'missing': version.unlink()
    if damage == 'none':
        install()
        assert environment[0].extract_field_schema(TensorDict(ids=Nested([[1], [2, 3]])))['ids']['is_nested']
    else:
        with pytest.raises(UnsupportedAdapterVersion): install()
    assert 'verl' not in sys.modules


class SimpleSpec:
    def __init__(self, origin):
        self.origin = str(origin)


@pytest.fixture
def output_module(environment, monkeypatch):
    fixture = Path(__file__).with_name('_verl_transferqueue_fixture.py')
    module = types.ModuleType(adapter.VERL_OUTPUT)
    module.__file__ = str(fixture)
    module.torch = types.SimpleNamespace(Tensor=Dense)
    module.TensorDict, module.BatchMeta = TensorDict, types.SimpleNamespace
    module.NonTensorStack = type('NonTensorStack', (), {})
    module.NonTensorData = type('NonTensorData', (), {'__init__': lambda self, value: setattr(self, 'data', value)})
    module.os = os
    module.time = types.SimpleNamespace(time=lambda: 0)
    module.logger = types.SimpleNamespace(info=lambda *args: None)
    writes = []
    async def put(*, data, metadata):
        writes.append((data, metadata))
        return metadata
    module.tq = types.SimpleNamespace(get_client=lambda: types.SimpleNamespace(async_put=put))
    exec(compile(fixture.read_text(), str(fixture), 'exec'), vars(module))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(adapter.MODULE_SHA256, module.__name__, hashlib.sha256(fixture.read_bytes()).hexdigest())
    aliases = types.ModuleType('verl.output_fixture_alias')
    aliases._async_update_meta_with_output = module._async_update_meta_with_output
    monkeypatch.setitem(sys.modules, aliases.__name__, aliases)
    return module, aliases, writes


def test_verl_async_output_preserves_await_metadata_and_owned_lifecycle(output_module):
    module, aliases, writes = output_module
    original = module._async_update_meta_with_output
    nested = Nested([[1], [2, 3]])
    data = TensorDict(log_probs=nested, dense=Dense([1, 2]),
                      stack=module.NonTensorStack(), metric=module.NonTensorData(3.5))
    meta = types.SimpleNamespace(extra_info={'old': True})
    with pytest.raises(ValueError, match='Unsupported type'):
        asyncio.run(original(data, meta))
    assert not writes
    install()
    patched = module._async_update_meta_with_output
    assert inspect.iscoroutinefunction(patched)
    assert patched.__globals__ is vars(module)
    assert patched.__defaults__ == original.__defaults__
    assert aliases._async_update_meta_with_output is patched
    assert asyncio.run(aliases._async_update_meta_with_output(data, meta, 'actor')) is meta
    assert list(writes[0][0]) == ['log_probs', 'dense', 'stack']
    assert writes[0][0]['log_probs'] is nested and not isinstance(nested, Dense)
    assert meta.extra_info == {'metric': 3.5}
    install()
    assert module._async_update_meta_with_output is patched
    patcher.uninstall_module_patches()
    assert module._async_update_meta_with_output is aliases._async_update_meta_with_output is original


def test_verl_async_output_retains_rejection_empty_and_transport_errors(output_module):
    module, _, writes = output_module
    install()
    writer = module._async_update_meta_with_output
    meta = types.SimpleNamespace(extra_info={'original': 1})
    assert asyncio.run(writer(TensorDict(metric=module.NonTensorData(2)), meta)) is meta
    assert not writes and meta.extra_info == {'original': 1}
    with pytest.raises(ValueError, match='Unsupported type'):
        asyncio.run(writer(TensorDict(invalid=object()), meta))
    async def fail(**kwargs):
        raise OSError('transport failure')
    module.tq = types.SimpleNamespace(get_client=lambda: types.SimpleNamespace(async_put=fail))
    with pytest.raises(OSError, match='transport failure'):
        asyncio.run(writer(TensorDict(log_probs=Nested([[1], [2]])), meta))


@pytest.mark.parametrize('damage', ['module-source', 'function-source', 'foreign-function'])
def test_verl_async_output_fails_closed_on_source_change(output_module, monkeypatch, damage):
    module, _, _ = output_module
    if damage == 'module-source':
        monkeypatch.setitem(adapter.MODULE_SHA256, module.__name__, '0'*64)
    elif damage == 'function-source':
        monkeypatch.setattr(adapter, 'VERL_OUTPUT_SHA256', '0'*64)
    else:
        async def foreign(*args, **kwargs):
            return None
        module._async_update_meta_with_output = foreign
    with pytest.raises(UnsupportedAdapterVersion):
        install()
