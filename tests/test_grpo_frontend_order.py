"""HOST startup-order controls only; no framework/Tensor/JIT execution."""
import importlib
import os
import sys
import types
import pytest

KEYS=('JITTOR_TORCH_SHIM','JITTOR_TORCH_PROJECT_ROOT','JITTOR_TORCH_RUNTIME_ROOT')

@pytest.fixture
def startup_fixture(monkeypatch):
    entry=importlib.import_module('jittor_verl.grpo_entry')
    monkeypatch.delitem(sys.modules,'torch',raising=False)
    monkeypatch.delitem(sys.modules,'jittor',raising=False)
    values=dict(zip(KEYS,('1','/original-project','/original-runtime')))
    for key,value in values.items():monkeypatch.setenv(key,value)
    monkeypatch.setenv('JT_USE_CUDA','1')
    calls=[]
    native=types.ModuleType('jittor')
    frontend=types.ModuleType('torch')
    real_import=entry.importlib.import_module
    def load(name,*args,**kwargs):
        if name=='jittor':
            assert not any(key in os.environ for key in KEYS)
            assert os.environ['JT_USE_CUDA']=='1'
            calls.append('native')
            monkeypatch.setitem(sys.modules,'jittor',native)
            return native
        if name=='torch':
            assert {key:os.environ.get(key)for key in KEYS}==values
            assert calls==['native','bridge']
            calls.append('torch')
            return frontend
        return real_import(name,*args,**kwargs)
    monkeypatch.setattr(entry.importlib,'import_module',load)
    def bridge():
        assert not any(key in os.environ for key in KEYS)
        assert 'jittor'in sys.modules
        calls.append('bridge')
    return entry,values,calls,bridge,native,frontend,load


def test_native_then_bridge_then_public_torch_activation(startup_fixture):
    entry,values,calls,bridge,_,frontend,_=startup_fixture
    assert entry._prime_frontend(bridge)is frontend
    assert calls==['native','bridge','torch']
    assert {key:os.environ.get(key)for key in KEYS}==values
    assert os.environ['JT_USE_CUDA']=='1'


def test_native_error_restores_activation_requests(startup_fixture,monkeypatch):
    entry,values,calls,bridge,_,_,_=startup_fixture
    def broken(name):
        calls.append(name)
        raise RuntimeError('native failed')
    monkeypatch.setattr(entry.importlib,'import_module',broken)
    with pytest.raises(RuntimeError,match='native failed'):entry._prime_frontend(bridge)
    assert {key:os.environ.get(key)for key in KEYS}==values
    assert calls==['jittor']


def test_bridge_error_restores_flags_without_importing_torch(startup_fixture):
    entry,values,calls,_,_,_,_=startup_fixture
    def broken_bridge():
        calls.append('broken-bridge')
        raise RuntimeError('bridge failed')
    with pytest.raises(RuntimeError,match='bridge failed'):entry._prime_frontend(broken_bridge)
    assert calls==['native','broken-bridge']
    assert {key:os.environ.get(key)for key in KEYS}==values


def test_unset_activation_requests_stay_unset(startup_fixture,monkeypatch):
    entry,values,calls,bridge,_,_,_=startup_fixture
    for key in KEYS:monkeypatch.delenv(key)
    def load(name):
        assert not any(key in os.environ for key in KEYS)
        if name=='jittor':monkeypatch.setitem(sys.modules,'jittor',types.ModuleType('jittor'))
        return types.ModuleType(name)
    monkeypatch.setattr(entry.importlib,'import_module',load)
    entry._prime_frontend(bridge)
    assert not any(key in os.environ for key in KEYS)


def test_external_preloaded_torch_is_rejected(startup_fixture,monkeypatch):
    entry,_,calls,bridge,_,frontend,_=startup_fixture
    monkeypatch.setitem(sys.modules,'torch',frontend)
    with pytest.raises(RuntimeError,match='external Torch'):entry._prime_frontend(bridge)
    assert calls==[]


def test_owned_preloaded_namespace_uses_public_owner_and_existing_hook(startup_fixture,monkeypatch):
    entry,_,calls,_,native,frontend,_=startup_fixture
    monkeypatch.setitem(sys.modules,'jittor',native)
    monkeypatch.setitem(sys.modules,'torch',frontend)
    public=types.ModuleType('jittor.compat.torch')
    public.namespace_owner=lambda module:'owned' if module is frontend else None
    monkeypatch.setitem(sys.modules,public.__name__,public)
    assert entry._prime_frontend(lambda:calls.append('existing-bridge'))is frontend
    assert calls==['existing-bridge']
