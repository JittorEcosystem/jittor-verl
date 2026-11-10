"""Import-order contracts only; no device or numerical support claims."""
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace

import pytest
import jittor_verl

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('runtime', ['native', 'unowned', 'jittor'])
def test_official_plugin_only_reapplies_owned_frontend(monkeypatch, runtime):
    calls = []
    torch = ModuleType('torch')
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'jittor', None if runtime == 'native' else ModuleType('jittor'))
    frontend = ModuleType('jittor.compat.torch')
    frontend.namespace_owner = lambda module: object() if runtime == 'jittor' and module is torch else None
    patcher = ModuleType('jittor.compat.module_patcher')
    patcher.install_module_patches = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, 'jittor.compat.torch', frontend)
    monkeypatch.setitem(sys.modules, 'jittor.compat.module_patcher', patcher)
    runpy.run_path(str(ROOT/'jittor_verl/cli_bootstrap.py'))
    assert calls == ([{'load_entry_points': True, 'entry_point_names': ('jittor_verl',)}]
                     if runtime == 'jittor' else [])


def test_in_progress_root_is_deferred_without_substituting_distribution_version(monkeypatch):
    root = ModuleType('verl')
    root.__spec__ = SimpleNamespace(_initializing=True)
    monkeypatch.setitem(sys.modules, 'verl', root)
    assert jittor_verl.patch_verl(root) is False
    root.__spec__._initializing = False
    monkeypatch.delenv('JITTOR_VERL_NATIVE_NPU_KERNELS', raising=False)
    monkeypatch.delenv('JITTOR_VERL_FSDP2_RESIDENT_REFERENCE', raising=False)
    with pytest.raises(jittor_verl.UnsupportedAdapterVersion):
        jittor_verl.patch_verl(root)
