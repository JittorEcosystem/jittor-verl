"""Host rejection contracts only; real pointers are checked by CUDA acceptance."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest


def load():
    source = Path(__file__).resolve().parents[1] / 'jittor_verl/cuda_evidence.py'
    spec = importlib.util.spec_from_file_location('cuda_evidence_inputs', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def forbidden(*args, **kwargs):
    raise AssertionError('Rejected input must not convert, synchronize, or query CUDA')


@pytest.mark.parametrize('device', ['cpu', 'cpu:0', 'npu:0', SimpleNamespace(type='cpu')])
def test_non_cuda_device_rejects_before_storage_or_driver(monkeypatch, device):
    module = load()
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        as_tensor=forbidden, no_grad=forbidden, cuda=SimpleNamespace(synchronize=forbidden)))
    monkeypatch.setattr(module.ctypes, 'CDLL', forbidden)
    with pytest.raises(RuntimeError, match='requires a real CUDA tensor'):
        module.tensor_cuda_evidence(SimpleNamespace(device=device))


def test_unknown_cuda_storage_rejects_before_conversion_or_driver(monkeypatch):
    module = load()
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        as_tensor=forbidden, no_grad=forbidden, cuda=SimpleNamespace(synchronize=forbidden)))
    monkeypatch.setitem(sys.modules, 'jittor', None)
    monkeypatch.setattr(module.ctypes, 'CDLL', forbidden)
    with pytest.raises(TypeError, match='supported tensor storage accessor'):
        module.tensor_cuda_evidence(SimpleNamespace(device='cuda:0'))
