"""Host guards for the opt-in single-request cached actor."""
from types import SimpleNamespace
import sys

import pytest

from jittor_verl import cuda_cached_decode as decode


def test_only_enabled_on_cached_cuda_actor(monkeypatch):
    server = SimpleNamespace(backend="cuda", is_teacher_model=False)
    monkeypatch.delenv("JITTOR_VERL_CUDA_GQA_DECODE", raising=False)
    assert not decode.enabled(server, True, None)
    monkeypatch.setenv("JITTOR_VERL_CUDA_GQA_DECODE", "1")
    assert decode.enabled(server, True, None)
    for cache, prompt in [(False, None), (True, 0)]:
        with pytest.raises(ValueError):
            decode.enabled(server, cache, prompt)
    for backend, teacher in [("npu", False), ("cuda", True)]:
        server.backend, server.is_teacher_model = backend, teacher
        with pytest.raises(ValueError):
            decode.enabled(server, True, None)


def test_reject_model_and_stale_cache_before_kernel(monkeypatch):
    model = SimpleNamespace(training=False, config=SimpleNamespace(model_type="qwen3_5"))
    with pytest.raises(ValueError):
        decode._layers(model)
    server = SimpleNamespace(model=model, global_steps=2, _weight_generation=3,
                             _gqa_generation=(id(model), 2, 2))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(is_grad_enabled=lambda: False))
    with pytest.raises(RuntimeError, match="stale"):
        decode.forward(server, {"past_key_values": object()})
    server._updating = True
    with pytest.raises(RuntimeError, match="frozen"):
        decode.forward(server, {})
