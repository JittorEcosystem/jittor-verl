"""Host-only placement and dtype contracts for the opt-in GDPO bridge."""
from types import SimpleNamespace

import pytest

from jittor_verl.gdpo_v1_inputs import _on_npu


CPU = SimpleNamespace(type="cpu", index=None)
NPU = SimpleNamespace(type="npu", index=0)
TORCH = SimpleNamespace(
    npu=SimpleNamespace(is_available=lambda: True, current_device=lambda: 0),
    device=lambda name, index: NPU, bool="bool", uint8="uint8", int8="int8",
    int16="int16", int32="int32", int64="int64", float32="float32",
)


class Tensor:
    def __init__(self, device, dtype, size):
        self.device, self.dtype, self.size = device, dtype, size

    def numel(self):
        return self.size

    def to(self, device=None, *, dtype=None):
        return Tensor(device or self.device, dtype or self.dtype, self.size)


@pytest.mark.parametrize("device", [CPU, NPU])
@pytest.mark.parametrize("dtype,size,expected", [
    ("int64", 2048, "float32"),
    ("bool", 1 << 24, "float32"),
    ("int32", (1 << 24) + 1, "int32"),
    ("float16", 2048, "float16"),
    ("float32", 2048, "float32"),
])
def test_response_count_cast_preserves_indices_and_input(device, dtype, size, expected):
    def estimator(token_level_rewards, response_mask, batch):
        assert token_level_rewards.device == response_mask.device == NPU
        assert response_mask.dtype == expected
        assert batch["attention_mask"].dtype == "int64"
        assert batch["attention_mask"].device == NPU
        assert batch["prompts"] is prompts
        return token_level_rewards, token_level_rewards

    prompts = object()
    attention = Tensor(device, "int64", size)
    batch = {"prompts": prompts, "attention_mask": attention}
    mask = Tensor(device, dtype, size)
    result, returns = _on_npu(estimator, TORCH)(Tensor(device, "float32", size), mask, batch=batch)
    assert result is returns
    assert result.device == device
    assert mask.dtype == dtype and mask.device == device
    assert batch["attention_mask"] is attention and attention.device == device


@pytest.mark.parametrize("device,dtype,size,adapt", [
    (NPU, "bool", 1 << 24, True),
    (NPU, "bool", (1 << 24) + 1, False),
    (CPU, "bool", 9, False),
    (NPU, "float32", 9, False),
])
def test_actor_casts_only_boolean_count(device, dtype, size, adapt):
    from jittor_verl.gdpo_v1_inputs import _npu_masked_mean

    mask = Tensor(device, dtype, size)
    calls = []

    def count(*, axis):
        assert axis == (0, 1)
        return SimpleNamespace(to=lambda *, dtype: calls.append(dtype) or 2.0)

    mask.sum = count

    def original(values, arg, axis):
        assert arg is mask and axis == (0, 1)
        return -1

    def numerator(values, arg, axis):
        assert arg is mask and axis == (0, 1) and values == 6
        return values

    result = _npu_masked_mean(original, numerator, TORCH)(6, mask, axis=(0, 1))
    assert result == (6 / (2.0 + 1e-8) if adapt else -1)
    assert calls == (["float32"] if adapt else [])



def test_patches_wait_for_initialized_verl(monkeypatch):
    from jittor_verl import gdpo_v1_inputs as inputs

    monkeypatch.setenv("JITTOR_VERL_GDPO_V1_INPUTS", "1")
    monkeypatch.setenv("JITTOR_VERL_JAGGED_ENGINE_FIELDS", "1")
    monkeypatch.setenv("JT_BACKEND", "acl")
    callbacks = {}
    inputs.register(callbacks.__setitem__)
    assert callbacks == {"verl.trainer.ppo.core_algos": inputs.patch_estimator_placement}

    def original(token_level_rewards, response_mask):
        raise AssertionError("registration must not execute the estimator")

    import hashlib
    import inspect
    import sys
    monkeypatch.setitem(sys.modules, "verl", SimpleNamespace(__version__="0.9.1"))
    monkeypatch.setattr(inputs, "_ESTIMATOR_SHA256",
                        hashlib.sha256(inspect.getsource(original).encode()).hexdigest())
    calls = []
    monkeypatch.setattr(inputs, "patch_actor_masked_mean", calls.append)
    module = SimpleNamespace(ADV_ESTIMATOR_REGISTRY={"gdpo": original},
                             compute_gdpo_outcome_advantage=original, torch=TORCH,
                             verl_F=SimpleNamespace(__name__="verl.utils.torch_functional"))
    assert inputs.patch_estimator_placement(module)
    assert calls == [module.verl_F]
    assert not inputs.patch_estimator_placement(module)
    assert len(calls) == 1


def test_ppo_uses_shared_npu_count_without_gdpo_estimator(monkeypatch):
    import sys
    from jittor_verl import gdpo_v1_inputs as inputs

    monkeypatch.delenv("JITTOR_VERL_GDPO_V1_INPUTS", raising=False)
    monkeypatch.setenv("JITTOR_VERL_JAGGED_ENGINE_FIELDS", "1")
    monkeypatch.setenv("JITTOR_VERL_NATIVE_NPU_KERNELS", "1")
    callbacks = {}
    monkeypatch.setenv("JT_BACKEND", "cuda")
    inputs.register(callbacks.__setitem__)
    assert not callbacks
    monkeypatch.setenv("JT_BACKEND", "acl")
    inputs.register(callbacks.__setitem__)
    assert callbacks == {"verl.trainer.ppo.core_algos": inputs.patch_ppo_masked_mean}
    old, new = object(), object()
    owner = SimpleNamespace(__name__="verl.utils.torch_functional", masked_mean=old)
    losses = SimpleNamespace(masked_mean=old)
    monkeypatch.setitem(sys.modules, "verl.workers.utils.losses", losses)

    def patch(target):
        assert target is owner
        if target.masked_mean is new:
            return False
        target.masked_mean = new
        return True

    def replace(target, name, value, original):
        assert getattr(target, name) is original
        setattr(target, name, value)

    monkeypatch.setattr(inputs, "patch_actor_masked_mean", patch)
    monkeypatch.setattr(inputs, "replace", replace)
    module = SimpleNamespace(verl_F=owner)
    assert inputs.patch_ppo_masked_mean(module)
    assert owner.masked_mean is losses.masked_mean is new
    assert not inputs.patch_ppo_masked_mean(module)
