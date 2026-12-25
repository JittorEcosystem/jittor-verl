"""Offline contracts for opt-in reproducible profile controls."""
import hashlib
import json
import sys
import types
from uuid import UUID

import pytest

from jittor_verl import checkpoint_protocol as protocol, request_schedule, grpo_initial_scale
from jittor_verl._common import UnsupportedAdapterVersion


def test_seeded_replay_matches_archived_request():
    uid = "dabb4e3f3b114b8598e5b47d9f92f29f"
    assert request_schedule.replay_seed(uid, 1, 46) == 7427597732590548098
    assert request_schedule.replay_seed(uid, 0, 46) != 7427597732590548098
    assert request_schedule.replay_seed(uid, 1, 47) != 7427597732590548098


def test_checkpoint_save_only(monkeypatch):
    calls = []
    def save(model_state_dict, model_path, optimizer_state_dict, optim_path, extra_state_dict, extra_path):
        torch.save(model_state_dict, model_path)
        torch.save(optimizer_state_dict, optim_path)
        torch.save(extra_state_dict, extra_path)

    monkeypatch.setitem(save.__globals__, 'torch', types.SimpleNamespace(
        save=lambda x, p, pickle_protocol=2: calls.append((x, p, pickle_protocol))))
    updated = protocol._build(save)
    samples = (1, 'model', 2, 'optimizer', 3, 'extra')
    updated(*samples)
    save(*samples)
    assert calls == [(i, name, mode) for mode in (5, 2)
                     for i, name in enumerate(('model', 'optimizer', 'extra'), 1)]


def test_reject_unknown_writer():
    def foreign(x, file):
        torch.save(x, file)
    with pytest.raises(UnsupportedAdapterVersion):
        protocol._build(foreign)


def test_disabled_and_invalid_protocol(monkeypatch):
    hooks = []
    monkeypatch.delenv('JITTOR_VERL_CHECKPOINT_PROTOCOL5', raising=False)
    protocol.register(lambda *a: hooks.append(a))
    assert not hooks
    monkeypatch.setenv('JITTOR_VERL_CHECKPOINT_PROTOCOL5', '2')
    with pytest.raises(ValueError):
        protocol.register(lambda *a: hooks.append(a))


def test_prompt_streams(monkeypatch, tmp_path):
    prompt = [1, 2]
    key = hashlib.sha256(b'[1,2]').hexdigest()
    rows = [dict(request_id=UUID(int=i+1).hex, replica_rank=i%2, prompt_length=2,
                 prompt_canonical_JSON_SHA256=key) for i in range(8)]
    file = tmp_path/'requests.json'
    file.write_text(json.dumps(rows))
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    monkeypatch.setenv('JITTOR_VERL_REQUEST_SCHEDULE', str(file))
    monkeypatch.setenv('JITTOR_VERL_REQUEST_SCHEDULE_SHA256', digest)
    monkeypatch.setenv('JITTOR_VERL_EXECUTION_EVIDENCE_DIR', str(tmp_path))
    owner = types.SimpleNamespace(config={'seed': 46}, replica_rank=0, global_steps=0)
    def run(moved=None):
        return request_schedule.claim(owner, prompt, {}, 'live', moved)
    assert run() == rows[0]['request_id'] and run() == rows[2]['request_id']
    assert run() is None
    with pytest.raises(RuntimeError):
        run(1)
    owner.global_steps = 1
    assert run() == rows[4]['request_id']
    with pytest.raises(ValueError):
        request_schedule._load(str(file), 'wrong')
    rows[0] = rows[1]
    file.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        request_schedule._load(str(file), hashlib.sha256(file.read_bytes()).hexdigest())


def test_role_scales(monkeypatch, tmp_path):
    scale = grpo_initial_scale
    module = types.ModuleType(scale.ENGINE)
    module.__file__ = __file__
    module.torch = types.SimpleNamespace(distributed=types.SimpleNamespace(get_rank=lambda: 0))
    exec("class FSDPEngine:\n    def _build_model_optimizer(self): return 'original'", vars(module))
    monkeypatch.setattr(scale, 'ENGINE_SHA', hashlib.sha256(open(__file__, 'rb').read()).hexdigest())
    monkeypatch.setitem(sys.modules, 'verl', types.SimpleNamespace(__version__='0.9.1'))
    monkeypatch.setenv('JITTOR_VERL_GRPO_INITIAL_SCALE', '1')
    monkeypatch.setenv('JITTOR_VERL_CRITIC_INITIAL_SCALE', '0.25')
    monkeypatch.setenv('JITTOR_VERL_EXECUTION_EVIDENCE_DIR', str(tmp_path))
    assert scale.patch_engine(module)
    for role, wanted in (('FSDPEngineWithLMHead', 1.), ('FSDPEngineWithValueHead', .25)):
        state = dict(scale=65536., growth_factor=2., backoff_factor=.5, growth_interval=2000, _growth_tracker=0)
        item = type(role, (module.FSDPEngine,), {})()
        item.optimizer = object()
        item.scaler = types.SimpleNamespace(state_dict=state.copy, load_state_dict=state.update,
                                            get_scale=lambda: state['scale'])
        assert item._build_model_optimizer() == 'original'
        assert state['scale'] == wanted

def test_gdpo_inputs_share_the_jagged_advantage_owner(monkeypatch):
    from jittor_verl import jagged_engine_fields as jagged
    source = """class PPOTrainer:
    def _compute_advantage(self, batch, metrics):
        data = data.to_padded_tensor()
        data.non_tensor_batch["uid"] = batch.uid
"""
    def original(self, batch, metrics):
        pass
    monkeypatch.setenv('JITTOR_VERL_GDPO_V1_INPUTS', '1')
    def prepare(text):
        return jagged._prepare(original, text, '<trainer>', 'PPOTrainer', '_compute_advantage')
    assert set(prepare(source).__code__.co_freevars) == {
        '_jittor_pad_data', '_jittor_verl_add_gdpo_inputs'}
    with pytest.raises(UnsupportedAdapterVersion):
        prepare(source.replace('uid', 'missing'))
    monkeypatch.delenv('JITTOR_VERL_GDPO_V1_INPUTS')
    assert prepare(source).__code__.co_freevars == ('_jittor_pad_data',)


def test_npu_value_head_registration(monkeypatch):
    from jittor_verl import valuehead_attention as attention
    monkeypatch.setenv('VERL_DEVICE', 'npu')
    monkeypatch.setenv('JITTOR_VERL_HF_ASYNC_ROLLOUT', '1')
    monkeypatch.setenv('JITTOR_VERL_NATIVE_NPU_KERNELS', '1')
    assert attention.enabled()
    monkeypatch.setenv('JITTOR_VERL_NATIVE_NPU_KERNELS', '0')
    assert not attention.enabled()


def test_single_npu_placement_contract(monkeypatch):
    from jittor_verl import fsdp2_resident_reference as resident
    monkeypatch.setenv('JITTOR_VERL_NPU_SINGLE_RESIDENT', '1')
    monkeypatch.setattr(resident, '_require_runtime', lambda policy: None)
    npu = types.SimpleNamespace(type='npu', index=0)
    torch = types.SimpleNamespace(device=lambda name, index: npu,
                                  npu=types.SimpleNamespace(current_device=lambda: 0),
                                  distributed=types.SimpleNamespace(get_world_size=lambda: 1))
    monkeypatch.setitem(sys.modules, 'torch', torch)
    cfg = types.SimpleNamespace(strategy='fsdp2', param_offload=True)
    weight = types.SimpleNamespace(device=types.SimpleNamespace(type='cpu'))
    def move(device):
        weight.device = device
        return model
    model = types.SimpleNamespace(parameters=lambda: [weight], to=move)
    assert resident._single_npu_residency(model, cfg, resident.POLICY) is model
    assert weight.device.type == 'cpu'
    cfg.param_offload = False
    assert resident._single_npu_residency(model, cfg, resident.POLICY) is model
    assert weight.device == npu
    torch.distributed.get_world_size = lambda: 2
    with pytest.raises(UnsupportedAdapterVersion):
        resident._single_npu_residency(model, cfg, resident.POLICY)
