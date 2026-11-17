"""HOST configuration regression: no real model or tensor computation."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[1]

def load():
    spec = importlib.util.spec_from_file_location('grpo_cache_cli_contract', ROOT/'tools/reproduction/run_grpo.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

@pytest.mark.parametrize('explicit,parent,expected', [(None,'0','1'), ('0','1','0'), ('1','0','1'), (None,'invalid-parent','1')])
def test_actual_dry_run_propagates_explicit_cache_policy(monkeypatch, tmp_path, explicit, parent, expected, checkpoint=None):
    module = load()
    model = tmp_path/'HOST-model'; model.mkdir(); (model/'config.json').write_text('{"scope":"HOST fixture, never loaded"}')
    train = tmp_path/'HOST-train'; train.write_text('HOST configuration fixture, not training data')
    validation = tmp_path/'HOST-val'; validation.write_text('HOST configuration fixture, not training data')
    output = tmp_path/'output'
    # Only package/original-entry metadata is a fixture; the real CLI parser,
    # environment propagation, original config overrides and manifest run.
    monkeypatch.setattr(module, 'entry_receipt', lambda run: {'scope':'HOST metadata fixture; no original engine executed'})
    monkeypatch.setattr(module.importlib.metadata, 'version', lambda name: 'HOST-metadata-fixture')
    monkeypatch.setattr(module.importlib.metadata, 'distribution', lambda name: SimpleNamespace(read_text=lambda key:'{"scope":"HOST metadata fixture"}'))
    monkeypatch.setattr(module.importlib.metadata, 'distributions', lambda: [])
    monkeypatch.setenv('JITTOR_VERL_HF_ASYNC_USE_CACHE', parent)
    argv = [str(module.__file__), '--model',str(model),'--train',str(train),'--validation',str(validation),'--output',str(output),'--gpus','0,1','--dry-run']
    if explicit is not None: argv += ['--rollout-use-cache',explicit]
    if checkpoint is not None: argv += ['--gradient-checkpointing',checkpoint]
    monkeypatch.setattr(sys, 'argv', argv)
    before = set(sys.modules)
    assert module.main() == 0
    result = json.loads((output/'launch.json').read_text())
    assert result['rollout_cache_flag'] == expected
    assert result['rollout_use_cache'] is (expected == '1')
    assert result['worker_env']['JITTOR_VERL_HF_ASYNC_USE_CACHE'] == expected
    assert result['worker_env']['JITTOR_VERL_JAGGED_LOSS_MASK_SUM'] == '1'
    assert '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_JAGGED_LOSS_MASK_SUM='+json.dumps('1') in result['command']
    assert '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_USE_CACHE='+json.dumps(expected) in result['command']
    assert result['responses_per_prompt'] == 4 and result['max_response_length'] == 512
    assert 'actor_rollout_ref.rollout.n=4' in result['command']
    assert 'trainer.total_training_steps=3' in result['command']
    checkpoint_tokens = [v for v in result['command'] if v.startswith('actor_rollout_ref.model.enable_gradient_checkpointing=')]
    assert len(checkpoint_tokens) == 1
    if checkpoint is not None:
        assert checkpoint_tokens == ['actor_rollout_ref.model.enable_gradient_checkpointing=' + ('true' if checkpoint == '1' else 'false')]
    assert not {name for name in set(sys.modules)-before if name.split('.')[0] in ('torch','jittor')}
    ray_tmp = Path(result['ray_tmp'])
    assert ray_tmp.parent == Path('/tmp') and ray_tmp.name.startswith('jv-ray-')
    ray_tmp.rmdir()

@pytest.mark.parametrize('invalid', ['2','true','-1'])
def test_invalid_cache_flag_rejected_before_any_model_access(monkeypatch, invalid):
    module = load()
    monkeypatch.setattr(sys,'argv',[str(module.__file__),'--model','missing','--train','missing','--validation','missing','--output','missing','--rollout-use-cache',invalid,'--dry-run'])
    with pytest.raises(SystemExit) as error: module.main()
    assert error.value.code == 2

@pytest.mark.parametrize('checkpoint', ['0', '1'])
def test_explicit_original_gradient_checkpointing_preserves_training_scope(monkeypatch, tmp_path, checkpoint):
    test_actual_dry_run_propagates_explicit_cache_policy(monkeypatch, tmp_path, None, '1', '1', checkpoint)
