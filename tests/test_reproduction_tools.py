"""Launch-plan safety contracts; these fixtures do not claim GPU acceptance."""
import importlib.util
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_dry_run_retains_bounded_workload_and_never_launches(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location('reproduction_launcher', ROOT/'tools/reproduction/run_grpo.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = tmp_path/'model'; model.mkdir(); (model/'config.json').write_text('{}')
    train = tmp_path/'train.parquet'; train.write_bytes(b'fixture')
    valid = tmp_path/'test.parquet'; valid.write_bytes(b'fixture-validation')
    output = tmp_path/'evidence'
    monkeypatch.setattr(module.importlib.metadata, 'version', lambda name: 'host-fixture')
    monkeypatch.setattr(module.importlib.metadata, 'distribution', lambda name: SimpleNamespace(read_text=lambda key: '{}'))
    monkeypatch.setattr(module, 'entry_receipt', lambda run: {'path': 'host-fixture', 'sha256': run['entry_source_sha256']})
    monkeypatch.setattr(module.subprocess, 'check_output', lambda command, **kwargs: 'host-fixture\n')
    monkeypatch.setattr(module.subprocess, 'run', lambda *args, **kwargs: pytest.fail('dry-run launched a worker'))
    monkeypatch.setattr(module.tempfile, 'mkdtemp', lambda **kwargs: str(tmp_path/'ray'))
    monkeypatch.setattr(sys, 'argv', ['run_grpo', '--model', str(model), '--train', str(train),
        '--validation', str(valid), '--output', str(output), '--dry-run'])
    assert module.main() == 0
    plan = json.loads((output/'launch.json').read_text())
    assert plan['command'][:3] == [sys.executable, '-m', 'verl.trainer.main_ppo']
    assert 'algorithm.adv_estimator=grpo' in plan['command']
    assert 'trainer.total_training_steps=3' in plan['command']
    assert 'trainer.n_gpus_per_node=2' in plan['command']
    assert 'hydra.run.dir=' + str(output/'hydra') in plan['command']
    assert 'actor_rollout_ref.actor.optim.optimizer_impl=grpo_observer' in plan['command']
    assert plan['worker_env']['VERL_CORRECT_JAGGED_POSITIONS'] == '1'
    assert plan['worker_env']['PYTHONPATH'].split(module.os.pathsep)[0] == str(ROOT)
    assert 'jittor-tensordict' in plan['packages']
    assert not any('${' in arg for arg in plan['command'])
    assert not (output/'proof.json').exists()
    with pytest.raises(SystemExit):
        module.main()
    duplicate_output = tmp_path/'duplicate-device-run'
    monkeypatch.setattr(sys, 'argv', ['run_grpo', '--model', str(model), '--train', str(train),
        '--validation', str(valid), '--output', str(duplicate_output), '--gpus', '0,0', '--dry-run'])
    with pytest.raises(SystemExit):
        module.main()
    assert not duplicate_output.exists()


def test_entry_receipt_rejects_different_installed_bytes(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location('reproduction_entry', ROOT/'tools/reproduction/run_grpo.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    package = tmp_path/'verl'; (package/'trainer').mkdir(parents=True)
    entry = package/'trainer/main_ppo.py'; entry.write_bytes(b'original entry')
    monkeypatch.setattr(module.importlib.util, 'find_spec', lambda name:
                        SimpleNamespace(submodule_search_locations=[str(package)]))
    run = {'entry_source_sha256': hashlib.sha256(entry.read_bytes()).hexdigest()}
    assert module.entry_receipt(run)['sha256'] == run['entry_source_sha256']
    entry.write_bytes(b'changed entry')
    with pytest.raises(RuntimeError, match='differs'):
        module.entry_receipt(run)


def test_actor_archive_is_opt_in_and_binds_loaded_source(monkeypatch, tmp_path):
    from jittor_verl import cuda_evidence
    from types import ModuleType
    monkeypatch.delenv(cuda_evidence.ARCHIVE_FLAG, raising=False)
    cuda_evidence.write_execution_evidence('rollout', {'fallback_after': {'count': 0}})
    assert not list(tmp_path.iterdir())
    source = tmp_path/'source.py'; source.write_bytes(b'actual loaded source')
    module = ModuleType('jittor_audit_fixture'); module.__file__ = str(source)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    output = tmp_path/'archive'
    monkeypatch.setenv(cuda_evidence.ARCHIVE_FLAG, str(output))
    cuda_evidence.write_execution_evidence('rollout', {'fallback_after': {'count': 0}})
    receipt = json.loads(next(output.glob('sources-*.json')).read_text())
    assert receipt['loaded_file_sha256'][str(source)] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert json.loads(next(output.glob('rollout-*.jsonl')).read_text())['fallback_after']['count'] == 0
    monkeypatch.setenv(cuda_evidence.ARCHIVE_FLAG, 'relative-output')
    with pytest.raises(ValueError, match='absolute'):
        cuda_evidence.write_execution_evidence('rollout', {})
    monkeypatch.setenv(cuda_evidence.ARCHIVE_FLAG, str(ROOT/'forbidden-artifacts'))
    with pytest.raises(ValueError, match='outside'):
        cuda_evidence.write_execution_evidence('rollout', {})


def test_candidate_cuda_evidence_requires_jittor_allocation_identity():
    spec = importlib.util.spec_from_file_location('reproduction_identity', ROOT/'tools/reproduction/run_grpo.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cuda = {'pointer_memory_type': 2, 'GPU_UUID': 'GPU-fixture', 'is_jittor_tensor': True}
    assert module.valid_cuda([cuda])
    assert not module.valid_cuda([dict(cuda, is_jittor_tensor=False)])
    assert not module.valid_cuda([dict(cuda, pointer_memory_type=1)])
    assert not module.valid_cuda([])
