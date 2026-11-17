"""Real JSONL write/read contracts without importing any framework."""
import ast
import importlib
import json
import os
from pathlib import Path
import pytest


def test_actual_JSONL_appends_and_preserves_caller_fields(monkeypatch,tmp_path):
    helper=importlib.import_module('jittor_verl.cuda_evidence')
    monkeypatch.setenv('JITTOR_VERL_EXECUTION_EVIDENCE_DIR',str(tmp_path/'execution'))
    path=Path(helper.write_execution_evidence('training-diagnostic',dict(rank=1,value=3.0)))
    assert path.name=='training-diagnostic-pid'+str(os.getpid())+'.jsonl'
    assert helper.write_execution_evidence('training-diagnostic',dict(rank=1,value=4.0))==str(path)
    rows=[json.loads(line)for line in path.read_text().splitlines()]
    assert [row['value']for row in rows]==[3.0,4.0]
    assert all(row['rank']==1 and row['writer_pid']==os.getpid() and row['event_kind']=='training-diagnostic'for row in rows)

@pytest.mark.parametrize('kind', ['../outside','a/b','', 'bad kind'])
def test_invalid_event_name_rejects_before_writing(monkeypatch,tmp_path,kind):
    helper=importlib.import_module('jittor_verl.cuda_evidence')
    monkeypatch.setenv('JITTOR_VERL_EXECUTION_EVIDENCE_DIR',str(tmp_path))
    with pytest.raises(ValueError):helper.write_execution_evidence(kind,{})
    assert not list(tmp_path.iterdir())


def test_missing_directory_is_explicit_and_nonfinite_is_not_forged(monkeypatch,tmp_path):
    helper=importlib.import_module('jittor_verl.cuda_evidence')
    monkeypatch.delenv('JITTOR_VERL_EXECUTION_EVIDENCE_DIR',raising=False)
    with pytest.raises(RuntimeError):helper.write_execution_evidence('optimizer',{})
    monkeypatch.setenv('JITTOR_VERL_EXECUTION_EVIDENCE_DIR',str(tmp_path))
    with pytest.raises(ValueError):helper.write_execution_evidence('optimizer',dict(value=float('nan')))
    assert not list(tmp_path.iterdir())


def test_all_reproduction_evidence_imports_resolve():
    helper=importlib.import_module('jittor_verl.cuda_evidence')
    root=Path(__file__).resolve().parents[1]
    for path in(root/'tools/reproduction').glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom)and node.module=='jittor_verl.cuda_evidence':
                assert all(hasattr(helper,alias.name)for alias in node.names),str(path)


@pytest.mark.parametrize('cache_enabled', [False, True])
def test_completed_rollout_writes_existing_metadata_and_returns_same_output(monkeypatch, tmp_path, cache_enabled):
    from types import SimpleNamespace
    helper = importlib.import_module('jittor_verl.cuda_evidence')
    monkeypatch.setenv('JITTOR_VERL_EXECUTION_EVIDENCE_DIR', str(tmp_path))
    evidence = {'cache_enabled': cache_enabled, 'decode_input_lengths': [7, 1] if cache_enabled else [7, 8],
                'logits': {'scope': 'HOST fixture metadata, no CUDA claim'},
                'fallback_before': {'kind': 'HOST fixture', 'count': 4},
                'fallback_after': {'kind': 'HOST fixture', 'count': 5}}
    output = SimpleNamespace(token_ids=[8, 9], extra_fields={'execution_evidence': evidence, 'global_steps': 2, 'finish_reason': 'length'})
    original = json.dumps(output.extra_fields, sort_keys=True)
    assert helper.record_completed_rollout(output, request_id='HOST-request', prompt_tokens=7, replica_rank=1) is output
    assert json.dumps(output.extra_fields, sort_keys=True) == original
    files = list(tmp_path.glob('rollout-*.jsonl')); assert len(files) == 1
    row, = [json.loads(line) for line in files[0].read_text().splitlines()]
    assert row['token_ids'] == output.token_ids and row['response_tokens'] == 2
    assert row['request_id'] == 'HOST-request' and row['replica_rank'] == 1
    assert row['global_steps'] == 2 and row['prompt_tokens'] == 7
    for key, value in evidence.items(): assert row[key] == value
    # Nonzero counters are retained honestly, never rewritten into a pass.
    assert row['fallback_before']['count'] == 4 and row['fallback_after']['count'] == 5


def test_completed_rollout_without_capture_has_no_files_or_new_metadata(monkeypatch, tmp_path):
    from types import SimpleNamespace
    helper = importlib.import_module('jittor_verl.cuda_evidence')
    monkeypatch.setenv('JITTOR_VERL_EXECUTION_EVIDENCE_DIR', str(tmp_path))
    output = SimpleNamespace(token_ids=[8], extra_fields={'execution_evidence': None})
    assert helper.record_completed_rollout(output, request_id='HOST-request', prompt_tokens=7, replica_rank=0) is output
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('tokens', [[], ['8'], [True]])
def test_completed_rollout_invalid_tokens_fail_before_any_file(monkeypatch, tmp_path, tokens):
    from types import SimpleNamespace
    helper = importlib.import_module('jittor_verl.cuda_evidence')
    monkeypatch.setenv('JITTOR_VERL_EXECUTION_EVIDENCE_DIR', str(tmp_path))
    output = SimpleNamespace(token_ids=tokens, extra_fields={'execution_evidence': {'scope': 'HOST fixture'}})
    with pytest.raises(ValueError): helper.record_completed_rollout(output, request_id='HOST-request', prompt_tokens=7, replica_rank=0)
    assert not list(tmp_path.iterdir())


def test_generation_calls_writer_only_after_real_token_output_construction():
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root/'jittor_verl/hf_async_rollout.py').read_text())
    generate, = [node for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef) and node.name == 'generate']
    constructors = [node for node in ast.walk(generate) if isinstance(node, ast.Assign)
                    and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == 'TokenOutput']
    constructor, = constructors
    returned, = [node for node in ast.walk(generate) if isinstance(node, ast.Return)
                  and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                  and node.value.func.id == 'record_completed_rollout']
    assert returned.lineno > constructor.lineno
    assert isinstance(returned.value.args[0], ast.Name)
    assert returned.value.args[0].id == constructor.targets[0].id
