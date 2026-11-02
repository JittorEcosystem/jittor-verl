"""Host-only ownership tests; synthetic outputs grant no numerical coverage."""

import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import pytest

import sys
PYTHON = sys.executable

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'tools/training'


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'tools/training'))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module('_ecosystem_verl_training_harness')


def run_host_protocol(harness, monkeypatch, *, fail_phase=None):
    contract = importlib.import_module('_verl_component_contract')
    registry = importlib.import_module('registry_inventory')
    observed, phases = [], []
    source = {'upstream': {'commit': 'e5a627cf55c94d85406556854c2c1a22db4ff5e7'}}
    monkeypatch.setattr(registry, 'inventory', lambda *args: source)
    monkeypatch.setattr(harness.subprocess, 'check_output', lambda *args, **kw: 'a' * 40)

    def worker(python, case, command, **kwargs):
        output = Path(command[command.index('--output') + 1] if '--output' in command
                      else command[command.index('--') + 3])
        seed = int(command[command.index('--seed') + 1])
        np.savez(output, __output__=np.array([seed + .2], dtype='float32'))
        output.with_suffix('.json').write_text(json.dumps({'synthetic_host_fixture': True, 'seed': seed}))
        weights = output.with_name(output.stem + '.weights.npz')
        np.savez(weights, weight=np.ones(1, dtype='float32'))
        observed.append(output)

    def compare(*args, **kwargs):
        phases.append((args[5], kwargs.get('training', False)))
        if len(phases) == fail_phase:
            raise ValueError('final bound metadata refused')
        return {'rows': [{'name': 'synthetic_host_fixture'}],
                'reference_result': {'weights_sha256': 'verified-by-mock-only'}}

    monkeypatch.setattr(harness, '_run_command', worker)
    monkeypatch.setattr(contract, 'compare_pair', compare)
    harness.compare_training(SimpleNamespace(device='cpu', assertEqual=unittest.TestCase().assertEqual,
                            assertFalse=unittest.TestCase().assertFalse),
                             'verl_distillation_k3', ROOT, ROOT / 'wheel.whl')
    return observed, phases


def test_explicit_output_retains_all_phases_and_hashes_only_after_final_validation(harness, tmp_path, monkeypatch):
    monkeypatch.setenv('JITTOR_VERL_EVIDENCE_DIR', str(tmp_path / 'evidence'))
    outputs, phases = run_host_protocol(harness, monkeypatch)
    assert phases == [(0, False), (7, False), (19, False), (0, True)]
    assert len(outputs) == 8 and all(path.is_file() for path in outputs)
    directory = outputs[0].parent
    completed = json.loads((directory / 'gate-complete.json').read_text())
    assert completed['status'] == 'passed' and len(completed['comparisons']) == 4
    assert completed['files'] == {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in directory.iterdir() if path.name != 'gate-complete.json'}
    assert {path.name for path in outputs} == {'seed%d-%s.npz' % (seed, runtime)
                                             for seed in (0, 7, 19) for runtime in ('torch', 'jittor')} | {
                                                 'train-torch.npz', 'train-jittor.npz'}
    with pytest.raises(FileExistsError):
        run_host_protocol(harness, monkeypatch)


def test_failed_final_metadata_keeps_raw_without_success_record(harness, tmp_path, monkeypatch):
    directory = tmp_path / 'failed' / 'cpu/verl_distillation_k3'
    monkeypatch.setenv('JITTOR_VERL_EVIDENCE_DIR', str(tmp_path / 'failed'))
    with pytest.raises(ValueError, match='final bound metadata'):
        run_host_protocol(harness, monkeypatch, fail_phase=4)
    assert len(list(directory.glob('*.npz'))) == 16
    assert not (directory / 'gate-complete.json').exists()


def test_default_keeps_temporary_cleanup(harness, monkeypatch):
    monkeypatch.delenv('JITTOR_VERL_EVIDENCE_DIR', raising=False)
    outputs, _ = run_host_protocol(harness, monkeypatch)
    assert all(not path.exists() and not path.parent.exists() for path in outputs)


def test_launcher_rejects_reused_output_and_identical_interpreters(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location('protocol_launcher', ROOT/'tools/run_training_protocol.py')
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    monkeypatch.setattr(importlib.import_module('registry_inventory'), 'inventory', lambda *args: {})
    oracle, candidate, wheel = [tmp_path/name for name in ('oracle','candidate','wheel.whl')]
    for path in (oracle,candidate,wheel):path.touch()
    output=tmp_path/'output'; output.mkdir()
    args=['--oracle-python',str(oracle),'--candidate-python',str(candidate),
          '--upstream',str(tmp_path),'--wheel',str(wheel),'--output',str(output)]
    with pytest.raises(SystemExit):launcher.main(args)
    output.rmdir()
    args[3]=str(oracle)
    with pytest.raises(SystemExit):launcher.main(args)
