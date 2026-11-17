"""File-evidence acceptance checks only; these tests do not execute a model."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location('grpo_signal_launcher', ROOT/'tools/reproduction/run_grpo.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(root, kind='positive', count=3, nested=False, omit_rank=None, unclosed=False):
    for rank in (0, 1):
        if rank == omit_rank:
            continue
        events = []
        for step in range(count):
            reference = 'batch-pid%d-%d' % (100+rank, step)
            advantage = np.array([0.7, -0.7, 0.0], dtype=np.float32)
            mask = np.array([1, 1, 0], dtype=np.int64)
            if kind == 'zero':
                advantage[:] = 0
            elif kind == 'padding_only':
                advantage[:] = [0, 0, 1]
            elif kind == 'nonfinite':
                advantage[0] = np.nan
            elif kind == 'empty_mask':
                mask[:] = 0
            elif kind == 'mask_shape':
                mask = mask[:2]
            fields = {('advantages.values' if nested else 'advantages'): advantage,
                      ('response_mask.values' if nested else 'response_mask'): mask}
            if kind == 'missing_mask':
                fields = {'advantages': advantage}
            np.savez(root/(reference+'.npz'), **fields)
            events.append(dict(stage='loss_before_backward', rank=rank, batch_reference=reference))
            if not unclosed:
                events.append(dict(stage='before_unscale', rank=rank))
        (root/('training-diagnostic-pid%d.jsonl' % (100+rank))).write_text(
            ''.join(json.dumps(v)+'\n' for v in events))


@pytest.mark.parametrize('nested', [False, True])
def test_three_real_signal_windows_pass(tmp_path, nested):
    fixture(tmp_path, nested=nested)
    value = load().training_policy_signal(tmp_path)
    assert value['passed']
    assert value['positive_signal_windows_by_rank'] == {0: 3, 1: 3}


@pytest.mark.parametrize('kind', ['zero', 'padding_only'])
def test_finite_zero_advantage_windows_are_accepted(tmp_path, kind):
    fixture(tmp_path, kind=kind)
    value = load().training_policy_signal(tmp_path)
    assert value['passed']
    assert value['valid_global_windows'] == 3
    assert value['zero_advantage_batches_allowed']
    assert value['positive_global_signal_windows'] == 0
    assert value['positive_signal_windows_by_rank'] == {0: 0, 1: 0}


@pytest.mark.parametrize('kind', ['nonfinite', 'empty_mask', 'mask_shape', 'missing_mask'])
def test_invalid_signal_is_not_accepted(tmp_path, kind):
    fixture(tmp_path, kind=kind)
    value = load().training_policy_signal(tmp_path)
    assert not value['passed']
    assert value['positive_signal_windows_by_rank'] == {0: 0, 1: 0}


@pytest.mark.parametrize('kwargs', [{'count': 2}, {'omit_rank': 1}, {'unclosed': True}])
def test_incomplete_evidence_is_not_accepted(tmp_path, kwargs):
    fixture(tmp_path, **kwargs)
    assert not load().training_policy_signal(tmp_path)['passed']


def test_missing_archives_fail(tmp_path):
    fixture(tmp_path)
    next(tmp_path.glob('batch-*.npz')).unlink()
    value = load().training_policy_signal(tmp_path)
    assert not value['passed'] and value['invalid_records']


def test_malformed_event_is_not_hidden(tmp_path):
    fixture(tmp_path)
    with next(tmp_path.glob('training-diagnostic-*.jsonl')).open('a') as stream:
        stream.write('{not JSON}\n')
    assert not load().training_policy_signal(tmp_path)['passed']


@pytest.mark.parametrize('alternate', [False, True])
def test_distributed_signal_can_originate_on_one_rank(tmp_path, alternate):
    fixture(tmp_path)
    for rank in (0, 1):
        for step in range(3):
            if rank == (step % 2 if alternate else 0):
                reference = tmp_path/('batch-pid%d-%d.npz' % (100+rank, step))
                np.savez(reference, advantages=np.zeros(3, dtype=np.float32),
                         response_mask=np.array([1, 1, 0], dtype=np.int64))
    result = load().training_policy_signal(tmp_path)
    assert result['passed'] and result['positive_global_signal_windows'] == 3


def test_mismatched_rank_window_counts_fail(tmp_path):
    fixture(tmp_path, count=4)
    path = tmp_path/'training-diagnostic-pid100.jsonl'
    path.write_text('\n'.join(path.read_text().splitlines()[:-2])+'\n')
    result = load().training_policy_signal(tmp_path)
    assert not result['passed']
    assert 'rank optimizer window counts differ' in result['invalid_records']
