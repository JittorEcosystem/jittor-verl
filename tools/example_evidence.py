"""Admission for bounded original CLI examples, separate from pytest evidence.

Raw immutable archives remain outside this repository. Published records retain
content digests and historical runtime identities; they never fabricate pytest
reports or bind old executions to the latest checkout.
"""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SHA256 = re.compile(r'^[0-9a-f]{64}$')
COMMIT = re.compile(r'^[0-9a-f]{40}$')
ENTRIES = {'training': 'verl.trainer.main_ppo', 'sft': 'verl.trainer.sft_trainer',
           'generation': 'verl.trainer.main_generation_server',
           'data': 'examples/data_preprocess/gsm8k.py'}


def digest(value, label):
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ValueError('Missing or invalid example ' + label + ' SHA256')


def commit(value, label):
    if not isinstance(value, str) or not COMMIT.fullmatch(value):
        raise ValueError('Missing or invalid example ' + label + ' commit')


def snapshot_digest(source):
    if not isinstance(source, str) or not source:
        raise ValueError('Example source must be a nonempty string')
    path = Path(source)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Example source must be an upstream-relative path')
    full = ROOT / 'upstream/snapshot' / path
    if not full.is_file():
        raise ValueError('Unknown original example source')
    return hashlib.sha256(full.read_bytes()).hexdigest()


def validate_example(case, device, results, compatibility=None):
    """Validate only official-example claims; official-tests keep their own gate."""
    if compatibility is None:
        compatibility = json.loads((ROOT / 'compatibility.json').read_text())
    run_id = case.get('runtime_evidence', {}).get(device)
    run = results.get('runtime_runs', {}).get(run_id, {})
    category = run.get('category')
    if (case.get('group') != 'examples' or run.get('kind') != 'official-example'
            or run.get('backend') != 'jittor' or run.get('device') != device
            or category not in ENTRIES):
        raise ValueError('Missing matching original CLI example evidence')
    if case.get('test_nodes') or any(key in run for key in ('reports', 'collected', 'collection_errors')):
        raise ValueError('CLI evidence must not manufacture pytest lifecycle records')
    if run.get('upstream_commit') != compatibility['upstream_commit']:
        raise ValueError('Example upstream identity differs')
    if run.get('library_version') not in compatibility['upstream_versions']:
        raise ValueError('Example library version differs')
    source = run.get('source')
    if case.get('sources') != [source] or run.get('source_sha256') != snapshot_digest(source):
        raise ValueError('Original example source SHA differs')
    if run.get('entry') != ENTRIES[category]:
        raise ValueError('Wrong original public example entry')
    entry_source = (run['entry'].replace('.', '/') + '.py'
                    if category != 'data' else run['entry'])
    source_tree = json.loads((ROOT / 'upstream/snapshot/source-tree.json').read_text())
    if run.get('entry_source_path') != entry_source or entry_source not in source_tree:
        raise ValueError('Original public entry source path differs')
    digest(run.get('entry_source_sha256'), 'public entry source')
    if (ROOT / 'upstream/snapshot' / entry_source).is_file() and run.get('entry_source_sha256') != snapshot_digest(entry_source):
        raise ValueError('Original public entry source SHA differs')
    if type(run.get('exit_code')) is not int or run.get('exit_code') != 0 or run.get('original_flow_returned') is not True:
        raise ValueError('Original CLI flow did not return successfully')
    if not run.get('command') or not isinstance(run['command'], str):
        raise ValueError('Original CLI reproduction command missing')
    identity = run.get('historical_runtime', {})
    if category != 'data':
        commit(identity.get('framework_source_commit'), 'historical framework')
    for key in ('receipt_sha256', 'adapter_source_manifest_sha256', 'input_manifest_sha256'):
        digest(identity.get(key), key)
    proofs = run.get('proofs')
    if not isinstance(proofs, list) or not proofs:
        raise ValueError('Immutable reviewed example proofs missing')
    for proof in proofs:
        if (not isinstance(proof.get('reference'), str) or not proof['reference']
                or Path(proof['reference']).is_absolute() or '..' in Path(proof['reference']).parts):
            raise ValueError('Raw proof reference must be portable and relative')
        digest(proof.get('sha256'), 'proof')
    if run.get('raw_proofs_reviewed') is not True:
        raise ValueError('Raw source and execution proofs must be reviewed')
    if category == 'data':
        comparison = run.get('comparison', {})
        if (device != 'cpu' or run.get('GPU_count') != 0
                or comparison.get('kind') != 'independent-native-pytorch-pure-data'
                or comparison.get('all_rows_fields_schema_equal') is not True
                or comparison.get('parquet_hash_equal') is not True
                or run.get('CUDA_numerical_support_claimed') is not False):
            raise ValueError('Pure-data evidence cannot grant GPU support')
    else:
        if (device != 'cuda' or run.get('platform_family') != 'cuda'
                or type(run.get('GPU_count')) is not int or run['GPU_count'] < 1
                or type(run.get('fallback_count')) is not int or run.get('fallback_count') != 0 or run.get('fallback_policy') != 'error'
                or type(run.get('physical_CUDA_records')) is not int
                or run['physical_CUDA_records'] < 1
                or run.get('physical_device_reviewed') is not True):
            raise ValueError('Physical CUDA and whole-flow zero fallback required')
        if not isinstance(run.get('model'), dict):
            raise ValueError('Fixed model/input identity missing')
        digest(run['model'].get('manifest_sha256'), 'model manifest')
        commit(run['model'].get('revision'), 'model revision')
        if not run['model'].get('repo') or not run['model'].get('dtype'):
            raise ValueError('Exact model revision and dtype required')
    if category in ('training', 'sft'):
        training = run.get('training', {})
        updates = training.get('effective_updates_by_rank', {})
        if (not isinstance(updates, dict) or len(updates) != run['GPU_count']
                or any(type(n) is not int or n < 3 for n in updates.values())
                or training.get('all_gradients_parameters_finite') is not True):
            raise ValueError('At least three real finite effective updates per rank required')
        if training.get('acceptance') != 'functional-training':
            raise ValueError('Explicit functional-training scope required')
        if training.get('historical_segments'):
            for segment in training['historical_segments']:
                digest(segment.get('proof_sha256'), 'historical segment proof')
                digest(segment.get('runtime_receipt_sha256'), 'historical segment runtime')
        restore = run.get('restore')
        if restore:
            if restore.get('functional_restore_passed') is not True:
                raise ValueError('Declared functional restore not passed')
            digest(restore.get('proof_sha256'), 'restore proof')
            if not restore.get('scope'):
                raise ValueError('Restore scope must retain its own historical source')
    elif category == 'generation':
        comparison = run.get('comparison', {})
        if (comparison.get('kind') != 'independent-native-pytorch-cuda'
                or comparison.get('same_weights_inputs') is not True
                or comparison.get('all_tokens_equal') is not True
                or comparison.get('all_logits_equal') is not True
                or comparison.get('failed_elements') != 0
                or comparison.get('nonfinite_elements') != 0):
            raise ValueError('Full selected generation output comparison required')
        digest(comparison.get('proof_sha256'), 'generation comparison')
    return run


def completed_representatives(tasks, results):
    """Count bounded representative tasks, never whole hardware variants."""
    completed = []
    for task in tasks:
        for case in task['cases']:
            for device, run_id in case.get('runtime_evidence', {}).items():
                run = results.get('runtime_runs', {}).get(run_id, {})
                if (run.get('kind') == 'official-example'
                        and case['backends'].get(device) in ('supported', 'partial')):
                    validate_example(case, device, results)
                    completed.append((task['id'], device))
    return sorted(set(completed))
