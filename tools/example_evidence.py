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
           'data': 'examples/data_preprocess/gsm8k.py',
           'profiling': 'verl.trainer.main_ppo'}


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


def validate_ascend_profile(run, source):
    profile = run.get('profiling', {})
    if (run.get('task_id') != 27 or not source.startswith('examples/profile/')
            or profile.get('acceptance') != 'profiler-noninterference'
            or profile.get('three_effective_updates_claimed') is not False
            or profile.get('completed_global_steps') != [1, 2, 3, 4, 5]
            or profile.get('all_gradients_parameters_finite') is not True):
        raise ValueError('Five finite Ascend profiling steps required')
    reports = profile.get('cann_reports', [])
    expected = {(step, role) for step in (2, 4) for role in ('training', 'rollout')}
    if (not isinstance(reports, list) or len(reports) != len(expected)
            or any(not isinstance(r, dict) or type(r.get('step')) is not int
                   or r.get('role') not in ('training', 'rollout') for r in reports)
            or {(r['step'], r['role']) for r in reports} != expected):
        raise ValueError('One CANN training and rollout report per selected step required')
    for report in reports:
        for key in ('npu_compute_tasks', 'mstx_events'):
            if type(report.get(key)) is not int or report[key] < 1:
                raise ValueError('CANN report requires real NPU compute and MSTX events')
        digest(report.get('sha256'), 'CANN report')
    comparison = profile.get('comparison', {})
    if (comparison.get('kind') != 'same-jittor-profiler-off-on'
            or any(comparison.get(key) is not True for key in (
                'full_model', 'input_gradients_checked', 'parameters_buffers_unchanged', 'all_passed'))
            or comparison.get('comparisons') != 1292
            or comparison.get('maximum_absolute_error') != 0
            or type(comparison.get('fallback_count')) is not int
            or comparison['fallback_count'] != 0):
        raise ValueError('Full-model Ascend profiler noninterference evidence required')
    for key in ('proof_sha256', 'runtime_receipt_sha256', 'input_manifest_sha256'):
        digest(comparison.get(key), 'Ascend profiler ' + key)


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
    if (not run.get('command') or not isinstance(run['command'], str)
            or run['command'].startswith('PENDING_')):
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
        records_key = {'cuda': 'physical_CUDA_records', 'ascend': 'physical_NPU_records'}.get(device)
        if (records_key is None or run.get('platform_family') != device
                or device == 'ascend' and not run.get('hardware')
                or type(run.get('GPU_count')) is not int or run['GPU_count'] < 1
                or type(run.get('fallback_count')) is not int or run.get('fallback_count') != 0 or run.get('fallback_policy') != 'error'
                or type(run.get(records_key)) is not int or run[records_key] < 1
                or run.get('physical_device_reviewed') is not True):
            raise ValueError('Physical ' + ('NPU' if device == 'ascend' else 'CUDA') + ' and whole-flow zero fallback required')
        if not isinstance(run.get('model'), dict):
            raise ValueError('Fixed model/input identity missing')
        digest(run['model'].get('manifest_sha256'), 'model manifest')
        commit(run['model'].get('revision'), 'model revision')
        if not run['model'].get('repo') or not run['model'].get('dtype'):
            raise ValueError('Exact model revision and dtype required')
    if category in ('training', 'sft'):
        training = run.get('training', {})
        updates = training.get('effective_updates_by_rank', {})
        actor_count = training.get('actor_GPU_count', run['GPU_count'])
        if (type(actor_count) is not int or not 1 <= actor_count <= run['GPU_count']
                or not isinstance(updates, dict) or len(updates) != actor_count
                or any(type(n) is not int or n < 3 for n in updates.values())
                or training.get('all_gradients_parameters_finite') is not True):
            raise ValueError('At least three real finite effective updates per rank required')
        if actor_count != run['GPU_count']:
            teacher = run.get('teacher', {})
            if (run.get('task_id') != 10 or teacher.get('GPU_count') != run['GPU_count'] - actor_count
                    or teacher.get('all_parameters_frozen') is not True
                    or teacher.get('actual_CUDA_scoring_reviewed') is not True
                    or type(teacher.get('score_executions')) is not int
                    or teacher['score_executions'] < 1):
                raise ValueError('Dedicated frozen teacher CUDA role evidence required')
            digest(teacher.get('manifest_sha256'), 'teacher model manifest')
            commit(teacher.get('revision'), 'teacher model revision')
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
    elif category == 'profiling':
        if device == 'ascend':
            validate_ascend_profile(run, source)
            return run
        profile = run.get('profiling', {})
        steps = profile.get('steps_by_rank', {})
        changed = profile.get('changed_parameter_groups_by_rank', {})
        if (run.get('task_id') != 27 or not source.startswith('examples/profile/')
                or profile.get('acceptance') != 'profiler-noninterference'
                or profile.get('three_effective_updates_claimed') is not False
                or not isinstance(steps, dict) or not isinstance(changed, dict)
                or len(steps) != run['GPU_count']
                or set(steps) != set(changed)
                or any(value != [1, 2, 3] for value in steps.values())
                or any(len(value) != 3 or any(type(n) is not int or n < 0 for n in value)
                       for value in changed.values())
                or profile.get('all_gradients_parameters_finite') is not True):
            raise ValueError('Three finite profiling steps with actual update counts required')
        traces = profile.get('traces', {})
        if (type(traces.get('actor')) is not int or traces['actor'] < 1
                or type(traces.get('rollout')) is not int or traces['rollout'] < 1
                or traces.get('complete_stream_and_gzip_CRC') is not True
                or type(traces.get('positive_duration_GPU_kernel_events')) is not int
                or traces['positive_duration_GPU_kernel_events'] < 1
                or type(traces.get('memory_events')) is not int or traces['memory_events'] < 1):
            raise ValueError('Real complete actor/rollout GPU and memory traces required')
        comparison = profile.get('comparison', {})
        if (comparison.get('kind') != 'same-jittor-profiler-off-on'
                or comparison.get('full_model') is not True
                or comparison.get('input_gradients_checked') is not True
                or comparison.get('parameters_buffers_unchanged') is not True
                or comparison.get('all_passed') is not True
                or comparison.get('output_comparisons') != 12
                or comparison.get('gradient_comparisons') != 1284
                or comparison.get('parameter_slots_checked') != 473
                or comparison.get('unused_parameter_None_gradients') != 153
                or comparison.get('fallback_count') != 0
                or type(comparison.get('fallback_count')) is not int):
            raise ValueError('Separate full-model profiler noninterference evidence required')
        for key in ('proof_sha256', 'runtime_receipt_sha256', 'input_manifest_sha256'):
            digest(comparison.get(key), 'profiler ' + key)
        if comparison.get('tolerance') != {'atol': 1e-4, 'rtol_float16': 1e-3,
                                          'rtol_float32': 1.3e-6}:
            raise ValueError('Reviewed profiling tolerances must be retained')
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
