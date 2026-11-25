"""Pure schema negative controls; fixtures do not execute or claim a device run."""
import copy
import json
from pathlib import Path
import sys
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import support_matrix
from example_evidence import validate_example


def fixture(task=2):
    scope = json.loads((ROOT / 'support/scope.json').read_text())
    results = json.loads((ROOT / 'support/results.json').read_text())
    run_id, run = next((k, v) for k, v in results['runtime_runs'].items()
                       if v.get('kind') == 'official-example' and v['task_id'] == task)
    case = next(c for c in scope['upstream_features']
                if run_id in c.get('runtime_evidence', {}).values())
    return copy.deepcopy(case), copy.deepcopy(results), run_id


def test_recorded_examples_have_a_separate_cli_contract():
    scope = json.loads((ROOT / 'support/scope.json').read_text())
    results = json.loads((ROOT / 'support/results.json').read_text())
    compatibility = json.loads((ROOT / 'compatibility.json').read_text())
    support_matrix.validate(scope, results, compatibility)
    runs = [r for r in results['runtime_runs'].values() if r.get('kind') == 'official-example']
    assert len(runs) == 22
    assert sum(r['device'] == 'cuda' for r in runs) == 21
    assert all('reports' not in r and 'collected' not in r for r in runs)


@pytest.mark.parametrize('mutation', [
    'proof_missing', 'proof_digest', 'source', 'entry', 'entry_path', 'baseline',
    'fallback', 'zero_steps', 'finite', 'GPU_count', 'pytest_reports', 'input',
    'returncode', 'flow', 'rank_count', 'review', 'policy', 'receipt',
    'source_none', 'baseline_none', 'entry_digest', 'fallback_boolean',
])
def test_incomplete_cli_evidence_is_rejected(mutation):
    case, results, run_id = fixture()
    run = results['runtime_runs'][run_id]
    if mutation == 'source_none': run['source'] = None; case['sources'] = [None]
    elif mutation == 'baseline_none': run['historical_runtime']['framework_source_commit'] = None
    elif mutation == 'entry_digest': run['entry_source_sha256'] = None
    elif mutation == 'fallback_boolean': run['fallback_count'] = False
    elif mutation == 'proof_missing': run['proofs'] = []
    elif mutation == 'proof_digest': run['proofs'][0]['sha256'] = 'wrong'
    elif mutation == 'source': run['source_sha256'] = '0' * 64
    elif mutation == 'entry': run['entry'] = 'invented.cli'
    elif mutation == 'entry_path': run['entry_source_path'] = 'verl/not_real.py'
    elif mutation == 'baseline': run['historical_runtime']['framework_source_commit'] = ''
    elif mutation == 'fallback': run['fallback_count'] = 1
    elif mutation == 'zero_steps': run['training']['effective_updates_by_rank']['0'] = 0
    elif mutation == 'finite': run['training']['all_gradients_parameters_finite'] = False
    elif mutation == 'GPU_count': run['GPU_count'] = 0
    elif mutation == 'pytest_reports': run['reports'] = []
    elif mutation == 'input': run['historical_runtime'].pop('input_manifest_sha256')
    elif mutation == 'returncode': run['exit_code'] = 1
    elif mutation == 'flow': run['original_flow_returned'] = False
    elif mutation == 'rank_count': run['training']['effective_updates_by_rank'].pop('1')
    elif mutation == 'review': run['raw_proofs_reviewed'] = False
    elif mutation == 'policy': run['training']['acceptance'] = 'import-only'
    else: run['historical_runtime']['receipt_sha256'] = ''
    with pytest.raises(ValueError): validate_example(case, 'cuda', results)


def test_generation_still_requires_full_independent_output_comparison():
    case, results, run_id = fixture(8)
    results['runtime_runs'][run_id]['comparison']['all_logits_equal'] = False
    with pytest.raises(ValueError): validate_example(case, 'cuda', results)


def test_pure_data_never_grants_cuda_numerical_support():
    case, results, run_id = fixture(7)
    validate_example(case, 'cpu', results)
    results['runtime_runs'][run_id]['CUDA_numerical_support_claimed'] = True
    with pytest.raises(ValueError): validate_example(case, 'cpu', results)
    with pytest.raises(ValueError): validate_example(case, 'cuda', results)


def test_original_pytest_gate_still_requires_lifecycle_and_oracle():
    from test_support_evidence import fixture as official_fixture
    scope, results, compatibility = official_fixture()
    results['runtime_runs']['candidate']['reports'] = []
    with pytest.raises(ValueError): support_matrix.validate(scope, results, compatibility)
    scope, results, compatibility = official_fixture()
    results['runtime_runs'].pop('oracle')
    with pytest.raises(ValueError): support_matrix.validate(scope, results, compatibility)


def test_completed_representative_is_verified_without_promoting_other_devices():
    from validation_report import status, label
    case, results, _ = fixture()
    assert status([case], 'cuda', results) == 'supported'
    assert label('supported', False) == '已验证'
    assert label('supported', True) == 'Verified'
    assert status([case], 'ascend', results) == 'unverified'
    assert status([case], 'rocm', results) == 'unverified'


def test_verified_label_still_requires_complete_actual_evidence():
    from validation_report import status
    case, results, run_id = fixture()
    results['runtime_runs'][run_id]['fallback_count'] = 1
    assert status([case], 'cuda', results) == 'unverified'


def test_unmeasured_variants_do_not_erase_verified_selected_configuration():
    from validation_report import status
    case, results, _ = fixture()
    other = copy.deepcopy(case)
    other['runtime_evidence'] = {}
    other['backends']['cuda'] = 'unverified'
    assert status([case, other], 'cuda', results) == 'supported'


@pytest.mark.parametrize('english,verified,partial', [
    (False, '已验证', '部分验证'),
    (True, 'Verified', 'Partially verified'),
])
def test_validation_details_preserve_reviewed_configuration_status(english, verified, partial):
    from validation_report import render
    case, results, run_id = fixture()
    lock = json.loads((ROOT / 'upstream/lock.json').read_text())
    task = dict(id='examples/grpo_trainer', title={'zh': 'GRPO 训练', 'en': 'GRPO training'},
                url=None, cases=[case])

    def cuda_result():
        page = render([task], results, lock, english)
        row = next(line for line in page.splitlines() if line.startswith('| NVIDIA / CUDA |'))
        return row.split('|')[3].strip()

    assert cuda_result() == verified
    case['backends']['cuda'] = 'partial'
    assert cuda_result() == partial
    case['backends']['cuda'] = 'supported'
    results['runtime_runs'][run_id]['fallback_count'] = 1
    assert cuda_result() == ('Unverified' if english else '未验证')


@pytest.mark.parametrize('mutation', [
    'task_owner', 'steps', 'invented_updates', 'missing_changed_counts', 'nonfinite', 'no_traces',
    'no_GPU_events', 'trace_incomplete', 'wrong_oracle', 'missing_outputs',
    'missing_gradients', 'missing_input_gradients', 'changed_weights',
    'missing_unused_slots', 'fallback', 'proof', 'tolerance',
])
def test_profiling_has_its_own_complete_noninterference_contract(mutation):
    case, results, run_id = fixture(27)
    validate_example(case, 'cuda', results)
    profile = results['runtime_runs'][run_id]['profiling']
    comparison = profile['comparison']
    if mutation == 'task_owner': results['runtime_runs'][run_id]['task_id'] = 2
    elif mutation == 'steps': profile['steps_by_rank']['0'] = [1, 2]
    elif mutation == 'invented_updates': profile['three_effective_updates_claimed'] = True
    elif mutation == 'missing_changed_counts': profile['changed_parameter_groups_by_rank'].pop('1')
    elif mutation == 'nonfinite': profile['all_gradients_parameters_finite'] = False
    elif mutation == 'no_traces': profile['traces']['rollout'] = 0
    elif mutation == 'no_GPU_events': profile['traces']['positive_duration_GPU_kernel_events'] = 0
    elif mutation == 'trace_incomplete': profile['traces']['complete_stream_and_gzip_CRC'] = False
    elif mutation == 'wrong_oracle': comparison['kind'] = 'independent-native-pytorch-cuda'
    elif mutation == 'missing_outputs': comparison['output_comparisons'] = 11
    elif mutation == 'missing_gradients': comparison['gradient_comparisons'] = 1283
    elif mutation == 'missing_input_gradients': comparison['input_gradients_checked'] = False
    elif mutation == 'changed_weights': comparison['parameters_buffers_unchanged'] = False
    elif mutation == 'missing_unused_slots': comparison['unused_parameter_None_gradients'] = 0
    elif mutation == 'fallback': comparison['fallback_count'] = 1
    elif mutation == 'proof': comparison['proof_sha256'] = ''
    else: comparison['tolerance']['atol'] = 1.0
    with pytest.raises(ValueError): validate_example(case, 'cuda', results)


def test_profile_first_zero_update_is_preserved_without_training_credit():
    case, results, run_id = fixture(27)
    run = validate_example(case, 'cuda', results)
    assert run['category'] == 'profiling'
    assert run['profiling']['changed_parameter_groups_by_rank'] == {
        '0': [0, 212, 212], '1': [0, 206, 205]}
    assert 'training' not in run
    run['category'] = 'training'
    with pytest.raises(ValueError): validate_example(case, 'cuda', results)


@pytest.mark.parametrize('english', [False, True])
def test_profile_and_teacher_details_are_generated_without_false_training_claim(english):
    from validation_report import execution_sections
    results = json.loads((ROOT / 'support/results.json').read_text())
    lock = json.loads((ROOT / 'upstream/lock.json').read_text())
    text = '\n'.join(execution_sections(results, lock, english))
    assert 'Qwen/Qwen3.5-2B' in text
    assert '1284/1284' in text and '12/12' in text
    assert ('not three effective training updates' if english else '不声明三次有效训练更新') in text


@pytest.mark.parametrize('mutation', ['rank_count', 'frozen', 'CUDA', 'scores', 'revision', 'manifest'])
def test_distillation_teacher_is_not_credited_as_an_actor_rank(mutation):
    case, results, run_id = fixture(10)
    validate_example(case, 'cuda', results)
    run = results['runtime_runs'][run_id]
    if mutation == 'rank_count': run['training']['actor_GPU_count'] = 3
    elif mutation == 'frozen': run['teacher']['all_parameters_frozen'] = False
    elif mutation == 'CUDA': run['teacher']['actual_CUDA_scoring_reviewed'] = False
    elif mutation == 'scores': run['teacher']['score_executions'] = 0
    elif mutation == 'revision': run['teacher']['revision'] = ''
    else: run['teacher']['manifest_sha256'] = ''
    with pytest.raises(ValueError): validate_example(case, 'cuda', results)
