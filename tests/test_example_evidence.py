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
    assert len(runs) == 13
    assert sum(r['device'] == 'cuda' for r in runs) == 12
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
