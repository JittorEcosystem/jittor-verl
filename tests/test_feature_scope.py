"""Official breadth stays visible without borrowing adapter/device acceptance."""
import copy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import feature_inventory
import support_matrix


def inputs():
    return (json.loads((ROOT/'support/upstream-catalog.json').read_text()),
            json.loads((ROOT/'upstream/snapshot/source-tree.json').read_text()))


def test_discovery_contains_only_tests_and_runnable_examples():
    catalog, paths = inputs()
    rows = feature_inventory.discover(catalog, paths)
    assert len({row['id'] for row in rows}) == len(rows)
    assert {row['sources'][0] for row in rows if row['group'] == 'tests'} == set(catalog['official_test_files'])
    assert {row['sources'][0] for row in rows if row['group'] == 'examples'} == set(catalog['runnable_examples'])
    assert all(row['sources'] and set(row['sources']) <= set(paths) for row in rows)
    assert all(row['description_zh'] and row['description_en'] for row in rows)
    assert all(row['group'] in ('tests', 'examples') for row in rows)
    assert all(row['sources'][0].endswith(('.py', '.sh')) for row in rows)


def test_new_test_creates_pending_row_without_borrowing_evidence():
    catalog, paths = inputs()
    scope = support_matrix.refresh_features({'cases': []}, catalog, paths)
    changed = copy.deepcopy(catalog)
    source = 'tests/test_future.py'
    changed['official_test_files'].append(source)
    refreshed = support_matrix.refresh_features(scope, changed, paths + [source])
    new = [row for row in refreshed['upstream_features'] if row['id'] not in {old['id'] for old in scope['upstream_features']}]
    assert len(new) == 1 and set(new[0]['backends'].values()) == {'unverified'}
    assert not new[0]['test_nodes'] and not new[0]['runtime_evidence']


def test_configuration_api_and_documentation_do_not_create_support_rows():
    catalog, paths = inputs()
    before = feature_inventory.discover(catalog, paths)
    assert feature_inventory.discover(catalog, paths + ['examples/config.yaml', 'docs/feature.md', 'library/trainer.py']) == before


@pytest.mark.parametrize('source, expected', [
    ('# moved elsewhere\n', False),
    ('def helper():\n    return 1\n', False),
    ('logger = get_logger(__name__)\n', False),
    ('if __name__ == "__main__":\n    main()\n', True),
    ('trainer.train()\n', True),
])
def test_python_script_entry_excludes_helpers_and_placeholders(tmp_path, source, expected):
    from upstream_inventory import runnable_script
    path = tmp_path/'example.py'
    path.write_text(source)
    assert runnable_script(path) is expected


def test_shell_launcher_array_is_an_execution_entry(tmp_path):
    from upstream_inventory import runnable_script
    path = tmp_path/'run.sh'
    path.write_text('LAUNCH=(python3)\nPYTHONUNBUFFERED=1 "${LAUNCH[@]}" -m verl.trainer.main_ppo\n')
    assert runnable_script(path)
    path.write_text('# python main.py\nMODEL=example\n')
    assert not runnable_script(path)


def test_refresh_preserves_reviewed_evidence_without_mutating_input():
    catalog, paths = inputs()
    scope = support_matrix.refresh_features({'cases': []}, catalog, paths)
    first = scope['upstream_features'][0]
    first['backends']['cuda'] = 'partial'
    first['runtime_evidence']['cuda'] = 'retained-run'
    first['test_nodes'] = ['tests/example.py::test_case']
    first['limitations'] = 'Only the explicitly measured case.'
    original = copy.deepcopy(scope)
    refreshed = support_matrix.refresh_features(scope, catalog, paths)
    assert scope == original
    assert refreshed['upstream_features'][0] == first


def test_removed_feature_requires_explicit_review():
    catalog, paths = inputs()
    scope = support_matrix.refresh_features({'cases': []}, catalog, paths)
    scope['upstream_features'].append({'id': 'removed-feature'})
    with pytest.raises(ValueError, match='disappeared'):
        support_matrix.refresh_features(scope, catalog, paths)


def test_duplicate_feature_id_is_rejected():
    catalog, paths = inputs()
    scope = support_matrix.refresh_features({'cases': []}, catalog, paths)
    scope['upstream_features'].append(copy.deepcopy(scope['upstream_features'][0]))
    with pytest.raises(ValueError, match='Duplicate'):
        support_matrix.refresh_features(scope, catalog, paths)


def test_official_feature_cannot_reuse_host_success_as_device_acceptance():
    catalog, paths = inputs()
    scope = support_matrix.refresh_features({'cases': []}, catalog, paths)
    scope['upstream_features'][0]['backends']['cuda'] = 'supported'
    with pytest.raises(ValueError, match='Host evidence'):
        support_matrix.validate(scope, {'runtime_runs': {}}, {})


def test_bilingual_pages_keep_official_features_after_test_details():
    scope = json.loads((ROOT/'support/scope.json').read_text())
    results = json.loads((ROOT/'support/results.json').read_text())
    for english in (False, True):
        text = support_matrix.render(scope, results, english)
        for row in (item for item in scope['upstream_features'] if item['group'] == 'examples'):
            assert support_matrix.example_groups([row])[0]['target'] in text
            assert support_matrix.example_groups([row])[0]['title'] in text
        assert '### Adapter' not in text
        assert '| [Unit tests](testing.en.md)' in text if english else '| [单测](testing.md)' in text
        assert '## Official tests' not in text and '## 官方测试' not in text


@pytest.mark.parametrize('english', [False, True])
def test_official_feature_limits_are_visible_in_both_languages(english):
    scope = json.loads((ROOT/'support/scope.json').read_text())
    results = json.loads((ROOT/'support/results.json').read_text())
    compatibility = json.loads((ROOT/'compatibility.json').read_text())
    row = next(item for item in scope['upstream_features'] if item['group'] == 'examples')
    row['backends']['cuda'] = 'unsupported'
    row['limitations'] = 'requires additional kernel | device constraint'
    support_matrix.validate(scope, results, compatibility)
    text = support_matrix.render(scope, results, english)
    assert 'requires additional kernel / device constraint' in text


@pytest.mark.parametrize('statuses, expected', [
    ([], 'unverified'),
    (['unverified', 'unverified'], 'unverified'),
    (['supported', 'unverified'], 'partial'),
    (['supported', 'supported'], 'partial'),
    (['partial', 'unsupported'], 'partial'),
    (['unsupported', 'unverified'], 'unverified'),
    (['unsupported', 'unsupported'], 'unsupported'),
    (['not_applicable', 'not_applicable'], 'not_applicable'),
])
def test_aggregate_does_not_turn_bounded_module_passes_into_full_support(statuses, expected):
    rows = [dict(backends={'cuda': status}) for status in statuses]
    assert support_matrix.aggregate_tests(rows, 'cuda') == expected


def test_unit_tests_and_examples_share_one_table_without_module_rows():
    scope = json.loads((ROOT/'support/scope.json').read_text())
    results = json.loads((ROOT/'support/results.json').read_text())
    examples = [row for row in scope['upstream_features'] if row['group'] == 'examples']
    tests = [row for row in scope['upstream_features'] if row['group'] == 'tests']
    before = copy.deepcopy(scope)
    for english in (False, True):
        lines = support_matrix.feature_sections(scope, results, english)
        table = [line for line in lines if line.startswith('| ')]
        assert len(table) == len(support_matrix.example_groups(examples)) + 2  # header plus aggregate plus examples
        assert ('[Unit tests](testing.en.md)' if english else '[单测](testing.md)') in table[1]
        assert all(row['sources'][0] not in '\n'.join(lines) for row in tests)
        assert all(group['target'] in '\n'.join(lines) for group in support_matrix.example_groups(examples))
        assert all(word not in table[1] for word in ('supported', '已验收'))
    assert scope == before



def test_example_task_grouping_retains_variants_and_flat_topics():
    rows = [dict(sources=[source]) for source in (
        'examples/gdpo_trainer/run_a.sh',
        'examples/gdpo_trainer/cuda/run_b.sh',
        'examples/grpo_trainer/run_a.sh',
        'examples/sft/gsm8k/run_qwen.sh',
        'examples/sft/gsm8k/cuda/run_deepseek.sh',
        'examples/sft/multiturn/run_qwen.sh',
        'examples/tuning/lora/run_qwen.sh',
        'tutorials/sphinx_tuto/tensordict_memory.py',
        'tutorials/sphinx_tuto/tensordict_keys.py',
        'examples/standalone.py',
    )]
    before = copy.deepcopy(rows)
    groups = support_matrix.example_groups(rows)
    grouped = {group['target']: group for group in groups}
    assert len(groups) == 8
    assert len(grouped['examples/sft/gsm8k']['rows']) == 2
    assert grouped['examples/sft/gsm8k']['title'] == 'sft/gsm8k'
    assert 'examples/sft' not in grouped
    assert len(grouped['examples/gdpo_trainer']['rows']) == 2
    assert grouped['examples/gdpo_trainer']['kind'] == 'tree'
    assert grouped['tutorials/sphinx_tuto/tensordict_memory.py']['kind'] == 'blob'
    assert grouped['examples/standalone.py']['title'] == 'standalone'
    assert rows == before


def test_grouped_example_uses_partial_for_bounded_variant_evidence():
    scope = json.loads((ROOT/'support/scope.json').read_text())
    results = json.loads((ROOT/'support/results.json').read_text())
    row = next(row for row in scope['upstream_features'] if row['group'] == 'examples')
    row['backends']['cuda'] = 'supported'
    target = support_matrix.example_groups([row])[0]['target']
    for english in (False, True):
        lines = support_matrix.feature_sections(scope, results, english)
        line = next(line for line in lines if line.startswith('| [') and target + ')' in line)
        assert ('partial' if english else '部分') in line
        assert ('supported' if english else '已验收') not in line



def test_representative_acceptance_does_not_require_every_variant():
    scope = json.loads((ROOT/'support/scope.json').read_text())
    results = json.loads((ROOT/'support/results.json').read_text())
    english = '\n'.join(support_matrix.feature_sections(scope, results, True))
    chinese = '\n'.join(support_matrix.feature_sections(scope, results, False))
    assert 'does not require every script' in english
    assert 'remain unverified, not failed' in english
    assert '不要求跑完目录内所有脚本' in chinese
    assert '不表示已验收的代表配置失败' in chinese
    for token in ('checkpoint', 'dtype', 'device', 'tolerances'):
        assert token in english
