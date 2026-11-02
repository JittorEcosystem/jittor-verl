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


def test_official_discovery_has_valid_unique_sources():
    catalog, paths = inputs()
    rows = feature_inventory.discover(catalog, paths)
    assert len({row['id'] for row in rows}) == len(rows)
    assert all(row['sources'] and set(row['sources']) <= set(paths) for row in rows)
    assert all(row['description_zh'] and row['description_en'] for row in rows)
    for prefix in ('verl/workers/engine/', 'verl/workers/rollout/',
                   'docs/advance/', 'docs/low_precision/', 'examples/'):
        assert any(any(source.startswith(prefix) for source in row['sources']) for row in rows)


def test_new_registered_algorithm_gets_pending_row_not_implicit_acceptance():
    catalog, paths = inputs()
    scope = support_matrix.refresh_features({'cases': []}, catalog, paths)
    changed = copy.deepcopy(catalog)
    changed['algorithm_registrations'].append({
        'function': 'compute_future_algorithm',
        'registration': 'register_adv_est(AdvantageEstimator.FUTURE)',
    })
    updated = support_matrix.refresh_features(scope, changed, paths)
    added = [row for row in updated['upstream_features']
             if row['id'] not in {old['id'] for old in scope['upstream_features']}]
    assert len(added) == 1
    assert set(added[0]['backends'].values()) == {'unverified'}
    assert not added[0]['test_nodes'] and not added[0]['runtime_evidence']
    assert len(scope['upstream_features']) + 1 == len(updated['upstream_features'])


def test_new_official_feature_document_is_not_silently_omitted():
    catalog, paths = inputs()
    scope = support_matrix.refresh_features({'cases': []}, catalog, paths)
    updated = support_matrix.refresh_features(scope, catalog, paths+['docs/advance/future_feature.md'])
    assert any('docs/advance/future_feature.md' in row['sources'] for row in updated['upstream_features'])
    assert updated != scope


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


def test_bilingual_pages_link_each_official_feature_before_adapter_details():
    scope = json.loads((ROOT/'support/scope.json').read_text())
    results = json.loads((ROOT/'support/results.json').read_text())
    for english in (False, True):
        text = support_matrix.render(scope, results, english)
        for row in scope['upstream_features']:
            assert row['sources'][0] in text
            assert row['description_en' if english else 'description_zh'].replace('|','/') in text
        assert text.index('## Official capability' if english else '## 官方能力') < text.index('## Adapter')


@pytest.mark.parametrize('english', [False, True])
def test_official_feature_limits_are_visible_in_both_languages(english):
    scope = json.loads((ROOT/'support/scope.json').read_text())
    results = json.loads((ROOT/'support/results.json').read_text())
    compatibility = json.loads((ROOT/'compatibility.json').read_text())
    row = scope['upstream_features'][0]
    row['backends']['cuda'] = 'unsupported'
    row['limitations'] = 'requires additional kernel | device constraint'
    support_matrix.validate(scope, results, compatibility)
    text = support_matrix.render(scope, results, english)
    assert 'requires additional kernel / device constraint' in text
