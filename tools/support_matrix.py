"""Validate evidence-backed device claims and generate the sole bilingual matrix."""
import argparse
import copy
import json
import math
from pathlib import Path
from upstream_inventory import ROOT
BACKENDS = ('cpu', 'cuda', 'rocm', 'ascend')

def valid_tolerance(value):
    # bool is an int subclass; accept actual numeric values only.
    return ((type(value) is int and value >= 0) or
            (type(value) is float and math.isfinite(value) and value >= 0))

def lifecycle(run, nodes):
    if run.get('exit_code') != 0 or run.get('collection_errors') or not nodes or not set(nodes) <= set(run.get('collected', [])):
        raise ValueError('Missing or failed official test execution')
    for node in nodes:
        reports = [r for r in run.get('reports', []) if r.get('nodeid') == node]
        if {r.get('when') for r in reports} != {'setup', 'call', 'teardown'}:
            raise ValueError('Missing full setup/call/teardown lifecycle')
        if any(r.get('outcome') != 'passed' or r.get('wasxfail') for r in reports):
            raise ValueError('Skipped, xfailed or failed node cannot grant support')

def validate_claim(case, device, results, compatibility):
    run_id = case.get('runtime_evidence', {}).get(device)
    runs = results.get('runtime_runs', {})
    run = runs.get(run_id, {})
    if run.get('kind') == 'official-example':
        from example_evidence import validate_example
        return validate_example(case, device, results, compatibility)
    nodes = case.get('test_nodes', [])
    if run.get('kind') != 'official-tests' or run.get('backend') != 'jittor' or run.get('device') != device:
        raise ValueError('Host evidence cannot promote a device without matching runtime evidence')
    probe_kind = {'cpu':'cpu', 'cuda':'cuda', 'rocm':'cuda', 'ascend':'npu'}[device]
    if run.get('probe_device', '').split(':')[0] != probe_kind or not run.get('hardware'):
        raise ValueError('Missing hardware or mismatched probe')
    if run.get('platform_family') != device:
        raise ValueError('Hardware platform family differs from claim')
    if run.get('fallback_before') is None or run.get('fallback_after') != run.get('fallback_before'):
        raise ValueError('Fallback evidence missing or nonzero')
    if run.get('upstream_commit') != compatibility['upstream_commit'] or run.get('library_version') not in compatibility['upstream_versions']:
        raise ValueError('Upstream identity mismatch')
    if run.get('framework_source_commit') != compatibility['framework_source_commit'] or run.get('runtime_source_sha256') != results['runtime_source_sha256']:
        raise ValueError('Framework or integration source identity mismatch')
    if run.get('compat_version') != compatibility['compat_version'] or run.get('jittor_version') != compatibility['framework_version'] or run.get('compat_source_commit') != compatibility['framework_source_commit'] or run.get('integration_version') != compatibility['version']:
        raise ValueError('Missing installed package versions')
    lifecycle(run, nodes)
    oracle = runs.get(run.get('oracle_run_id'), {})
    if oracle.get('backend') != 'torch' or oracle.get('kind') != 'official-tests' or oracle.get('device') != device or oracle.get('platform_family') != device:
        raise ValueError('Missing independent same-platform PyTorch oracle')
    if oracle.get('hardware') != run['hardware'] or oracle.get('upstream_commit') != run['upstream_commit'] or oracle.get('library_version') != run['library_version']:
        raise ValueError('Oracle hardware/upstream mismatch')
    if oracle.get('probe_device','').split(':')[0] != probe_kind or not oracle.get('torch_version') or not oracle.get('torch_file'):
        raise ValueError('Oracle identity/probe missing')
    lifecycle(oracle, nodes)
    comparison = run.get('comparison', {})
    if comparison.get('kind') != 'official_assertions' or not set(nodes) <= set(comparison.get('reviewed_nodes', [])):
        raise ValueError('Numerical assertion review does not cover claimed nodes')
    if not comparison.get('description') or not valid_tolerance(comparison.get('atol')) or not valid_tolerance(comparison.get('rtol')):
        raise ValueError('Missing numerical comparison scope/tolerances')

def validate(scope, results, compatibility):
    for case in scope['cases'] + scope.get('upstream_features', []):
        if set(case['backends']) != set(BACKENDS):
            raise ValueError('All four hardware families required')
        for device, status in case['backends'].items():
            if status not in ('unverified','supported','partial','unsupported','not_applicable','blocked','failed','planned'):
                raise ValueError('Unknown support status')
            if status in ('supported','partial'):
                validate_claim(case, device, results, compatibility)
            if status in ('unsupported','not_applicable','partial','blocked','failed') and not case.get('limitations'):
                raise ValueError('Qualified support status requires a documented limitation')

def refresh_features(scope, catalog, paths):
    """Discover missing official rows without promoting or erasing existing evidence."""
    from feature_inventory import discover
    discovered = discover(catalog, paths)
    existing = scope.get('upstream_features', [])
    old = {item['id']: item for item in existing}
    if len(old) != len(existing):
        raise ValueError('Duplicate upstream feature ids')
    wanted = {item['id'] for item in discovered}
    if set(old) - wanted:
        raise ValueError('Upstream features disappeared; explicitly review stale rows before updating')
    result = copy.deepcopy(scope)
    rows = []
    for feature in discovered:
        row = copy.deepcopy(old.get(feature['id'], {
            'backends': {backend: 'unverified' for backend in BACKENDS},
            'test_nodes': [], 'runtime_evidence': {},
        }))
        row.update(feature)
        rows.append(row)
    result['upstream_features'] = rows
    return result


def example_groups(rows):
    """Keep real upstream task directories; flat tutorials remain individual tasks."""
    from task_sources import TASK_SOURCES
    reviewed = {source: task for task, sources in TASK_SOURCES.items() for source in sources}
    groups = {}
    for row in rows:
        source = row['sources'][0]
        parts = source.split('/')
        # Sphinx-gallery stores unrelated runnable tutorials in one flat directory.
        # That packaging directory is not a user task, so do not collapse them all.
        flat = len(parts) == 2 or parts[:2] == ['tutorials', 'sphinx_tuto']
        # These upstream folders collect distinct tasks rather than model variants.
        task_depth = 3 if parts[:1] == ['examples'] and len(parts) > 3 and parts[1] in ('sft', 'tuning', 'ascend_extras') else 2
        target = source if flat else '/'.join(parts[:task_depth])
        alias = None
        if target.startswith('examples/ascend_extras/') and parts[2] in ('grpo_trainer','gspo_trainer','ppo_trainer'):
            alias = target
            target = 'examples/' + parts[2]
        if reviewed.get(source) != target:
            raise ValueError('Unclassified official example task: ' + source)
        group = groups.setdefault(target, dict(target=target, kind='blob' if flat else 'tree',
                                               title=Path(source).stem if flat else '/'.join(parts[1:task_depth]), rows=[]))
        group['rows'].append(row)
        if alias and alias not in group.setdefault('aliases',[]):
            group['aliases'].append(alias)
    return [groups[key] for key in sorted(groups)]


def tasks(scope):
    from validation_report import make_tasks
    lock = json.loads((ROOT/'upstream/lock.json').read_text())
    names = json.loads((ROOT/'support/tasks.json').read_text())
    return make_tasks(scope, lock, names, example_groups)


def feature_sections(scope, results, english):
    from validation_report import render_support
    return render_support(tasks(scope), results, english).splitlines()


def render(scope, results, english):
    from validation_report import render_support
    return render_support(tasks(scope), results, english)


def render_validation(scope, results, english):
    from validation_report import render
    lock = json.loads((ROOT/'upstream/lock.json').read_text())
    return render(tasks(scope), results, lock, english)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--update',action='store_true');a=p.parse_args()
    scope=json.loads((ROOT/'support/scope.json').read_text());results=json.loads((ROOT/'support/results.json').read_text());compatibility=json.loads((ROOT/'compatibility.json').read_text())
    from upstream_inventory import check, catalog as derive_catalog, SNAPSHOT
    check()
    catalog = derive_catalog()
    paths = json.loads((SNAPSHOT/'source-tree.json').read_text())
    refreshed = refresh_features(scope, catalog, paths)
    if not a.update and refreshed != scope:
        raise ValueError('Official capability rows are missing or stale; run --update and review')
    scope = refreshed
    validate(scope,results,compatibility)
    if a.update:
        (ROOT/'support/scope.json').write_text(json.dumps(scope,indent=2,ensure_ascii=False)+'\n')
    for english in (False,True):
        path=ROOT/'docs'/('support.en.md' if english else 'support.md');text=render(scope,results,english)
        if a.update:path.write_text(text)
        elif path.read_text()!=text:raise ValueError('Stale support matrix; run --update')
        path=ROOT/'docs'/('validation.en.md' if english else 'validation.md');text=render_validation(scope,results,english)
        if a.update:path.write_text(text)
        elif not path.exists() or path.read_text()!=text:raise ValueError('Stale validation records; run --update')
    print('Validated support evidence and bilingual matrix')
if __name__=='__main__':main()
