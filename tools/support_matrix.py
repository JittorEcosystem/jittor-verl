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
            if status not in ('unverified','supported','partial','unsupported','not_applicable'):
                raise ValueError('Unknown support status')
            if status in ('supported','partial'):
                validate_claim(case, device, results, compatibility)
            if status in ('unsupported','not_applicable','partial') and not case.get('limitations'):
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


def feature_sections(scope, results, english):
    from feature_inventory import GROUP_TITLES
    lock = json.loads((ROOT/'upstream/lock.json').read_text())
    base = lock['repository'] + '/blob/' + lock['commit'] + '/'
    labels = {'unverified':'未验证','supported':'已验收','partial':'部分','unsupported':'不支持','not_applicable':'不适用'}
    lines = []
    for group, titles in GROUP_TITLES.items():
        rows = [row for row in scope.get('upstream_features', []) if row['group'] == group]
        lines += ['## ' + titles['en' if english else 'zh'], '']
        if group == 'tests':
            lines += [(f'{len(rows)} original test modules. Each row is a test target, not evidence that every parameterized node or device has passed.' if english else f'{len(rows)} 个原始测试模块。每行是测试目标，不表示其中所有参数化节点或设备均已通过。'), '']
        else:
            lines += [(f'{len(rows)} original example/tutorial scripts with execution entries. Follow each pinned source for dependencies, assets and launch arguments; source discovery does not prove a successful run. Configuration files, helpers and documentation are not standalone acceptance rows.' if english else f'{len(rows)} 个具有执行入口的官方示例/教程脚本。依赖、资源和启动参数以固定原件为准；发现入口不代表已经运行成功。配置、辅助模块与普通文档不单列为验收项。'), '']
        lines += ['| ' + ('Test / example and original path' if english else '测试 / 示例及原始路径') + ' | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |', '|---|---|---|---|---|']
        for row in rows:
            source = row['sources'][0]
            title = '[' + source + '](' + base + source + ')'
            if '/experimental/' in source:
                title += ' (' + ('experimental' if english else '实验性') + ')'
            if row.get('limitations'):
                title += '<br>' + row['limitations'].replace('|','/').replace('\n',' ')
            cells = []
            for device in BACKENDS:
                status = row['backends'][device]
                value = status if english else labels[status]
                if status in ('supported','partial'):
                    value += ' (' + results['runtime_runs'][row['runtime_evidence'][device]]['hardware'] + ')'
                cells.append(value.replace('|','/'))
            lines.append('| ' + title + ' | ' + ' | '.join(cells) + ' |')
        lines.append('')
    return lines


def render(scope, results, english):
    from acceptance_text import current_tests, acceptance
    lines = ['# ' + ('Feature and hardware support' if english else '功能与芯片支持'), '',
             '[中文](support.md) · [English](support.en.md)', '',
             *current_tests(results, english),
             (("Local host contracts: %s passed, %s skipped; no tensor/device execution." if english else "本仓主机契约测试：%s 通过、%s 跳过；不代表张量或设备执行。") % (results['passed'], results['skipped'])), '',
             *acceptance(english, tensor_container=False),
             *feature_sections(scope, results, english)]
    suffix = '.en' if english else ''
    lines += [('Local adapter/tool contracts and evidence schemas belong in the [maintenance record](../support/README.en.md). They do not grant support to official tests or examples.' if english else '本仓 adapter/工具契约与证据字段保留在[维护记录](../support/README.md)，不据此提升官方测试或示例的支持状态。'), '',
              f'[Testing / 测试](testing{suffix}.md) · [Official guides / 官方教程](upstream-guide{suffix}.md) · [Benchmarks / 测速](benchmarks{suffix}.md)', '']
    return '\n'.join(lines)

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
    print('Validated support evidence and bilingual matrix')
if __name__=='__main__':main()
