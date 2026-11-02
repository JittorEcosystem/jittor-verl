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


def aggregate_tests(rows, device):
    """Module evidence is bounded by recorded nodes, never a full-suite pass."""
    statuses = [row['backends'][device] for row in rows]
    if any(status in ('supported', 'partial') for status in statuses):
        return 'partial'
    if statuses and all(status == 'not_applicable' for status in statuses):
        return 'not_applicable'
    if statuses and all(status == 'unsupported' for status in statuses):
        return 'unsupported'
    return 'unverified'


def example_groups(rows):
    """Keep real upstream task directories; flat tutorials remain individual tasks."""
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
        group = groups.setdefault(target, dict(target=target, kind='blob' if flat else 'tree',
                                               title=Path(source).stem if flat else '/'.join(parts[1:task_depth]), rows=[]))
        group['rows'].append(row)
    return [groups[key] for key in sorted(groups)]


def feature_sections(scope, results, english):
    lock = json.loads((ROOT/'upstream/lock.json').read_text())
    base = lock['repository'] + '/blob/' + lock['commit'] + '/'
    labels = {'unverified':'未验证','supported':'已验收','partial':'部分','unsupported':'不支持','not_applicable':'不适用'}
    rows = scope.get('upstream_features', [])
    tests = [row for row in rows if row['group'] == 'tests']
    examples = [row for row in rows if row['group'] == 'examples']
    suffix = '.en' if english else ''
    lines = ['## ' + ('Tests and examples' if english else '测试与示例'), '',
             ('Unit tests are aggregated into one row; example tasks follow in the same table, grouped by their upstream task directory. Source discovery is not runtime acceptance.' if english else '单测汇总为一行，示例按上游任务目录聚合，在同一表内列出大项。发现入口不代表运行验收。'), '',
             '| ' + ('Test / example' if english else '测试 / 示例') + ' | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |', '|---|---|---|---|---|']
    cells = []
    for device in BACKENDS:
        status = aggregate_tests(tests, device)
        value = status if english else labels[status]
        if status == 'partial':
            covered = sum(row['backends'][device] in ('supported', 'partial') for row in tests)
            value += (' (bounded evidence in %s/%s modules)' if english else '（%s/%s 个模块有有限证据）') % (covered, len(tests))
        cells.append(value)
    lines.append('| [' + ('Unit tests' if english else '单测') + '](testing' + suffix + '.md) | ' + ' | '.join(cells) + ' |')
    for group in example_groups(examples):
        title = '[' + group['title'] + '](' + lock['repository'] + '/' + group['kind'] + '/' + lock['commit'] + '/' + group['target'] + ')'
        limits = sorted({row['limitations'] for row in group['rows'] if row.get('limitations')})
        if limits:
            title += '<br>' + '; '.join(limits).replace('|','/').replace('\n',' ')
        cells = []
        for device in BACKENDS:
            status = aggregate_tests(group['rows'], device)
            value = status if english else labels[status]
            if status == 'partial':
                value += (' (recorded configurations only)' if english else '（仅记录的配置范围）')
            cells.append(value.replace('|','/'))
        lines.append('| ' + title + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', ('Example task rows link to pinned upstream directories. Flat tutorials without separate task directories remain individual topics. Script identities, evidence and limitations remain in the [testing records](testing.en.md). A passing variant does not accept every script, model or hardware combination in the task.' if english else '示例任务行链接到固定版本的上游目录。没有独立任务目录的平铺教程保留为各自主题。脚本身份、证据与限制保留在[测试记录](testing.md)中；某个变体通过不代表该任务下全部脚本、模型或硬件组合通过。'), '']
    lines += [('For each task, select a runnable representative configuration before testing and record its script, checkpoint/model size, dtype, device, tolerances and target acceptance level. Compare Jittor with an independent native reference under the same configuration. Acceptance does not require every script in the directory. Unselected variants or hardware-unavailable large models remain unverified, not failed; partial describes limited coverage, not failure of an accepted representative configuration.' if english else '每个任务先选择可运行的代表配置，记录脚本、checkpoint/模型规模、dtype、device、容差与目标验收等级，再与同配置的独立原生参考对拍。验收不要求跑完目录内所有脚本；未选变体或硬件无法运行的大模型保持未验证，不算失败。“部分”表示覆盖范围有限，不表示已验收的代表配置失败。'), '']
    lines += ['', ('Unit-test evidence remains bounded by its recorded nodes and hardware. Any accepted subset is partial here, even when every module has some evidence; a full-suite pass requires complete collection and execution evidence. Module/node mappings and limitations are linked from the testing guide. Host tests and native PyTorch runs never promote this row.' if english else '单测证据只覆盖已记录的节点与硬件。已验收子集在此汇总为“部分”，即使每个模块都有少量证据，也不能推导整套单测通过；完整验收需要完整收集与执行证据。模块/节点映射及限制见测试页入口。主机契约与原生 PyTorch 运行不会提升此行状态。'), '']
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
