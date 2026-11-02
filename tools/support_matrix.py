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
    rows = scope.get('upstream_features', [])
    if not rows:
        return []
    language = 'en' if english else 'zh'
    commit = results['upstream_commit'] if 'upstream_commit' in results else json.loads((ROOT/'compatibility.json').read_text())['upstream_commit']
    base = 'https://github.com/verl-project/verl/blob/' + commit + '/'
    labels = {'unverified':'待验收','supported':'已验收','partial':'部分','unsupported':'不支持','not_applicable':'不适用'}
    groups = [group for group in GROUP_TITLES if any(row['group'] == group for row in rows)]
    lines = ['## '+('Official capability inventory' if english else '官方能力范围'), '',
             ('Pinned upstream: ' if english else '固定上游：') + '[verl 0.9.1 @ '+commit[:12]+']('+base+'README.md)'+('.' if english else '。'), '',
             (f'{len(rows)} source-backed entries in {len(groups)} groups. Algorithm primitives, full training workflows and optional backends are separate dimensions and can overlap; the count is not a support percentage or a promise that every cross-product works.' if english else f'按固定源码展开 {len(groups)} 类、{len(rows)} 个能力条目。算法算子、完整训练流程与可选后端分开列出，存在交叉；条目数不是支持率，也不表示任意组合均可运行。'), '',
             ('Each source link points to the pinned official implementation, configuration, example or guide. Extension guides and experimental paths remain extension/experimental candidates. A pending row means no Jittor acceptance evidence, not that upstream lacks the capability.' if english else '每行链接到固定版本的官方实现、配置、示例或指南。扩展指南和 experimental 路径保留其扩展/实验性质。“待验收”表示尚无 Jittor 验收证据，不表示上游没有该能力。'), '',
             ('This is a review inventory derived from declared entry points, not an exhaustive behavioral specification. Model checkpoints, precision, parallelism, worker processes and hardware combinations need separate execution cases. Configuration/source-module/test-file inventories remain available in the [upstream guide](upstream-guide.en.md).' if english else '这是从官方入口发现的验收清单，不是所有行为的完整规格。具体模型、精度、并行策略、worker 进程和硬件组合仍需分别验收。配置、源码模块和测试文件的完整发现目录见[上游指南](upstream-guide.md)。'), '']
    for group in groups:
        lines += ['### '+GROUP_TITLES[group][language], '',
                  '| '+('Capability / official source' if english else '能力 / 官方依据')+' | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |',
                  '|---|---|---|---|---|']
        for row in (item for item in rows if item['group'] == group):
            title = row['description_'+language].replace('|', '/')
            sources = row['sources']
            title = '['+title+']('+base+sources[0]+')'
            if len(sources)>1:
                title += ' '+(' / '.join('['+str(i+2)+']('+base+path+')' for i,path in enumerate(sources[1:])))
            if row.get('limitations'):
                title += '<br>'+('Limit: ' if english else '限制：')+row['limitations'].replace('|','/').replace('\n',' ')
            cells = []
            for device in BACKENDS:
                status = row['backends'][device]
                value = status if english else labels[status]
                if status in ('supported','partial'):
                    value += ' ('+results['runtime_runs'][row['runtime_evidence'][device]]['hardware']+')'
                cells.append(value.replace('|','/'))
            lines.append('| '+title+' | '+' | '.join(cells)+' |')
        lines.append('')
    return lines


def render(scope, results, english):
    labels = {'unverified':'待验收','supported':'已验收','partial':'部分','unsupported':'不支持','not_applicable':'不适用'}
    lines = ['# '+('Feature and hardware support' if english else '功能与芯片支持'), '',
             '[中文](support.md) · [English](support.en.md)', '',
             ('This is the sole support matrix, generated from scope and evidence. Official capability discovery is not acceptance or a support-rate denominator.' if english else '这是唯一支持范围表，由范围与证据生成。官方能力发现目录不是验收结果，目录数量也不是支持率分母。'), '',
             ('Host contracts: %s passed, %s skipped; no tensor/device execution. Missing external oracle bootstrap remains an explicit skip.' if english else '主机契约：%s 通过、%s 跳过；没有张量/设备执行。缺少外部独立 oracle bootstrap 的项目保持明确跳过。') % (results['passed'],results['skipped']), '',
             '| '+('Capability | Host evidence' if english else '能力 | 主机证据')+' | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |', '|---|---|---|---|---|---|']
    from acceptance_text import current_tests, acceptance
    overview = current_tests(results, english)
    lines = lines[:4] + overview[:2] + [lines[6], ''] + overview[2:] + [
        '### '+('Adapter and tooling contracts' if english else 'Adapter 与工具契约'), '',
        ('These are the existing local checks, not the full upstream feature list. Fixture success does not accept an end-to-end workflow.' if english else '以下保留已有本仓检查，不代表上游功能全集。fixture 通过不能提升完整工作流的支持状态。'), '',
    ] + lines[8:]
    for case in scope['cases']:
        title=case.get('description_en',case['description']) if english else case.get('description_zh',case['description'])
        cells=[]
        for device in BACKENDS:
            status=case['backends'][device];cell=status if english else labels[status]
            if status in ('supported','partial'):
                run=results['runtime_runs'][case['runtime_evidence'][device]]
                cell+=' ('+run['hardware']+')'
            cells.append(cell)
        host = case['host_contract']
        if not english:
            host = {'fixture_subset_passed':'受控 fixture 契约通过', 'tool_negative_controls_only; numerical execution unverified':'工具负向测试；数值待验收'}.get(host, host)
        lines.append('| '+title+' | '+host+' | '+' | '.join(cells)+' |')
        if case.get('limitations'):
            lines.append('')
            lines.append(title+': '+case['limitations'])
            lines.append('')
    lines += ['', *acceptance(english, tensor_container=False), *feature_sections(scope, results, english)]
    suffix='.en' if english else ''
    lines += ['', ('Each accepted cell requires matching framework/integration/upstream identity, physical platform, zero fallback delta, full successful lifecycle of every required node and a separate PyTorch oracle with reviewed numerical assertions. Hardware-specific exceptions remain scoped.' if english else '每个已验收单元格都要求框架/集成/上游源码匹配、真实平台、零 fallback 增量、每个要求节点完整通过，以及独立 PyTorch 对照和数值断言审查。单卡结论不能扩展为整个芯片家族。'), '',
              f'[Testing / 测试](testing{suffix}.md) · [Capability discovery / 能力目录](upstream-guide{suffix}.md) · [Benchmarks / 测速](benchmarks{suffix}.md)', '',
              ('Update scope and actual evidence, then run `python tools/support_matrix.py --update`. Host tests never automatically grant device support. See the support record schema.' if english else '先更新范围和真实证据，再执行 `python tools/support_matrix.py --update`。主机通过不自动提升设备状态；字段格式见 support 记录说明。'), '']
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
