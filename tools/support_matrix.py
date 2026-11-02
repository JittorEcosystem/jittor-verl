"""Validate evidence-backed device claims and generate the sole bilingual matrix."""
import argparse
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
    for case in scope['cases']:
        if set(case['backends']) != set(BACKENDS):
            raise ValueError('All four hardware families required')
        for device, status in case['backends'].items():
            if status not in ('unverified','supported','partial','unsupported','not_applicable'):
                raise ValueError('Unknown support status')
            if status in ('supported','partial'):
                validate_claim(case, device, results, compatibility)
            if status in ('unsupported','not_applicable','partial') and not case.get('limitations'):
                raise ValueError('Qualified support status requires a documented limitation')

def render(scope, results, english):
    labels = {'unverified':'待验收','supported':'已验收','partial':'部分','unsupported':'不支持','not_applicable':'不适用'}
    lines = ['# '+('Feature and hardware support' if english else '功能与芯片支持'), '',
             '[中文](support.md) · [English](support.en.md)', '',
             ('This is the sole support matrix, generated from scope and evidence. Official capability discovery is not acceptance or a support-rate denominator.' if english else '这是唯一支持范围表，由范围与证据生成。官方能力发现目录不是验收结果，目录数量也不是支持率分母。'), '',
             ('Host contracts: %s passed, %s skipped; no tensor/device execution. Missing external oracle bootstrap remains an explicit skip.' if english else '主机契约：%s 通过、%s 跳过；没有张量/设备执行。缺少外部独立 oracle bootstrap 的项目保持明确跳过。') % (results['passed'],results['skipped']), '',
             '| '+('Capability | Host evidence' if english else '能力 | 主机证据')+' | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |', '|---|---|---|---|---|---|']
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
    suffix='.en' if english else ''
    lines += ['', ('Each accepted cell requires matching framework/integration/upstream identity, physical platform, zero fallback delta, full successful lifecycle of every required node and a separate PyTorch oracle with reviewed numerical assertions. Hardware-specific exceptions remain scoped.' if english else '每个已验收单元格都要求框架/集成/上游源码匹配、真实平台、零 fallback 增量、每个要求节点完整通过，以及独立 PyTorch 对照和数值断言审查。单卡结论不能扩展为整个芯片家族。'), '',
              f'[Testing / 测试](testing{suffix}.md) · [Capability discovery / 能力目录](upstream-guide{suffix}.md) · [Benchmarks / 测速](benchmarks{suffix}.md)', '',
              ('Update scope and actual evidence, then run `python tools/support_matrix.py --update`. Host tests never automatically grant device support. See the support record schema.' if english else '先更新范围和真实证据，再执行 `python tools/support_matrix.py --update`。主机通过不自动提升设备状态；字段格式见 support 记录说明。'), '']
    return '\n'.join(lines)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--update',action='store_true');a=p.parse_args()
    scope=json.loads((ROOT/'support/scope.json').read_text());results=json.loads((ROOT/'support/results.json').read_text());compatibility=json.loads((ROOT/'compatibility.json').read_text())
    validate(scope,results,compatibility)
    for english in (False,True):
        path=ROOT/'docs'/('support.en.md' if english else 'support.md');text=render(scope,results,english)
        if a.update:path.write_text(text)
        elif path.read_text()!=text:raise ValueError('Stale support matrix; run --update')
    print('Validated support evidence and bilingual matrix')
if __name__=='__main__':main()
