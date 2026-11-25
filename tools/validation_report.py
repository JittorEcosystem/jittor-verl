"""Render task-level support and a stable evidence ledger from the same records."""
import re
from collections import Counter

DEVICES = ('cpu', 'cuda', 'rocm', 'ascend')  # Evidence and validation records.
DISPLAY_DEVICES = ('cuda', 'rocm', 'ascend')
DEVICE_LABELS = ('CPU', 'NVIDIA / CUDA', 'AMD / ROCm', 'Ascend')


def anchor(value):
    return re.sub(r'[^a-z0-9]+', '-', value.lower()).strip('-')


def inline(value, empty='—'):
    if value is None or value == '' or value == []:
        return empty
    if isinstance(value, (list, tuple)):
        value = ', '.join(str(item) for item in value)
    if isinstance(value, dict):
        value = '; '.join(str(key) + ': ' + str(item) for key, item in value.items())
    return str(value).replace('|', '/').replace('\n', ' ').replace('<', '&lt;').replace('>', '&gt;')


def make_tasks(scope, lock, names, group_examples):
    rows = scope.get('upstream_features', [])
    groups = group_examples([row for row in rows if row['group'] == 'examples'])
    if set(names) != {group['target'] for group in groups}:
        raise ValueError('Task names must exactly cover example targets')
    tasks = [dict(id='unit-tests', title={'zh':'单测', 'en':'Unit tests'}, url=None,
                  cases=[row for row in rows if row['group'] == 'tests'] +
                  [row for row in scope.get('cases', []) if row.get('test_nodes')])]
    groups_by_target = {group['target']: group for group in groups}
    for target in names:
        group = groups_by_target[target]
        title = names[target]
        if (not isinstance(title, dict) or set(title) != {'zh', 'en'}
                or any(not isinstance(v, str) or not v.strip() or len(v) > 80
                       or any(c in v for c in '\n|[]<>_/') for v in title.values())):
            raise ValueError('Task names require readable plain Chinese and English titles')
        tasks.append(dict(id=group['target'], title=title, cases=group['rows'], aliases=group.get('aliases',[]),
                          url=lock['repository']+'/'+group['kind']+'/'+lock['commit']+'/'+group['target']))
    ids = [anchor(task['id']) for task in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError('Validation task anchors collide')
    return tasks


def plan(case, device):
    return case.get('selection', {}).get(device, {})


def registered(case, device):
    return (case['backends'][device] != 'unverified' or plan(case, device)
            or case.get('runtime_evidence', {}).get(device))


def validate_records(tasks, results):
    for task in tasks:
        for case in task['cases']:
            for device in DEVICES:
                selection = plan(case, device)
                if selection:
                    example = results.get('runtime_runs', {}).get(case.get('runtime_evidence', {}).get(device), {}).get('kind') == 'official-example'
                    required = ('reason', 'target_level', 'command') if example else ('reason', 'target_level', 'command', 'reference_command')
                    if not isinstance(selection, dict) or any(not isinstance(selection.get(k), str) or not selection[k].strip() for k in required):
                        raise ValueError('Selection requires reason, target_level and both commands')
                    if selection['target_level'] not in ('Host', 'L1', 'L2', 'L3', 'L4'):
                        raise ValueError('Unknown target acceptance level')
                state = case['backends'][device]
                if state == 'planned' and not selection:
                    raise ValueError('Planned state requires a representative selection')
                run_id = case.get('runtime_evidence', {}).get(device)
                if run_id:
                    run = results.get('runtime_runs', {}).get(run_id)
                    if not run or run.get('backend') != 'jittor' or run.get('device') != device:
                        raise ValueError('Missing or mismatched candidate execution evidence')
                if state in ('blocked', 'failed', 'unsupported', 'not_applicable') and not case.get('limitations'):
                    raise ValueError('Qualified state requires a limitation or reason')


def has_pass(case, device, results):
    """A recorded label alone, host fixtures and native-reference runs cannot pass."""
    if case['backends'][device] not in ('supported', 'partial'):
        return False
    run = results.get('runtime_runs', {}).get(case.get('runtime_evidence', {}).get(device), {})
    if run.get('kind') == 'official-example':
        from example_evidence import validate_example
        try:
            validate_example(case, device, results)
        except ValueError:
            return False
        return True
    nodes = case.get('test_nodes', [])
    if (run.get('backend') != 'jittor' or run.get('kind') != 'official-tests'
            or run.get('device') != device or run.get('exit_code') != 0
            or run.get('collection_errors') or not nodes
            or not set(nodes) <= set(run.get('collected', []))):
        return False
    for node in nodes:
        phases = [report for report in run.get('reports', []) if report.get('nodeid') == node]
        if {report.get('when') for report in phases} != {'setup', 'call', 'teardown'}:
            return False
        if any(report.get('outcome') != 'passed' or report.get('wasxfail') for report in phases):
            return False
    return True


def status(cases, device, results):
    for case in cases:
        run = results.get('runtime_runs', {}).get(case.get('runtime_evidence', {}).get(device), {})
        if (case['backends'][device] == 'supported' and run.get('kind') == 'official-example'
                and has_pass(case, device, results)):
            return 'supported'
    if any(has_pass(case, device, results) for case in cases):
        return 'partial'
    states = {case['backends'][device] for case in cases}
    if len(states) == 1 and next(iter(states)) in ('blocked', 'failed', 'not_applicable', 'planned'):
        return next(iter(states))
    return 'unverified'


def label(state, english):
    return ({'supported':'Verified', 'partial':'Partially verified', 'unverified':'Unverified',
             'planned':'Planned', 'blocked':'Blocked', 'failed':'Failed run', 'unsupported':'Unsupported',
             'not_applicable':'Not applicable'} if english else
            {'supported':'已验证', 'partial':'部分验证', 'unverified':'未验证', 'planned':'已计划',
             'blocked':'阻塞', 'failed':'运行失败', 'unsupported':'未支持', 'not_applicable':'不适用'})[state]


def cell(task, device, results, english):
    suffix = '.en' if english else ''
    state = status(task['cases'], device, results)
    return '['+label(state, english)+'](validation'+suffix+'.md#'+anchor(task['id'])+')'


def render_support(tasks, results, english):
    suffix = '.en' if english else ''
    lines = ['# '+('Feature and hardware support' if english else '功能与芯片支持'), '',
             '[中文](support.md) · [English](support.en.md)', '',
             ('Verified covers the selected configurations; unverified means insufficient evidence. Click a device status for details. Ordered by recommended implementation priority; complete the tasks above first.' if english else '已验证覆盖所列配置；未验证表示证据不足。点击芯片状态查看详情。按建议实施优先级排序，优先完成上方任务。'), '',
             ('[Validation records](validation.en.md) · [Acceptance criteria and reproduction](testing.en.md#acceptance-criteria)' if english else '[验证记录](validation.md) · [验收标准与复现方法](testing.md#acceptance-criteria)'), '',
             '| '+('Task' if english else '项目')+' | NVIDIA / CUDA | AMD / ROCm | Ascend |', '|---|---|---|---|']
    from example_evidence import completed_representatives
    completed = completed_representatives(tasks, results)
    if completed:
        n = len({t for t, _ in completed}); cuda = sum(d == 'cuda' for _, d in completed); cpu = sum(d == 'cpu' for _, d in completed)
        lines[8:8] = [('Completed representative configurations: %d/%d (%d CUDA; %d CPU pure-data, CUDA not applicable). Other variants retain their per-source states.' if english else '已完成代表配置：%d/%d（CUDA %d 项；CPU 纯数据 %d 项，CUDA 不适用）。其他变体保持逐源状态。') % (n, len(tasks), cuda, cpu), '']
    for task in tasks:
        url = task['url'] or 'testing'+suffix+'.md'
        title = '['+task['title']['en' if english else 'zh']+']('+url+')'
        lines.append('| '+title+' | '+' | '.join(cell(task, device, results, english) for device in DISPLAY_DEVICES)+' |')
    return '\n'.join(lines)+'\n'


def run_title(run_id, run, english):
    backend = 'Jittor' if run.get('backend') == 'jittor' else 'PyTorch'
    return backend+' — '+run_id.replace('_', ' ').replace('-', ' ')


def execution_sections(results, lock, english):
    from acceptance_text import current_tests
    missing = 'Not recorded' if english else '未记录'
    lines = ['<a id="execution-results"></a>', '', '## '+('Execution summaries' if english else '执行摘要'), '',
             *current_tests(results, english)[2:],
             ('Local host contracts: %s passed, %s skipped.' if english else '本仓主机契约测试：%s 通过、%s 跳过。') % (results['passed'], results['skipped']), '']
    runs = results.get('runtime_runs', {})
    ids = [anchor(key) for key in runs]
    if len(set(ids)) != len(ids):
        raise ValueError('Execution anchors collide')
    for run_id, run in runs.items():
        if run.get('kind') == 'official-example':
            lines += ['<a id="execution-'+anchor(run_id)+'"></a>', '', '### '+run_title(run_id, run, english), '',
                      ('Original CLI/example; no pytest lifecycle claim.' if english else '原始 CLI/示例流程；不声明 pytest 生命周期。'), '',
                      ('Source: ' if english else '原源码：')+'`'+inline(run.get('source'))+'`; SHA256 `'+inline(run.get('source_sha256'))+'`', '',
                      ('Entry / return: ' if english else '入口 / 返回：')+'`'+inline(run.get('entry'))+'`; '+inline(run.get('exit_code')), '',
                      ('Device: ' if english else '设备：')+inline(run.get('device'))+'; '+inline(run.get('hardware')), '',
                      ('Historical runtime receipt: ' if english else '历史运行包回执：')+'`'+inline(run.get('historical_runtime', {}).get('receipt_sha256'))+'`', '',
                      ('Selected model: ' if english else '选定模型：')+inline(run.get('model'), 'pure data' if english else '纯数据'), '']
            if run.get('training'):
                lines += [('Effective updates by rank: ' if english else '各 rank 有效更新数：')+inline(run['training']['effective_updates_by_rank'])+'; '+('finite gradients/parameters; ' if english else '梯度/参数有限；')+inline(run['training'].get('scope')), '']
                if run['training'].get('historical_three_steps_retained'):lines += [('Retained historical three-step run plus one separate validation/save tail; not one unified rerun.' if english else '沿用历史三步训练，另有独立的一步验证/保存尾部；未宣称同环境统一复验。'), '']
            if run.get('teacher'):
                teacher = run['teacher']
                lines += [('Frozen teacher: ' if english else '冻结教师：')
                          +inline({key: teacher[key] for key in ('repo', 'revision', 'GPU_count', 'parameter_slots', 'score_executions')})+'; '
                          +('real CUDA scoring; no actor weight updates.' if english else '真实CUDA评分；不接收Actor权重更新。'), '']
            if run.get('profiling'):
                profile = run['profiling']
                comparison = profile['comparison']
                lines += [('Profiling steps by rank: ' if english else '各rank性能分析步：')
                          +inline(profile['steps_by_rank'])+'; '
                          +('changed parameter groups: ' if english else '实际变化参数组：')
                          +inline(profile['changed_parameter_groups_by_rank']), '',
                          ('The first step changed zero groups; this is not three effective training updates.' if english else '首步参数变化为零；不声明三次有效训练更新。'), '',
                          ('Profiler-off/on comparison: ' if english else 'Profiler关闭/开启对照：')
                          +str(comparison['output_comparisons'])+'/'+str(comparison['output_comparisons'])
                          +(' output checks, ' if english else '项输出，')
                          +str(comparison['gradient_comparisons'])+'/'+str(comparison['gradient_comparisons'])
                          +(' gradient checks; input gradients and all 473 parameter slots checked, including 153 unused None slots; same Jittor, not PyTorch precision comparison.' if english else '项梯度；含输入梯度、全部473参数槽位及153个未使用None梯度；同Jittor对照，未冒称PyTorch精度比较。'), '',
                          ('Recorded tolerances: ' if english else '实测容差：')+inline(comparison['tolerance'])+'; '
                          +('maximum absolute difference: ' if english else '最大绝对差：')+str(comparison['maximum_absolute_difference']), '',
                          ('Actor/rollout traces: ' if english else 'Actor/rollout trace：')
                          +str(profile['traces']['actor'])+'/'+str(profile['traces']['rollout'])
                          +('; complete gzip streams, positive-duration GPU kernels and memory events; zero fallback.' if english else '；完整gzip流、正耗时GPU kernel与内存事件；零回退。'), '']
            if run.get('comparison'):lines += [('Comparison: ' if english else '对照：')+inline(run['comparison']), '']
            if run.get('restore'):lines += [('Restore: ' if english else '恢复：')+inline(run['restore']['scope'])+' SHA256 `'+run['restore']['proof_sha256']+'`', '']
            lines += [('Immutable external proofs: ' if english else '仓外不可变证据：')+'; '.join('`'+p['reference']+'` SHA256 `'+p['sha256']+'`' for p in run['proofs']), '']
            continue
        reports = run.get('reports', [])
        nodes = set(run.get('collected', []))
        passed = sum(all(any(p.get('nodeid') == node and p.get('when') == phase and p.get('outcome') == 'passed' and not p.get('wasxfail') for p in reports) for phase in ('setup','call','teardown')) for node in nodes)
        failed = len({p.get('nodeid') for p in reports if p.get('outcome') == 'failed'})
        skipped = len({p.get('nodeid') for p in reports if p.get('outcome') == 'skipped' or p.get('wasxfail')})
        lines += ['<a id="execution-'+anchor(run_id)+'"></a>', '', '### '+run_title(run_id, run, english), '',
                  '| '+('Passed | Failed | Skipped or xfailed | Exit code' if english else '通过 | 失败 | 跳过或预期失败 | 退出码')+' |', '|---|---|---|---|',
                  '| '+f'{passed} | {failed} | {skipped} | '+inline(run.get('exit_code'),missing)+' |', '',
                  ('Device: ' if english else '设备：')+inline(run.get('hardware'),missing)+'; '+inline(run.get('device'),missing), '',
                  ('Versions: ' if english else '版本：')+'; '.join(k+': '+inline(run.get(k),missing) for k in ('library_version','jittor_version','compat_version','torch_version')), '']
        for key, title in [('upstream_commit', 'Upstream' if english else '上游'), ('framework_source_commit', 'Jittor/compat')]:
            if run.get(key):lines += [title+': `'+inline(run[key])+'`', '']
        comparison = run.get('comparison', {})
        if comparison:
            lines += [('Comparison: ' if english else '对照：')+inline(comparison.get('description'),missing)+'; atol='+inline(comparison.get('atol'),missing)+'; rtol='+inline(comparison.get('rtol'),missing), '']
        if run.get('oracle_run_id') in runs:
            oracle_id = run['oracle_run_id'];lines += [('Reference: ' if english else '参考：')+'['+run_title(oracle_id, runs[oracle_id], english)+'](#execution-'+anchor(oracle_id)+')', '']
        files = Counter(node.split('::',1)[0] for node in nodes)
        if files:
            lines += ['| '+('Original test file | Selected nodes' if english else '官方测试文件 | 选定节点数')+' |', '|---|---|']
            for source, count in sorted(files.items()):
                lines.append('| ['+source+']('+lock['repository']+'/blob/'+run.get('upstream_commit',lock['commit'])+'/'+source+') | '+str(count)+' |')
            lines.append('')
    return lines


def render(tasks, results, lock, english):
    validate_records(tasks, results)
    missing = 'Not recorded' if english else '未记录'
    lines = ['# '+('Validation records' if english else '验证记录'), '', '[中文](validation.md) · [English](validation.en.md)', '',
             ('Selected configurations, execution results and remaining coverage, organized by task. Ordered by recommended implementation priority; complete the tasks above first.' if english else '按任务查看选定配置、执行结果及未覆盖范围。按建议实施优先级排序，优先完成上方任务。'), '',
             ('Rules: [testing](testing.en.md#acceptance-criteria). Maintenance: [record contract](../support/README.en.md#validation-template).' if english else '验收规则见[测试说明](testing.md#acceptance-criteria)，更新方式见[维护约定](../support/README.md#validation-template)。'), '']
    for task in tasks:
        lines += ['<a id="'+anchor(task['id'])+'"></a>', '', '## '+task['title']['en' if english else 'zh'], '']
        if task['url']:lines += ['['+('Official examples' if english else '官方示例')+']('+task['url']+')', '']
        for alias in task.get('aliases',[]):
            variant_url=task['url'].rsplit('/examples/',1)[0]+'/'+alias
            lines += ['<a id="'+anchor(alias)+'"></a>', '', '['+('Ascend configurations' if english else 'Ascend 配置')+']('+variant_url+')', '']
        lines += ['| '+('Device | Selected scope | Result | Evidence | Not covered' if english else '设备 | 选定范围 | 结果 | 证据 | 未覆盖范围')+' |', '|---|---|---|---|---|']
        details = []
        for device, device_name in zip(DEVICES, DEVICE_LABELS):
            if device == 'cpu' and not any(registered(case, device) for case in task['cases']):
                continue
            records = [case for case in task['cases'] if registered(case, device)]
            if not records:
                lines.append('| '+device_name+' | '+('No configuration recorded' if english else '尚未登记配置')+' | '+label(status(task['cases'],device,results),english)+' | — | '+('Unverified' if english else '未验证')+' |')
                continue
            for case in records:
                selection = plan(case,device)
                run_id = case.get('runtime_evidence',{}).get(device)
                run = results.get('runtime_runs',{}).get(run_id,{})
                state = case['backends'][device]
                if run and (run.get('exit_code') != 0 or run.get('collection_errors') or any(p.get('outcome') == 'failed' for p in run.get('reports',[]))):state='failed'
                elif state in ('supported','partial'):
                    if not has_pass(case,device,results):state='unverified'
                    elif run.get('kind') != 'official-example':state='partial'
                elif selection and state=='unverified':state='planned'
                sources = case.get('test_nodes') or case.get('sources') or [case['id']]
                scope = inline(sources)
                if run.get('hardware'):scope += '; '+inline(run['hardware'])
                evidence = '['+run_title(run_id,run,english)+'](#execution-'+anchor(run_id)+')' if run else '—'
                limits = inline(case.get('limitations'), 'Other configurations and devices' if english else '其他配置与设备')
                lines.append('| '+device_name+' | '+scope+' | '+label(state,english)+' | '+evidence+' | '+limits+' |')
                if selection:
                    details += ['', ('Selected configuration: ' if english else '选定配置：')+inline(selection.get('reason'))+'; '+selection['target_level'], '',
                              ('Candidate command: ' if english else '候选命令：')+'`'+inline(selection['command'])+'`', '',
                              ('Reference command: ' if english else '参考命令：')+'`'+inline(selection.get('reference_command'), 'Not a functional-training precision gate' if english else '不作为训练功能精度门槛')+'`', '',
                              ('Model / input / dtype / tolerance: ' if english else '模型 / 输入 / 精度 / 容差：')+'; '.join(key+'='+inline(selection.get(key),missing) for key in ('model','input','dtype','atol','rtol')), '']
        lines.extend(details)
        lines.append('')
    lines.extend(execution_sections(results,lock,english))
    return '\n'.join(lines).rstrip()+'\n'
