"""The public template preserves bounded, negative and planned evidence."""
import copy
import json
from pathlib import Path
import re
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import support_matrix
import validation_report as report


def inputs():
    return json.loads((ROOT/'support/scope.json').read_text()), json.loads((ROOT/'support/results.json').read_text())


def test_all_device_links_target_stable_bilingual_task_anchors():
    scope,results=inputs();tasks=support_matrix.tasks(scope)
    for english in (False,True):
        text=support_matrix.render(scope,results,english)
        ledger=support_matrix.render_validation(scope,results,english)
        suffix='.en' if english else ''
        links=re.findall(r'\]\(validation'+re.escape(suffix)+r'\.md#([^)]*)\)',text)
        assert len(links)==len(tasks)*3
        assert set(links)=={report.anchor(task['id']) for task in tasks}
        assert all(ledger.count('<a id="'+key+'"></a>')==1 for key in set(links))
        assert '| '+('Device | Selected scope | Result | Evidence | Not covered' if english else '设备 | 选定范围 | 结果 | 证据 | 未覆盖范围') in ledger
        assert 'results.json' not in text and 'results.json' not in ledger
        assert '## ' not in text


@pytest.mark.parametrize('mutation',['missing','extra','empty','raw_path','language','collision'])
def test_task_names_and_anchors_reject_inconsistent_inputs(mutation):
    scope,_=inputs();lock=json.loads((ROOT/'upstream/lock.json').read_text());names=json.loads((ROOT/'support/tasks.json').read_text())
    key=next(iter(names))
    if mutation=='missing':names.pop(key)
    elif mutation=='extra':names['examples/not_real']={'zh':'虚构','en':'Invented'}
    elif mutation=='empty':names[key]['zh']=' '
    elif mutation=='raw_path':names[key]['en']='examples/raw_file.py'
    elif mutation=='language':names[key].pop('zh')
    else:
        groups=[dict(target='examples/a_b',kind='tree',rows=[]),dict(target='examples/a-b',kind='tree',rows=[])]
        names={g['target']:{'zh':'任务','en':'Task'} for g in groups}
        with pytest.raises(ValueError,match='collide'):report.make_tasks(scope,lock,names,lambda rows:groups)
        return
    with pytest.raises(ValueError):report.make_tasks(scope,lock,names,support_matrix.example_groups)


def test_actual_bounded_evidence_is_partial_and_native_reference_is_not_a_pass():
    from test_support_evidence import fixture
    scope,results,compatibility=fixture();case=scope['cases'][0]
    support_matrix.validate(scope,results,compatibility)
    assert report.status([case], 'cpu', results)=='partial'
    case['runtime_evidence']['cpu']='oracle'
    assert report.status([case], 'cpu', results)=='unverified'
    case['runtime_evidence']['cpu']='missing'
    assert report.status([case], 'cpu', results)=='unverified'


@pytest.mark.parametrize('state',['planned','blocked','failed','unsupported','not_applicable'])
def test_plan_and_negative_records_remain_visible_without_whole_task_promotion(state):
    scope,results=inputs()
    cases=[row for row in scope['upstream_features'] if row['group']=='tests']
    row=cases[0];row['backends']['cpu']=state;row['limitations']='Only this chosen case; unavailable prerequisite'
    if state=='planned':row['selection']={'cpu':dict(reason='Small representative case',target_level='L2',command='python candidate.py',reference_command='python reference.py',model='small checkpoint',dtype='float32',input='fixed input',atol='1e-5',rtol='1e-5')}
    assert report.status(cases,'cpu',results)=='unverified'
    for english in (False,True):
        ledger=support_matrix.render_validation(scope,results,english)
        assert report.label(state,english) in ledger
        assert '| CPU |' in ledger
        assert 'unavailable prerequisite' in ledger
        unit_section = ledger.split('<a id="unit-tests"></a>', 1)[1].split('<a id="examples-', 1)[0]
        assert 'Partially verified' not in unit_section and '部分验证' not in unit_section
        if state=='planned':assert 'python candidate.py' in ledger and 'small checkpoint' in ledger


def test_failed_run_links_to_readable_execution_summary():
    scope,results=inputs();row=scope['upstream_features'][0]
    row['runtime_evidence']={'cpu':'failed-case'}
    results['runtime_runs']['failed-case']=dict(backend='jittor',device='cpu',kind='official-tests',exit_code=1,hardware='fixture CPU',collected=['tests/a.py::test_a'],reports=[dict(nodeid='tests/a.py::test_a',when='call',outcome='failed')])
    ledger=support_matrix.render_validation(scope,results,True)
    assert 'Failed run' in ledger
    assert '(#execution-failed-case)' in ledger
    assert '<a id="execution-failed-case"></a>' in ledger
    assert 'fixture CPU' in ledger
    failed_section = ledger.split('<a id="execution-failed-case"></a>', 1)[1]
    assert 'Partially verified' not in failed_section


@pytest.mark.parametrize('mutation',['no_command','level','run_missing','run_device','reason'])
def test_invalid_validation_record_is_rejected(mutation):
    scope,results=inputs();row=scope['upstream_features'][0]
    row['selection']={'cpu':dict(reason='Chosen small case',target_level='L2',command='candidate',reference_command='oracle')}
    if mutation=='no_command':row['selection']['cpu'].pop('command')
    elif mutation=='level':row['selection']['cpu']['target_level']='L99'
    elif mutation=='reason':row['backends']['cpu']='not_applicable'
    else:
        row['runtime_evidence']={'cpu':'missing'}
        if mutation=='run_device':results['runtime_runs']['missing']=dict(backend='jittor',device='cuda')
    with pytest.raises(ValueError):support_matrix.render_validation(scope,results,True)


def test_validation_pages_are_generated_with_the_support_pages():
    scope,results=inputs()
    for english in (False,True):
        suffix='.en' if english else ''
        assert (ROOT/('docs/validation'+suffix+'.md')).read_text()==support_matrix.render_validation(scope,results,english)



def test_single_unsupported_representative_is_not_whole_task_unsupported():
    case = dict(backends=dict.fromkeys(report.DEVICES, 'unverified'), limitations='One model fails')
    case['backends']['cpu'] = 'unsupported'
    assert report.status([case], 'cpu', {}) == 'unverified'
