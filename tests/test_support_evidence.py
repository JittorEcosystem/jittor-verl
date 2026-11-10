"""Synthetic schema fixtures exercise rejection, not device support claims."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import support_matrix


@pytest.mark.parametrize('mutation', ['none', 'missing', 'changed', 'escape', 'unknown', 'not-object'])
def test_archive_verification_reads_actual_files(tmp_path, mutation):
    from check_support import verify_archived_proofs
    archive = tmp_path/'archive'
    archive.mkdir()
    content = b'{"fixture": true}'
    proof = archive/'proof.json'
    proof.write_bytes(content)
    record = {'reference': 'proof.json', 'sha256': hashlib.sha256(content).hexdigest()}
    results = {'runtime_runs': {'fixture': {'kind': 'official-example', 'proofs': [record]}}}
    selected = ['fixture']
    if mutation == 'missing':
        proof.unlink()
    elif mutation == 'changed':
        proof.write_bytes(b'{"fixture": false}')
    elif mutation == 'escape':
        outside = tmp_path/'outside.json'
        outside.write_bytes(content)
        proof.unlink()
        proof.symlink_to(outside)
    elif mutation == 'unknown':
        selected = ['unknown']
    elif mutation == 'not-object':
        proof.write_bytes(b'[]')
        record['sha256'] = hashlib.sha256(b'[]').hexdigest()
    if mutation == 'none':
        assert verify_archived_proofs(results, archive, selected) == 1
    else:
        with pytest.raises((ValueError, FileNotFoundError)):
            verify_archived_proofs(results, archive, selected)

def fixture():
    compatibility=json.loads((ROOT/'compatibility.json').read_text())
    node='test_example.py::test_numeric'
    reports=[{'nodeid':node,'when':phase,'outcome':'passed'} for phase in ('setup','call','teardown')]
    run={'kind':'official-tests','backend':'jittor','device':'cpu','platform_family':'cpu','hardware':'fixture hardware',
         'probe_device':'cpu','fallback_before':0,'fallback_after':0,'upstream_commit':compatibility['upstream_commit'],
         'library_version':compatibility['upstream_versions'][0], 'framework_source_commit':compatibility['framework_source_commit'],
         'runtime_source_sha256':{'fixture.py':'fixture digest'},'compat_source_commit':compatibility['framework_source_commit'],'jittor_version':compatibility['framework_version'],'compat_version':compatibility['compat_version'],'integration_version':compatibility['version'],
         'collected':[node],'reports':reports,'collection_errors':[],'exit_code':0,
         'oracle_run_id':'oracle','comparison':{'kind':'official_assertions','reviewed_nodes':[node],'description':'Synthetic schema fixture only','atol':1e-5,'rtol':1e-5}}
    oracle=copy.deepcopy(run);oracle.update(backend='torch',torch_version='fixture',torch_file='fixture/torch')
    results={'runtime_source_sha256':{'fixture.py':'fixture digest'},'runtime_runs':{'candidate':run,'oracle':oracle}}
    case={'id':'fixture','test_nodes':[node],'runtime_evidence':{'cpu':'candidate'},'backends':dict.fromkeys(support_matrix.BACKENDS,'unverified')}
    case['backends']['cpu']='supported'
    return {'cases':[case]},results,compatibility

def test_complete_evidence_schema_accepts_fixture():
    scope,results,compatibility=fixture()
    support_matrix.validate(scope,results,compatibility)

@pytest.mark.parametrize('mutation',['missing','chip','fallback','version','source','skip','xfail','setup','oracle','oracle_chip','oracle_skip','review','hardware','node','compat_source'])
def test_incomplete_evidence_rejected(mutation):
    scope,results,compatibility=fixture();run=results['runtime_runs']['candidate'];oracle=results['runtime_runs']['oracle']
    if mutation=='missing':results['runtime_runs'].pop('candidate')
    elif mutation=='chip':run['platform_family']='cuda'
    elif mutation=='fallback':run['fallback_after']=1
    elif mutation=='version':run['library_version']='wrong'
    elif mutation=='source':run['framework_source_commit']='wrong'
    elif mutation=='skip':run['reports'][1]['outcome']='skipped'
    elif mutation=='xfail':run['reports'][1]['wasxfail']='known'
    elif mutation=='setup':run['reports'][0]['outcome']='failed'
    elif mutation=='oracle':results['runtime_runs'].pop('oracle')
    elif mutation=='oracle_chip':oracle['platform_family']='cuda'
    elif mutation=='oracle_skip':oracle['reports'][1]['outcome']='skipped'
    elif mutation=='review':run['comparison']['reviewed_nodes']=[]
    elif mutation=='hardware':run['hardware']=''
    elif mutation=='compat_source':run['compat_source_commit']='wrong'
    else:scope['cases'][0]['test_nodes'].append('not_collected')
    with pytest.raises(ValueError):support_matrix.validate(scope,results,compatibility)

def test_generated_matrix_is_current():
    scope=json.loads((ROOT/'support/scope.json').read_text());results=json.loads((ROOT/'support/results.json').read_text())
    for english in (False,True):
        path=ROOT/'docs'/('support.en.md' if english else 'support.md')
        assert path.read_text()==support_matrix.render(scope,results,english)


@pytest.mark.parametrize('field', ['atol','rtol'])
@pytest.mark.parametrize('value', [float('nan'),float('inf'),float('-inf'),True,False,-1,'0',None])
def test_invalid_numerical_tolerance_rejected(field,value):
    scope,results,compatibility=fixture()
    results['runtime_runs']['candidate']['comparison'][field]=value
    with pytest.raises(ValueError):support_matrix.validate(scope,results,compatibility)
