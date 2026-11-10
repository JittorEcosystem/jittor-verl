"""Host-only migration guards. Fixtures grant no numerical support."""
import base64
from contextlib import contextmanager, ExitStack
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_candidate_runner_enters_and_restores_zero_fallback_policy(monkeypatch, tmp_path):
    runner = load('candidate_runner_policy', ROOT/'tools/training/_ecosystem_runner.py')
    transitions = []

    @contextmanager
    def scope(**settings):
        assert settings == {'backend_fallback': 'error'}
        transitions.append('enter')
        try:
            yield
        finally:
            transitions.append('exit')

    class BuilderReached(Exception):
        pass

    def builder(torch):
        assert transitions == ['enter']
        raise BuilderReached

    monkeypatch.setitem(sys.modules, 'jittor', SimpleNamespace(
        runtime=SimpleNamespace(scope=scope),
        core=SimpleNamespace(backend_fallback_count=lambda: 0)))
    monkeypatch.setattr(runner, '_import_torch', lambda backend: SimpleNamespace(manual_seed=lambda seed: None))
    monkeypatch.setattr(runner, '_select_device', lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, '_configure_tf32', lambda *args: None)
    monkeypatch.setattr(runner, '_runtime_conditions', lambda *args: {})
    monkeypatch.setitem(runner._ecosystem_cases.CASES, 'policy-fixture', (builder, []))
    monkeypatch.setattr(sys, 'argv', ['runner', 'policy-fixture', str(tmp_path/'output.npz'), '--runtime', 'jittor'])
    with ExitStack() as stack, pytest.raises(BuilderReached):
        runner._run(stack)
    assert transitions == ['enter', 'exit']


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_launcher_preserves_distinct_venv_symlink_paths(tmp_path, monkeypatch):
    launcher = load('training_launcher', ROOT/'tools/run_training_protocol.py')
    import registry_inventory
    monkeypatch.setattr(registry_inventory, 'inventory', lambda *args: {})
    interpreters=[]
    for side in ('oracle','candidate'):
        path=tmp_path/side/'bin/python';path.parent.mkdir(parents=True);path.symlink_to(sys.executable)
        interpreters.append(path)
    wheel=tmp_path/'library.whl';wheel.touch()
    inspected=[];launched=[]
    def identity(command, **kwargs):
        inspected.append(command[0])
        return json.dumps({'prefix':str(Path(command[0]).parents[1]),'executable':command[0]})
    monkeypatch.setattr(launcher.subprocess,'check_output',identity)
    monkeypatch.setattr(launcher.subprocess,'run',lambda command,**kwargs: launched.append(kwargs['env']) or SimpleNamespace(returncode=0))
    assert launcher.main(['--oracle-python',str(interpreters[0]),'--candidate-python',str(interpreters[1]),
        '--upstream',str(tmp_path),'--wheel',str(wheel),'--output',str(tmp_path/'evidence')])==0
    assert inspected==[str(p) for p in interpreters]
    assert launched[0]['REAL_TORCH_PYTHON']==str(interpreters[0])
    assert launched[0]['JITTOR_CANDIDATE_PYTHON']==str(interpreters[1])


@pytest.mark.parametrize('failure',['commit','origin','payload','missing-receipt'])
def test_framework_receipts_reject_changed_identity_and_payload(tmp_path,monkeypatch,failure):
    import protocol_runtime as runtime
    path=tmp_path/'jittor/__init__.py';path.parent.mkdir();path.write_bytes(b'fixture')
    class Entry(str):
        hash=SimpleNamespace(mode='sha256',value=base64.urlsafe_b64encode(hashlib.sha256(b'fixture').digest()).rstrip(b'=').decode())
    entry=Entry('jittor/__init__.py')
    receipt=tmp_path/'fixture.dist-info'
    receipt.mkdir();(receipt/'RECORD').write_text('host fixture receipt')
    dist=SimpleNamespace(_path=receipt,version='2.0.2',files=[entry],
        read_text=lambda name:json.dumps({'vcs_info':{'commit_id':'a'*40}}),
        locate_file=lambda name:tmp_path/name)
    monkeypatch.setattr(runtime.metadata,'distribution',lambda name:dist)
    assert runtime._distribution_identity('jittor',path,'a'*40)['files_sha256']
    module=path;pin='a'*40
    if failure=='commit':pin='b'*40
    elif failure=='origin':module=tmp_path/'shadow.py'
    elif failure=='payload':path.write_bytes(b'modified')
    else:dist.files=[]
    with pytest.raises(ValueError):runtime._distribution_identity('jittor',module,pin)


def test_every_entry_point_imports_without_frameworks(tmp_path):
    scripts=['tools/provision_training.py','tools/run_training_protocol.py']
    scripts += [str(path.relative_to(ROOT)) for path in (ROOT/'tools/training').glob('collect_*scorecard.py') if path.name!='collect_component_scorecard.py']
    for script in scripts:
        result=subprocess.run([sys.executable,str(ROOT/script),'--help'],cwd=tmp_path,capture_output=True,text=True)
        assert result.returncode==0,(script,result.stderr)
        assert 'usage:' in result.stdout


def test_provision_controller_can_compare_arrays_and_launches_independent_workers(tmp_path, monkeypatch):
    provision = load('training_provision', ROOT/'tools/provision_training.py')
    import registry_inventory
    monkeypatch.setattr(registry_inventory, 'inventory', lambda *args: {'host_fixture': True})
    monkeypatch.setattr(provision.subprocess, 'check_output', lambda *args, **kwargs: '')
    calls=[]
    class Commands:
        def __init__(self,state,env):self.state,self.env=state,env
        def run(self,*command,**kwargs):
            command=[str(v) for v in command];calls.append(command)
            if '--wheel-dir' in command:
                folder=Path(command[command.index('--wheel-dir')+1]);(folder/'upstream.whl').write_bytes(b'host-fixture')
            if 'download' in command:
                folder=Path(command[command.index('--dest')+1]);(folder/('torch-'+provision.TORCH+'-host.whl')).write_bytes(b'host-fixture')
            path=self.state/('command-%d.txt'%len(calls));path.write_text('host-fixture')
            return path
    monkeypatch.setattr(provision,'Commands',Commands)
    monkeypatch.setattr(provision,'checkout',lambda commands,path,*args:path.mkdir(parents=True))
    state=tmp_path/'state'
    assert provision.main(['--state-root',str(state),'--run'])==0
    controller_install=next(row for row in calls if row[0]==str(state/'controller/bin/python') and 'install' in row)
    assert 'pytest==7.4.4' in controller_install and 'numpy==1.26.4' in controller_install
    last=calls[-1]
    assert last[1]==str(ROOT/'tools/run_training_protocol.py')
    assert last[last.index('--candidate-python')+1]==str(state/'candidate/bin/python')
    assert last[last.index('--oracle-python')+1]==str(state/'oracle/bin/python')
    core_install=next(row for row in calls if any('git+https://github.com/Jittor/jittor.git@' in arg for arg in row))
    pin=json.loads((ROOT/'support/training-protocol.json').read_text())['framework_source_commit']
    assert core_install[-2:]==['git+https://github.com/Jittor/jittor.git@'+pin,
                               'git+https://github.com/Jittor/jittor.git@'+pin+'#subdirectory=compat']
