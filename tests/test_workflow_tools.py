"""Host-only negative controls for evidence and source tooling; no tensor imports."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import upstream_inventory as inventory
import runtime_context
import run_upstream_tests
import benchmark
import check_support

def test_upstream_snapshot_and_catalog():
    inventory.check()
    assert inventory.catalog() == json.loads((ROOT/'support/upstream-catalog.json').read_text())

@pytest.mark.parametrize('mutation', ['change', 'add', 'delete', 'symlink'])
def test_inventory_rejects_mutation(tmp_path, mutation):
    root = tmp_path/'snapshot'; root.mkdir(); file=root/'test.py';file.write_text('pass\n')
    lock={'files_sha256':inventory.inventory(root)}
    if mutation=='change': file.write_text('assert False\n')
    elif mutation=='add': (root/'new.py').write_text('pass\n')
    elif mutation=='delete': file.unlink()
    else: (root/'link').symlink_to(file)
    with pytest.raises(ValueError): inventory.check(root,lock)

def test_empty_inventory_is_not_valid(tmp_path):
    with pytest.raises(ValueError):inventory.check(tmp_path, {'files_sha256':{}})

@pytest.mark.parametrize('backend', ['jittor', 'torch'])
def test_reject_wrong_tensor_owner(backend):
    class Var: pass
    class Native(Var): pass
    foreign=type('Tensor', (), {'__module__':'torch'})
    tensor=foreign if backend=='jittor' else Native
    with pytest.raises(RuntimeError):
        runtime_context.verify_backend(SimpleNamespace(Tensor=tensor),backend,SimpleNamespace(Var=Var))

def test_oracle_rejects_foreign_tensor_without_jittor_loaded():
    with pytest.raises(RuntimeError):
        runtime_context.verify_backend(SimpleNamespace(Tensor=type('Tensor',(),{})), 'torch')

def test_device_probe_rejects_fallback():
    with pytest.raises(RuntimeError):
        runtime_context.verify_device(SimpleNamespace(device='cpu',item=lambda:2), 'cuda')

def test_device_probe_rejects_wrong_result():
    with pytest.raises(RuntimeError):
        runtime_context.verify_device(SimpleNamespace(device='cpu',item=lambda:0), 'cpu')

@pytest.mark.parametrize('node', ['../tests/test.py', '/tmp/test.py', 'test/../../test.py'])
def test_test_selection_rejects_escape(node):
    with pytest.raises(ValueError):run_upstream_tests.selection(None,[node])

def test_no_implicit_full_suite():
    with pytest.raises(ValueError):run_upstream_tests.selection(None,[])

@pytest.mark.parametrize('value', ['0', '-1'])
def test_benchmark_rejects_invalid_counts(value):
    with pytest.raises(argparse.ArgumentTypeError):benchmark.positive(value)

def test_benchmark_output_rejects_device_fallback():
    with pytest.raises(RuntimeError):benchmark.verify_output([SimpleNamespace(device='cpu')],'cuda')

def test_support_is_consistent():
    assert check_support.validate()>0

def test_host_cannot_promote_device(tmp_path):
    shutil.copytree(ROOT/'support',tmp_path/'support')
    shutil.copy2(ROOT/'compatibility.json', tmp_path/'compatibility.json')
    path=tmp_path/'support/scope.json';scope=json.loads(path.read_text())
    scope['cases'][0]['backends']['cuda']='supported';path.write_text(json.dumps(scope))
    with pytest.raises(ValueError,match='Host evidence'):check_support.validate(tmp_path)


@pytest.mark.parametrize('reports', [[], [{'when':'call','outcome':'skipped'}], [{'when':'call','outcome':'passed','wasxfail':'known issue'}], [{'when':'setup','outcome':'passed'}]])
def test_skip_xfail_or_setup_only_is_not_success(reports):
    assert not run_upstream_tests.has_real_pass(reports)

def test_real_call_pass_is_recognized():
    assert run_upstream_tests.has_real_pass([{'when':'call','outcome':'passed'}])

def test_relocated_checkout_tools(tmp_path):
    import subprocess
    import os
    checkout=tmp_path/'arbitrary-folder-name'
    checkout.mkdir()
    for folder in ('tools','upstream','support'):
        shutil.copytree(ROOT/folder,checkout/folder,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT/'compatibility.json',checkout/'compatibility.json')
    env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    result=subprocess.run([sys.executable,str(checkout/'tools/upstream_inventory.py')],env=env,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    result=subprocess.run([sys.executable,str(checkout/'tools/benchmark.py'),'--help'],env=env,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert ','.join(benchmark.TASKS) in result.stdout


@pytest.mark.parametrize('mutation', ['add','delete'])
def test_runtime_inventory_rejects_added_deleted_files(tmp_path,mutation):
    package=json.loads((ROOT/'compatibility.json').read_text())['package'].replace('-','_')
    for folder in ('support','tests','tools',package):
        shutil.copytree(ROOT/folder,tmp_path/folder,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT/'compatibility.json',tmp_path/'compatibility.json')
    if mutation=='add':
        (tmp_path/package/'unexpected_runtime.bin').write_bytes(b'untracked runtime')
    else:
        (tmp_path/package/'__init__.py').unlink()
    with pytest.raises(ValueError,match='Runtime inventory differs'):
        check_support.validate(tmp_path)
