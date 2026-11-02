"""Provision the fixed CPU numerical protocol into an external, fresh state root.

Retains exact resolved wheels, logs and installation receipts. No source-tree
or sibling-checkout dependency; the candidate installs the pinned core/compat.
"""
import argparse

import hashlib

import json

import os

from pathlib import Path

import shutil

import subprocess

import sys

import urllib.request

import zipfile

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def external(path):
    path = Path(path).expanduser().resolve()
    require(path != ROOT and ROOT not in path.parents,
            'State, caches, checkouts and environments must be outside the source checkout')
    return path

def environment(state):
    # Do not inherit an editable source, package overlay, shim or selected GPU.
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(('JITTOR_', 'JT_', 'VERL_')) or key in (
                'PYTHONPATH', 'PYTHONHOME', 'REAL_TORCH_SITE', 'REAL_TORCH_PYTHON',
                'cache_name', 'use_cuda', 'nvcc_path', 'backend_fallback', 'VIRTUAL_ENV',
                'PYTEST_ADDOPTS', 'PIP_INDEX_URL', 'PIP_EXTRA_INDEX_URL', 'PIP_FIND_LINKS',
                'PIP_CONFIG_FILE', 'PIP_TRUSTED_HOST'):
            env.pop(key)
    for name, folder in (('HOME', 'home'), ('TMPDIR', 'tmp'), ('XDG_CACHE_HOME', 'xdg'),
                         ('PIP_CACHE_DIR', 'pip-cache'), ('HF_HOME', 'huggingface'),
                         ('TORCH_HOME', 'torch-home'), ('JITTOR_HOME', 'unit-cache')):
        path = state / folder
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    env.update(PYTHONPATH='', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               JITTOR_TORCH_SHIM='0', CUDA_VISIBLE_DEVICES='', JT_BACKEND='cpu',
               JT_USE_CUDA='0', use_cuda='0', JT_BUILD_NVCC_PATH='', nvcc_path='',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', USE_TF='0', USE_FLAX='0',
               PIP_DISABLE_PIP_VERSION_CHECK='1', PIP_NO_INPUT='1',
               PIP_CONFIG_FILE=os.devnull,
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    return env

class Commands:
    def __init__(self, state, env):
        self.state, self.env = state, env
        history = state / 'commands.json'
        self.rows = json.loads(history.read_text()) if history.exists() else []

    def run(self, *command, cwd=ROOT):
        command = [str(value) for value in command]
        log = self.state / 'logs' / ('%03d.log' % len(self.rows))
        log.parent.mkdir(parents=True, exist_ok=True)
        row = {'argv': command, 'cwd': str(cwd), 'log': str(log.relative_to(self.state))}
        self.rows.append(row)
        print('Run', len(self.rows), command[:4], flush=True)
        with log.open('w') as stream:
            result = subprocess.run(command, cwd=cwd, env=self.env, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=7200)
        row['returncode'] = result.returncode
        (self.state / 'commands.json').write_text(json.dumps(self.rows, indent=2) + '\n')
        require(result.returncode == 0, 'Command failed; see ' + str(log))
        return log

def checkout(commands, directory, remote, sha, cache=None):
    require(len(sha) == 40, 'Full upstream commit required')
    if cache is not None:
        def cached_git(*args):
            return subprocess.check_output(['git', '-C', str(cache), *args], text=True).strip()
        cached_remote = cached_git('remote', 'get-url', 'origin')
        cached_remote = cached_remote.replace('git@github.com:', 'https://github.com/')
        require(cached_remote == remote and cached_git('rev-parse', 'HEAD') == sha
                and not cached_git('status', '--porcelain'),
                'Read-only Git cache must have the exact clean official source')
    if not directory.exists():
        commands.run('git', 'init', directory)
        commands.run('git', '-C', directory, 'remote', 'add', 'origin', remote)
        commands.run('git', '-C', directory, 'fetch', '--depth', '1', cache or 'origin', sha)
        commands.run('git', '-C', directory, 'checkout', '--detach', 'FETCH_HEAD')
    def git(*args):
        return subprocess.check_output(['git', '-C', str(directory), *args], text=True).strip()
    require(git('remote', 'get-url', 'origin') == remote and git('rev-parse', 'HEAD') == sha
            and not git('status', '--porcelain'), 'Upstream must be clean and exactly pinned')

def install_wheels(commands, candidate, oracle, wheels, requirements):
    all_wheels = sorted(Path(wheels).glob('*.whl'))
    torch_wheels = [path for path in all_wheels if path.name.startswith('torch-')]
    require(len(torch_wheels) == 1 and torch_wheels[0].name.startswith('torch-' + TORCH),
            'Exactly one pinned official CPU Torch wheel required')
    require('torch==' + TORCH in requirements, 'Pinned CPU Torch must remain an install root')
    # Real distribution metadata is required by downstream availability checks.
    # The candidate activates the official shim only at gate execution; the
    # oracle stays independent. Never synthesize Torch dist-info.
    for interpreter in (oracle, candidate):
        commands.run(interpreter, '-m', 'pip', 'install', '--no-index',
                     '--find-links', wheels, *requirements)

def stage_build_source(source, build):
    """Preserve tracked symlink bytes, including upstream documentation links."""
    if not build.exists():
        shutil.copytree(source, build, symlinks=True, ignore=shutil.ignore_patterns('.git'))
TORCH = '2.11.0+cpu'
DEPENDENCIES = ('numpy==2.2.6', 'transformers==5.5.3', 'ray[default]==2.54.1', 'tensordict==0.10.0', 'huggingface-hub==1.5.0', 'tokenizers==0.22.2', 'safetensors==0.8.0', 'peft==0.17.1', 'accelerate==1.10.1', 'datasets==3.6.0', 'pandas==2.2.3', 'pyarrow==19.0.1', 'astunparse==1.6.3', 'pillow==11.0.0', 'tqdm==4.67.1')
RUNTIME_SETUPTOOLS = 'setuptools==80.9.0'


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-root',type=Path,required=True)
    parser.add_argument('--python',default=sys.executable)
    parser.add_argument('--source-cache',type=Path,help='Optional exact clean upstream checkout')
    parser.add_argument('--wheel-cache',type=Path,help='Optional read-only wheelhouse')
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args(argv)
    require(sys.version_info[:2]==(3,11),'Provisioning requires Python 3.11')
    state=external(args.state_root)
    require(not state.exists(),'Use a new external state root')
    require(not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip(),
            'Formal protocol execution requires a clean integration source')
    state.mkdir(parents=True)
    lock=json.loads((ROOT/'support/training-protocol.json').read_text())
    env=environment(state);env['VERL_USE_EXTERNAL_PLUGINS']='none'
    commands=Commands(state,env)
    candidate,oracle,controller=(state/side/'bin/python' for side in ('candidate','oracle','controller'))
    for interpreter in (candidate,oracle,controller):commands.run(args.python,'-m','venv',interpreter.parents[1])
    cached=['--find-links',external(args.wheel_cache)] if args.wheel_cache else []
    for interpreter in (oracle,controller):
        commands.run(interpreter,'-m','pip','install',*cached,RUNTIME_SETUPTOOLS,'wheel==0.45.1','build==1.2.2.post1','pytest==7.4.4','numpy==1.26.4')
    source=state/'upstream'/lock['library']
    checkout(commands,source,lock['upstream_repository']+'.git',lock['upstream_commit'],args.source_cache)
    sys.path.insert(0,str(ROOT/'tools/training'))
    from registry_inventory import inventory
    proof=inventory(lock['library'],source)
    (state/'upstream-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
    build=state/'build-source';stage_build_source(source,build)
    wheels=state/'wheels';wheels.mkdir()
    commands.run(controller,'-m','pip','wheel','--no-deps','--no-build-isolation','--wheel-dir',wheels,build)
    built=list(wheels.glob('*.whl'));require(len(built)==1,'Expected exactly one upstream wheel')
    wheel=built[0]
    commands.run(oracle,'-m','pip','download','--index-url','https://download.pytorch.org/whl/cpu',
                 '--only-binary=:all:','--no-deps','--dest',wheels,*cached,'torch=='+TORCH)
    requirements=[wheel,'torch=='+TORCH,RUNTIME_SETUPTOOLS,'pytest==7.4.4','scipy==1.15.3','wheel==0.45.1',*DEPENDENCIES]
    commands.run(oracle,'-m','pip','wheel','--index-url','https://pypi.org/simple','--no-build-isolation',
                 '--wheel-dir',wheels,'--find-links',wheels,*cached,*requirements)
    install_wheels(commands,candidate,oracle,wheels,requirements)
    commit=lock['framework_source_commit']
    vcs='git+https://github.com/Jittor/jittor.git@'+commit
    commands.run(candidate,'-m','pip','install','--no-deps','--no-build-isolation',vcs,vcs+'#subdirectory=compat')
    for side,interpreter in (('candidate',candidate),('oracle',oracle),('controller',controller)):
        commands.run(interpreter,'-m','pip','check')
        log=commands.run(interpreter,'-m','pip','list','--format=freeze')
        (state/('resolved-lock-'+side+'.txt')).write_bytes(log.read_bytes())
    commands.run(oracle,'-c',"import torch; assert not hasattr(torch, '_torch_compat_install_context'); assert torch._C.__file__")
    manifest={'protocol':lock,'wheels':{p.name:digest(p) for p in wheels.glob('*.whl')},
              'integration_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'provisioner_sha256':digest(__file__)}
    (state/'provision.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if args.run:
        commands.run(controller,ROOT/'tools/run_training_protocol.py','--oracle-python',oracle,
                     '--candidate-python',candidate,'--upstream',source,'--wheel',wheel,
                     '--device','cpu','--output',state/'evidence')
    return 0

if __name__=='__main__':raise SystemExit(main())
