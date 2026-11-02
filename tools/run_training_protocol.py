"""Run the complete fixed training protocol with two independent interpreters.

No adapter source or main-repository checkout is required. See docs/testing.md.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]

LIBRARY = 'verl'
UPSTREAM_ENV = 'JITTOR_VERL_UPSTREAM'
WHEEL_ENV = 'JITTOR_VERL_WHEEL'
OUTPUT_ENV = 'JITTOR_VERL_EVIDENCE_DIR'
ENABLE_ENV = 'JITTOR_ECOSYSTEM_VERL_TRAINING'
TEST = 'tests/test_ecosystem_verl_training.py'

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oracle-python', type=Path, required=True)
    parser.add_argument('--candidate-python', type=Path, required=True)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--wheel', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    for path in (args.oracle_python,args.candidate_python,args.wheel):
        if not path.is_file():parser.error('Missing interpreter/wheel: '+str(path))
    if args.oracle_python.absolute() == args.candidate_python.absolute():
        parser.error('Oracle and candidate must be independent interpreters')
    sys.path.insert(0,str(ROOT/'tools/training'))
    from registry_inventory import inventory
    inventory(LIBRARY,args.upstream)
    output=args.output.resolve()
    if output.exists() or output==ROOT or ROOT in output.parents:
        parser.error('Output must be a new external directory')
    env=os.environ.copy()
    env.update(REAL_TORCH_PYTHON=str(args.oracle_python.absolute()),
        JITTOR_CANDIDATE_PYTHON=str(args.candidate_python.absolute()),
        JITTOR_TEST_DEVICES=args.device,JITTOR_TRAINING_PROTOCOL='1',
        PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    env[UPSTREAM_ENV]=str(args.upstream.resolve());env[WHEEL_ENV]=str(args.wheel.resolve())
    env[OUTPUT_ENV]=str(output);env[ENABLE_ENV]='1'
    state=output.with_name(output.name+'.state')
    if state.exists():parser.error('Worker state directory already exists')
    env['JITTOR_PROTOCOL_STATE_ROOT']=str(state)
    if args.device=='cpu':env.update(CUDA_VISIBLE_DEVICES='',nvcc_path='',use_cuda='0')
    for name in ('PYTHONPATH','PYTEST_ADDOPTS','PYTEST_PLUGINS','JITTOR_TORCH_SHIM'):
        env.pop(name,None)
    identities=[]
    for interpreter in (args.oracle_python,args.candidate_python):
        output_json=subprocess.check_output([str(interpreter.absolute()),'-c',
            'import json,sys; print(json.dumps(dict(prefix=sys.prefix,executable=sys.executable)))'],env=env,text=True)
        identities.append(json.loads(output_json))
    if identities[0]['prefix']==identities[1]['prefix']:
        parser.error('Oracle and candidate must have independent environment prefixes')
    return subprocess.run([sys.executable,'-m','pytest','-q','-ra',TEST],cwd=ROOT,env=env).returncode

if __name__=='__main__':raise SystemExit(main())
