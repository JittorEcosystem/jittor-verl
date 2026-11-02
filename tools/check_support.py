"""Validate the unique support scope against real host evidence and source identity."""
import argparse
import hashlib
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def validate(root=ROOT):
    scope = json.loads((root / 'support/scope.json').read_text())
    result = json.loads((root / 'support/results.json').read_text())
    from support_matrix import validate as validate_runtime
    validate_runtime(scope, result, json.loads((root/'compatibility.json').read_text()))
    ids = [case['id'] for case in scope['cases']]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate case ids')
    for case in scope['cases']:
        if set(case['backends']) != {'cpu', 'cuda', 'rocm', 'ascend'}:
            raise ValueError('All four device families must be explicit')
        if case['evidence'] != 'results.json' or not case['tests']:
            raise ValueError('Missing local evidence/tests')
        for path in case['tests']:
            if '..' in Path(path).parts or not path.startswith('tests/') or not (root/path).is_file():
                raise ValueError('Invalid local test path')
    if result['device_execution'] is not False or result['passed'] <= 0:
        raise ValueError('Expected non-device host evidence')
    for group in ('runtime_source_sha256', 'test_fixture_sha256', 'workflow_tool_sha256'):
        for path, digest in result[group].items():
            if hashlib.sha256((root/path).read_bytes()).hexdigest() != digest:
                raise ValueError('Evidence source differs: '+path)
    return len(ids)

def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print('Validated %d support cases; all device acceptance remains unverified' % validate())
if __name__ == '__main__':
    main()
