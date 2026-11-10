"""Check support metadata; use --proof-root to verify archived example files."""
import argparse
import hashlib
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def verify_archived_proofs(results, proof_root, run_ids=None):
    """Verify actual archive bytes, not the publisher's reviewed boolean.

    Matching hashes establish archive integrity, not numerical correctness.
    Raw contents still require review against the declared acceptance scope.
    """
    root = Path(proof_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('Proof root must be a directory')
    runs = results['runtime_runs']
    selected = list(run_ids) if run_ids else [key for key, run in runs.items() if run.get('kind') == 'official-example']
    checked = 0
    for run_id in selected:
        if run_id not in runs or runs[run_id].get('kind') != 'official-example':
            raise ValueError('Unknown official-example run: ' + run_id)
        proofs = runs[run_id].get('proofs', [])
        if not proofs:
            raise ValueError('Missing archived proofs: ' + run_id)
        for proof in proofs:
            reference = Path(proof['reference'])
            if reference.is_absolute() or '..' in reference.parts:
                raise ValueError('Proof reference escapes archive root')
            path = (root / reference).resolve(strict=True)
            if root not in path.parents or not path.is_file():
                raise ValueError('Proof must be a file inside archive root')
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != proof['sha256']:
                raise ValueError('Archived proof SHA256 differs: ' + str(reference))
            if not isinstance(json.loads(content), dict):
                raise ValueError('Archived proof must be a JSON object: ' + str(reference))
            checked += 1
    return checked

def runtime_inventory(root, package):
    inventory = {}
    for path in sorted((root/package).rglob('*')):
        if path.is_symlink():
            raise ValueError('Runtime inventory differs: symlink is not allowed')
        if not path.is_file():
            continue
        if path.parent.name == '__pycache__' and path.suffix == '.pyc':
            source = path.parent.parent / (path.name.split('.')[0] + '.py')
            if source.is_file():
                continue
        inventory[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return inventory

def validate(root=ROOT):
    scope = json.loads((root / 'support/scope.json').read_text())
    result = json.loads((root / 'support/results.json').read_text())
    from support_matrix import validate as validate_runtime
    validate_runtime(scope, result, json.loads((root/'compatibility.json').read_text()))
    package = json.loads((root/'compatibility.json').read_text())['package'].replace('-', '_')
    if runtime_inventory(root, package) != result['runtime_source_sha256']:
        raise ValueError('Runtime inventory differs: changed, added or missing files')
    ids = [case['id'] for case in scope['cases'] + scope.get('upstream_features', [])]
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proof-root', type=Path, help='External directory containing original proof JSON files')
    parser.add_argument('--run-id', action='append', help='Limit archive verification to a recorded official-example run')
    args = parser.parse_args()
    if args.run_id and args.proof_root is None:
        parser.error('--run-id requires --proof-root')
    print('Validated metadata and source identity for %d support cases' % validate())
    if args.proof_root is not None:
        results = json.loads((ROOT/'support/results.json').read_text())
        print('Verified %d archived proof files against recorded hashes' % verify_archived_proofs(results, args.proof_root, args.run_id))
    else:
        print('Raw example archives NOT checked; use --proof-root. This check does not rerun training.')
if __name__ == '__main__':
    main()
