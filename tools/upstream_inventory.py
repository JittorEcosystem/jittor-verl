"""Verify immutable upstream inputs and regenerate a discovery catalog (no imports)."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / 'upstream/snapshot'
LIBRARY = json.loads((ROOT / 'compatibility.json').read_text())['package'].removeprefix('jittor-')

def inventory(root):
    result = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('Symlinks are not allowed: ' + str(path))
        if path.is_file():
            result[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result

def check(root=SNAPSHOT, lock=None):
    lock = lock or json.loads((ROOT / 'upstream/lock.json').read_text())
    actual = inventory(root)
    if not lock.get('files_sha256') or actual != lock['files_sha256']:
        raise ValueError('Upstream snapshot differs: changed, missing or unexpected files')
    return lock

def catalog(root=SNAPSHOT):
    lock = check(root)
    paths = json.loads((root / 'source-tree.json').read_text())
    lib = LIBRARY
    result = {'schema_version': 1, 'commit': lock['commit'],
              'interpretation': 'Discovery inventory, not accepted features or a support-rate denominator.',
              'official_test_files': [p for p in paths if p.startswith(lock['test_directory'] + '/') and Path(p).name.startswith('test') and p.endswith('.py')],
              'api_modules': [p for p in paths if p.startswith(lib + '/') and p.endswith('.py')],
              'tutorials_examples': [p for p in paths if p.startswith(('examples/', 'tutorials/', 'gallery/')) and p.endswith(('.py', '.sh', '.md', '.rst', '.ipynb'))]}
    if lib == 'verl':
        tree = ast.parse((root / 'catalog/core_algos.py').read_text())
        result['algorithm_registrations'] = [
            {'function': node.name, 'registration': ast.unparse(dec)}
            for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            for dec in node.decorator_list if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name)
            and dec.func.id in ('register_adv_est', 'register_policy_loss')]
        result['hydra_configs'] = [p for p in paths if p.startswith('verl/trainer/config/') and p.endswith('.yaml')]
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-catalog', action='store_true')
    args = parser.parse_args()
    check()
    expected = catalog()
    output = ROOT / 'support/upstream-catalog.json'
    if args.write_catalog:
        output.write_text(json.dumps(expected, indent=2) + '\n')
    elif not output.is_file() or json.loads(output.read_text()) != expected:
        raise ValueError('Stale catalog: run --write-catalog after reviewing the upstream lock')
    print('Upstream hashes and discovery catalog verified')
if __name__ == '__main__':
    main()
