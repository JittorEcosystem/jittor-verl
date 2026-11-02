"""Verify immutable upstream inputs and regenerate a discovery catalog (no imports)."""
import argparse
import ast
import hashlib
import json
import re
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

def runnable_script(path):
    """Recognize an execution entry, without importing optional dependencies."""
    source = path.read_text()
    if path.suffix == '.sh':
        direct = re.search(r'(?m)^\s*(?:exec\s+)?(?:python[0-9.]*|torchrun|accelerate|bash|sh)\s+', source)
        launcher = (re.search(r'(?m)^LAUNCH=\((?:python[0-9.]*|uv run)\b', source)
                    and re.search(r'(?m)^\s*(?:[A-Z_][A-Z0-9_]*=\S+\s+)*"\$\{LAUNCH\[@\]\}"\s+', source))
        return bool(direct or launcher)
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            values = [node.test.left, *node.test.comparators]
            if (len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq)
                    and any(isinstance(v, ast.Name) and v.id == '__name__' for v in values)
                    and any(isinstance(v, ast.Constant) and v.value == '__main__' for v in values)):
                return True
        # Sphinx-gallery tutorials execute at module level; definitions/imports
        # alone (and empty/comment-only relocation stubs) are not examples.
        if 'sphinx_tuto' in path.parts and isinstance(node, (ast.Expr, ast.Assign, ast.AnnAssign, ast.For, ast.With)):
            if any(isinstance(child, ast.Call) for child in ast.walk(node)):
                return True
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            function = node.value.func
            if isinstance(function, ast.Name) and function.id == 'main':
                return True
            if isinstance(function, ast.Attribute) and function.attr in ('train', 'fit'):
                return True
    return False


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
    result['runnable_examples'] = [p for p in result['tutorials_examples']
                                   if p.endswith(('.py', '.sh')) and (root/p).is_file()
                                   and runnable_script(root/p)]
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
