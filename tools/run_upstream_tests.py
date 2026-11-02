"""Run selected unchanged official tests with explicit backend/device evidence."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from upstream_inventory import ROOT, SNAPSHOT, LIBRARY, check

def selection(suite, node):
    suites = json.loads((ROOT / 'support/upstream-suites.json').read_text())['suites']
    nodes = suites[suite]['nodes'] if suite else node
    if not nodes:
        raise ValueError('Choose --suite or at least one --node')
    prefix = check()['test_directory'] + '/'
    for value in nodes:
        file = value.split('::')[0]
        if not file.startswith(prefix) or '..' in Path(file).parts or not (SNAPSHOT / file).is_file():
            raise ValueError('Only contained official test nodes are accepted: ' + value)
    return nodes

def has_real_pass(reports):
    return any(r["when"] == "call" and r["outcome"] == "passed" and not r.get("wasxfail") for r in reports)

def execute(backend, device, evidence, nodes):
    from runtime_context import runtime
    record = {'kind': 'official-tests', 'exit_code': 1, 'collected': [], 'reports': [], 'collection_errors': []}
    lock = check()
    record['upstream_commit'] = lock['commit']
    class Evidence:
        def pytest_collection_finish(self, session):
            record['collected'] = [item.nodeid for item in session.items]
        def pytest_collectreport(self, report):
            if report.failed:
                record['collection_errors'].append({'nodeid': report.nodeid, 'error': str(report.longrepr)})
        def pytest_runtest_logreport(self, report):
            record['reports'].append({'nodeid': report.nodeid, 'when': report.when,
                'outcome': report.outcome, 'wasxfail': getattr(report, 'wasxfail', None),
                'detail': str(report.longrepr) if report.longrepr else None})
    try:
        with runtime(backend, device, LIBRARY, lock['version']) as (_, _, identity):
            record.update(identity)
            import pytest
            status = int(pytest.main(['-c', str(ROOT / 'upstream/runner.ini'), '--confcutdir', str(SNAPSHOT),
                                     '-p', 'no:cacheprovider', '-q', '-ra'] + nodes, plugins=[Evidence()]))
            if not record['collected'] or not has_real_pass(record['reports']):
                status = status or 5
        record.update(identity)
        record['exit_code'] = status
        return status
    finally:
        error = sys.exc_info()[1]
        if error:
            record.update(error=str(error), error_type=type(error).__name__, exit_code=1)
        path = Path(evidence)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as f:
            json.dump(record, f, indent=2)
            f.write('\n')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['jittor', 'torch'], required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--suite', choices=list(json.loads((ROOT / 'support/upstream-suites.json').read_text())['suites']))
    group.add_argument('--node', action='append', help='Official relative file or pytest node id; repeatable')
    p.add_argument('--output', type=Path, required=True, help='New external evidence JSON; never overwritten')
    args = p.parse_args()
    nodes = selection(args.suite, args.node)
    if args.output.exists() or ROOT == args.output.resolve() or ROOT in args.output.resolve().parents:
        p.error('Output must be a new file outside the repository')
    if args.suite:
        suite = json.loads((ROOT / 'support/upstream-suites.json').read_text())['suites'][args.suite]
        if args.device != suite['device']:
            p.error('Selected suite requires its declared device; use explicit --node for another reviewed placement')
    env = os.environ.copy()
    for key in ('PYTEST_ADDOPTS', 'PYTEST_PLUGINS'):
        env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [env.get('PYTHONPATH'), str(ROOT / 'tools'), str(SNAPSHOT), str(SNAPSHOT / check()['test_directory'])]))
    worker = 'from run_upstream_tests import execute; import sys; raise SystemExit(execute(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4:]))'
    return subprocess.run([sys.executable, '-u', '-c', worker, args.backend, args.device, str(args.output.resolve())] + nodes,
                          env=env, cwd=SNAPSHOT, check=False).returncode
if __name__ == '__main__':
    raise SystemExit(main())
