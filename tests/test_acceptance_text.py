"""Keep current tests first and acceptance distinct from observed support."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from support_matrix import render
from acceptance_text import current_tests


def test_acceptance_rules_live_in_testing_not_the_support_table():
    scope = json.loads((ROOT/'support/scope.json').read_text())
    results = json.loads((ROOT/'support/results.json').read_text())
    for english in (False, True):
        text = render(scope, results, english)
        suffix = '.en' if english else ''
        rules = (ROOT/('docs/testing'+suffix+'.md')).read_text()
        assert '#acceptance-criteria' in text
        assert 'atol/rtol' not in text and '## ' not in text
        for token in ('L1', 'L2', 'L3', 'L4', 'atol/rtol', 'NaN/Inf', 'fallback', 'checkpoint'):
            assert token in rules
        assert ('Independent native PyTorch environment' if english else '独立原生 PyTorch 环境') in rules


def test_execution_summary_excludes_skip_and_oracle():
    run = dict(backend='jittor', kind='official-tests', exit_code=0, collected=['test_a'],
               reports=[dict(nodeid='test_a', when=w, outcome='passed') for w in ('setup','call','teardown')])
    result = {'runtime_runs': {'a':run, 'oracle':dict(run, backend='torch')}}
    assert 'runs: 1; fully passed node/hardware combinations: 1' in '\n'.join(current_tests(result, True))
    run['reports'][1]['wasxfail'] = True
    assert 'combinations: 0' in '\n'.join(current_tests(result, True))
