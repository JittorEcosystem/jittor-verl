"""Keep current tests first and acceptance distinct from observed support."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from support_matrix import render
from acceptance_text import current_tests


def test_acceptance_order_and_depth():
    scope = json.loads((ROOT/'support/scope.json').read_text())
    results = json.loads((ROOT/'support/results.json').read_text())
    for english in (False, True):
        text = render(scope, results, english)
        headings = ('Unit tests and current acceptance', 'Acceptance criteria', 'Official capability inventory') if english else ('单测与当前验收', '验收标准', '官方能力范围')
        assert text.index('## '+headings[0]) < text.index('## '+headings[1]) < text.index('## '+headings[2])
        for token in ('L1', 'L2', 'L3', 'L4', 'atol/rtol', 'NaN/Inf', 'fallback', 'checkpoint'):
            assert token in text
        assert ('not automatically L2 or L3' if english else '不自动授予 L2/L3') in text


def test_execution_summary_excludes_skip_and_oracle():
    run = dict(backend='jittor', kind='official-tests', exit_code=0, collected=['test_a'],
               reports=[dict(nodeid='test_a', when=w, outcome='passed') for w in ('setup','call','teardown')])
    result = {'runtime_runs': {'a':run, 'oracle':dict(run, backend='torch')}}
    assert 'runs: 1; fully passed node/hardware combinations: 1' in '\n'.join(current_tests(result, True))
    run['reports'][1]['wasxfail'] = True
    assert 'combinations: 0' in '\n'.join(current_tests(result, True))
