"""Offline re-audits require the original candidate's complete actual receipts."""
import ast
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from _framework_receipts import framework_receipts
from protocol_runtime import framework_source_pin, validate_framework_identity

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('fault', ['missing', 'empty', 'pin', 'captured-file', 'payload', 'record'])
def test_offline_audit_rejects_missing_or_changed_framework_receipts(tmp_path, fault):
    value = framework_receipts(tmp_path / 'candidate-site', 'a' * 40)
    validate_framework_identity(value, 'a' * 40)
    changed = copy.deepcopy(value)
    if fault == 'missing':
        changed.pop('jittor-compat')
    elif fault == 'empty':
        changed['jittor']['files_sha256'] = {}
    elif fault == 'pin':
        changed['jittor']['commit'] = 'b' * 40
    elif fault == 'captured-file':
        changed['jittor']['files_sha256']['jittor/__init__.py'] = 'b' * 64
    elif fault == 'payload':
        Path(changed['jittor']['module_file']).write_text('tampered runtime')
    else:
        (Path(changed['jittor']['metadata_directory']) / 'RECORD').write_text('')
    with pytest.raises(ValueError, match='framework'):
        validate_framework_identity(changed, 'a' * 40)


def test_pin_is_read_from_the_measured_commit():
    baseline = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    expected = json.loads(subprocess.check_output(
        ['git', '-C', str(ROOT), 'show', baseline + ':support/training-protocol.json'], text=True))
    assert framework_source_pin(ROOT, baseline) == expected['framework_source_commit']


def test_collector_reaches_input_validation_with_complete_cli(tmp_path):
    name = 'collect_swift_scorecard.py' if (ROOT / 'tools/training/collect_swift_scorecard.py').exists() else 'collect_verl_scorecard.py'
    command = [sys.executable, str(ROOT / 'tools/training' / name),
               '--root', str(ROOT), '--upstream', str(tmp_path / 'missing-upstream'),
               '--wheel', str(tmp_path / 'missing.whl'), '--run', 'cpu=' + str(tmp_path / 'evidence'),
               '--platform', 'cpu=' + str(tmp_path / 'platform.json'), '--baseline', 'a' * 40,
               '--report', 'docs/testing.md', '--command', 'host-input-rejection',
               '--output', str(tmp_path / 'result.json')]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'missing-upstream' in result.stderr
    assert 'CalledProcessError' in result.stderr
    assert 'ModuleNotFoundError' not in result.stderr
    assert not (tmp_path / 'result.json').exists()


def test_report_gate_nodeid_names_an_existing_test():
    scripts = [ROOT / 'tools/training' / name for name in
               ('collect_swift_scorecard.py', 'collect_verl_scorecard.py')]
    for path in scripts:
        if not path.exists():
            continue
        targets = [node.value.split('::')[0] for node in ast.walk(ast.parse(path.read_text()))
                   if isinstance(node, ast.Constant) and isinstance(node.value, str)
                   and node.value.startswith('tests/test_ecosystem_')]
        assert targets and all((ROOT / target).is_file() for target in targets)
