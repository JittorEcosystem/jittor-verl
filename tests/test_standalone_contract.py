"""Installation boundary and fail-closed source-location contracts."""
from pathlib import Path
from importlib import metadata
import importlib
import subprocess
import sys
import pytest
from _paths import compat_source
from relocatable_contract import audit_adapter, check_source
ROOT = Path(__file__).resolve().parents[1]
def test_runtime_public_boundary():
    audit_adapter(ROOT / "jittor_verl")
@pytest.mark.parametrize("source", ["import jittor.private", "import jittor as jt; jt.flags = 1", "from jittor.compat.torch import _internal", "import torch; getattr(torch, '_C')"])
def test_boundary_rejects_private_or_mutating_code(source):
    with pytest.raises(AssertionError): check_source(source)
def test_registration_import_does_not_load_framework_or_upstream():
    code = "import sys; import jittor_verl; assert callable(jittor_verl.register); assert not {'jittor', 'torch', 'verl'} & set(sys.modules)"
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
def test_explicit_compat_path_is_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("JITTOR_COMPAT_SOURCE", str(tmp_path))
    with pytest.raises(RuntimeError): compat_source()
