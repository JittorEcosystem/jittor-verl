"""Locate compat without importing Jittor or searching sibling checkouts."""
import os
from pathlib import Path
from importlib import metadata
ROOT = Path(__file__).resolve().parents[1]
def compat_source():
    explicit = os.environ.get("JITTOR_COMPAT_SOURCE")
    if explicit:
        path = Path(explicit).expanduser().resolve()
    else:
        path = Path(metadata.distribution("jittor-compat").locate_file("jittor/compat")).resolve()
    for name in ("module_patcher.py", "transaction.py"):
        if not (path / name).is_file():
            raise RuntimeError("Install jittor-compat or set JITTOR_COMPAT_SOURCE to its package directory")
    return path
def oracle_bootstrap():
    explicit = os.environ.get("JITTOR_VERL_ORACLE_BOOTSTRAP")
    return Path(explicit).expanduser().resolve() if explicit else ROOT / "tests/fixtures/oracle_sitecustomize.py"
