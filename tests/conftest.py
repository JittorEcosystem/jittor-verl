"""Local collection policy: hardware tests never initialize on a host run."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
def pytest_addoption(parser):
    parser.addoption("--runtime", action="store_true", help="Include explicit runtime/device tests")
def pytest_ignore_collect(collection_path, config):
    return collection_path.name == "test_jagged_rebuild_cuda.py" and not config.getoption("--runtime")
