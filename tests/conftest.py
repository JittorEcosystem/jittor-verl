import os
"""Local collection policy: hardware tests never initialize on a host run."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
def pytest_addoption(parser):
    parser.addoption("--runtime", action="store_true", help="Include explicit runtime/device tests")
def pytest_ignore_collect(collection_path, config):
    if collection_path.name == 'test_ecosystem_verl_training.py':
        return os.environ.get('JITTOR_TRAINING_PROTOCOL') != '1'
    return collection_path.name == "test_jagged_rebuild_cuda.py" and not config.getoption("--runtime")

# Numerical acceptance is an explicit separate command; host tests never import frameworks.
collect_ignore = ['test_ecosystem_verl_training.py'] if os.environ.get('JITTOR_TRAINING_PROTOCOL') != '1' else []
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/training'))
