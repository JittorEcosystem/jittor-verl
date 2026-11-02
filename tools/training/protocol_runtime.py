"""Portable, fail-closed process and framework identity for fixed training protocols."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import base64
import importlib.metadata as metadata
import json
import os
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parents[2]
PYTHON = os.environ.get('JITTOR_CANDIDATE_PYTHON', sys.executable)
REAL_TORCH_PYTHON = os.environ.get('REAL_TORCH_PYTHON', '')

def _distribution_identity(name, module_file, pin, *, dist=None):
    dist = metadata.distribution(name) if dist is None else dist
    direct = json.loads(dist.read_text('direct_url.json') or '{}')
    commit = direct.get('vcs_info', {}).get('commit_id')
    if commit != pin:
        raise ValueError('Protocol requires a VCS installation at the pinned framework commit: ' + name)
    owned = 'jittor/__init__.py' if name == 'jittor' else 'jittor/compat/__init__.py'
    if Path(dist.locate_file(owned)).resolve() != Path(module_file).resolve():
        raise ValueError('Imported framework module is not owned by its distribution: ' + name)
    files = {}
    for entry in dist.files or ():
        if entry.hash is None:
            continue
        path = Path(dist.locate_file(entry))
        actual = base64.urlsafe_b64encode(hashlib.new(entry.hash.mode, path.read_bytes()).digest()).rstrip(b'=').decode()
        if actual != entry.hash.value:
            raise ValueError('Installed framework file differs from its wheel receipt: ' + str(entry))
        files[str(entry)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if owned not in files:
        raise ValueError('Missing complete installed framework receipt: ' + name)
    receipt = Path(dist._path) / 'RECORD'
    if not receipt.is_file():
        raise ValueError('Missing installed framework RECORD: ' + name)
    return dict(version=dist.version, commit=commit, files_sha256=files,
                module_file=str(Path(module_file).resolve()),
                metadata_directory=str(Path(dist._path).resolve()),
                record_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())

def framework_source_pin(root, baseline):
    payload = subprocess.check_output(
        ['git', '-C', str(root), 'show', baseline + ':support/training-protocol.json'], text=True)
    return json.loads(payload)['framework_source_commit']


def validate_framework_identity(value, pin):
    """Recheck the worker's actual installed receipts from the controller.

    The controller must retain access to the candidate environment. A claimed
    commit and a caller-supplied nonempty hash mapping are not installation proof.
    """
    if not isinstance(value, dict) or set(value) != {'jittor', 'jittor-compat'}:
        raise ValueError('Missing complete candidate framework identity')
    for name, captured in value.items():
        if not isinstance(captured, dict) or not captured.get('files_sha256'):
            raise ValueError('Missing complete candidate framework receipt: ' + name)
        directory = Path(captured.get('metadata_directory', ''))
        module = Path(captured.get('module_file', ''))
        if not directory.is_absolute() or not directory.is_dir() or not module.is_absolute():
            raise ValueError('Missing actual candidate framework installation: ' + name)
        dist = metadata.PathDistribution(directory)
        if (dist.metadata.get('Name') or '').lower().replace('_', '-') != name:
            raise ValueError('Candidate framework distribution name differs: ' + name)
        actual = _distribution_identity(name, module, pin, dist=dist)
        if captured != actual:
            raise ValueError('Captured framework identity differs from installed receipt: ' + name)


def framework_identity():
    import jittor as jt
    import jittor.compat as compat
    config = json.loads((ROOT / 'support/training-protocol.json').read_text())
    return {name: _distribution_identity(name, module.__file__, config['framework_source_commit'])
            for name, module in (('jittor', jt), ('jittor-compat', compat))}


def _run_command(python, case, command, result_marker='ECOSYSTEM_RESULT ', extra_env=None):
    env = os.environ.copy()
    for name in ('PYTHONPATH','JITTOR_TORCH_SHIM','JITTOR_TORCH_INDEPENDENT','JITTOR_ECOSYSTEM_PACKAGE_SITE'):
        env.pop(name, None)
    if extra_env:
        env.update(extra_env)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', MODELSCOPE_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    state_root = os.environ.get('JITTOR_PROTOCOL_STATE_ROOT')
    if not state_root:
        raise ValueError('Set an external JITTOR_PROTOCOL_STATE_ROOT for isolated worker caches')
    state = Path(state_root).resolve() / ('oracle' if python == REAL_TORCH_PYTHON else 'candidate')
    if state == ROOT or ROOT in state.parents:
        raise ValueError('Worker state must be outside the integration checkout')
    for name, directory in [('HOME','home'),('JITTOR_HOME','jittor'),('TMPDIR','tmp'),('XDG_CACHE_HOME','cache')]:
        path = state / directory
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    completed = subprocess.run(command, env=env, capture_output=True, text=True, timeout=1800)
    if completed.returncode:
        raise AssertionError('%s failed under %s: %s' % (case, python, (completed.stdout + completed.stderr)[-6000:]))
    return _result_from_stdout(completed.stdout, case, python, result_marker), completed.stdout

def _result_from_stdout(stdout, case, python, result_marker="ECOSYSTEM_RESULT "):
    """The runner's JSON payload, wherever on its line the marker landed.

    Searched with `find`, not `startswith`: anything the child prints without a
    trailing newline pushes the marker into the middle of a line. On a 384-core
    machine numexpr prints exactly such a warning -- it caps its pool at 64
    threads and says so -- and a run that had produced its measurement was
    reported as "runner failed". A false red on a measurement gate is worse
    than a late true red: it teaches people to distrust the gate that also
    checks the numbers.
    """
    if result_marker not in ("ECOSYSTEM_RESULT ", "TRAINING_RESULT "):
        raise ValueError("Unknown ecosystem result marker: " + result_marker)
    marker = result_marker
    decoder = json.JSONDecoder()
    for line in stdout.splitlines():
        position = line.find(marker)
        if position != -1:
            # `raw_decode`, not `loads`: the runner's own logging can land on
            # the same line *after* the payload when the log buffer flushes
            # last ("[i ... device.cc:56] CUDA enabled." does exactly that on
            # this machine), and refusing the measurement for trailing text is
            # the same false red the marker search above exists to avoid.
            result, _end = decoder.raw_decode(line[position + len(marker):])
            if not isinstance(result, dict) or result.get("case") != case:
                raise AssertionError(
                    "runner case mismatch for {} under {}: {}".format(case, python, result)
                )
            return result
    raise AssertionError(
        "runner failed for {} under {}:\n{}".format(case, python, stdout[-4000:])
    )
