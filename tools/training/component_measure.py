import argparse
from contextlib import redirect_stdout
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda : stream.read(8 << 20), b''):
            result.update(block)
    return result.hexdigest()

def package_files(package):
    return {path.relative_to(package).as_posix(): digest(path) for path in sorted(package.rglob('*')) if path.is_file() and '__pycache__' not in path.parts and (path.suffix not in ('.pyc', '.pyo'))}

class SnapshotObserver:
    """Inspect actual tensors at the maintained probe's serialization boundary."""

    def __init__(self, runtime, device, script, *, allow_scalar_counter=False, verify_cuda_pointer=False):
        (self.runtime, self.device, self.script) = (runtime, device, str(script))
        self.allow_scalar_counter = allow_scalar_counter
        self.verify_cuda_pointer = verify_cuda_pointer
        self.records = []

    def __call__(self, frame, event, _argument):
        if event != 'call' or frame.f_code.co_filename != self.script or frame.f_code.co_name not in ('snapshot', '_numpy_snapshot'):
            return
        value = frame.f_locals['value']
        if value.device.type != self.device:
            raise AssertionError('Actual VERL tensor device mismatch before serialization')
        dtype = str(value.dtype)
        if dtype not in ('float32', 'torch.float32'):
            if not (self.allow_scalar_counter and dtype in ('int64', 'torch.int64') and (tuple(value.shape) == ())):
                raise AssertionError('Actual VERL tensor is not FP32 before serialization')
        row = {'device': value.device.type, 'dtype': dtype, 'shape': list(value.shape)}
        if self.runtime == 'jittor':
            value.sync()
            row.update(location=value.location(), dispatch=sys.modules['jittor'].core.dispatch_context([value])[0])
            if row['location'] != ('device' if self.device == 'cuda' else 'cpu') or row['dispatch'] != self.device:
                raise AssertionError('Physical VERL tensor residency/dispatch mismatch before serialization')
        if self.verify_cuda_pointer and self.device == 'cuda':
            import ctypes
            ordinal = ctypes.c_int(-1)
            status = ctypes.CDLL('libcuda.so.1').cuPointerGetAttribute(ctypes.byref(ordinal), 9, ctypes.c_void_p(value.data_ptr()))
            if status != 0 or ordinal.value != value.device.index:
                raise AssertionError('Actual CUDA pointer belongs to another device')
            row['pointer_device'] = ordinal.value
        self.records.append(row)

def installed_distribution(source, module):
    package = Path(module.__file__).resolve().parent
    import_name = {'ms-swift': 'swift'}.get(source['repo'], source['repo'])
    expected = {row['path']: row['sha256'] for row in source['package_sources']}
    actual = {}
    for (name, wanted) in expected.items():
        relative = Path(name)
        if relative.parts[0] == 'src':
            relative = Path(*relative.parts[1:])
        if relative.parts[0] != import_name:
            raise ValueError('Unexpected upstream package path: ' + name)
        path = package.joinpath(*relative.parts[1:])
        if not path.is_file() or digest(path) != wanted:
            raise ValueError('Installed source differs from clean upstream: ' + name)
        actual[name] = digest(path)
    version = str(module.__version__)
    if version != source['upstream']['version']:
        raise ValueError('Installed release version differs from upstream')
    files = package_files(package)
    result = {'repo': source['repo'], 'version': version, 'source_sha256': actual, 'installed_files_sha256': files, 'package': str(package)}
    from importlib.metadata import distribution
    metadata = distribution('verl')
    if Path(metadata.locate_file('verl/__init__.py')).resolve() != Path(module.__file__).resolve():
        raise ValueError('VERL distribution metadata belongs to another installation')
    result['distribution_version'] = metadata.version
    wheel = Path(os.environ['JITTOR_VERL_WHEEL'])
    result['wheel_sha256'] = digest(wheel)
    return result

def main():
    parser = argparse.ArgumentParser(description='Bind a fixed VERL probe to its installed source and interpreter')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--repo', choices=('verl',), required=True)
    parser.add_argument('--checkout', type=Path, required=True)
    parser.add_argument('probe', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.probe[1:] if args.probe[:1] == ['--'] else args.probe
    root = args.root.resolve()
    script = Path(command[0]).resolve() if command else None
    allowed = {root / 'tools/training/_ecosystem_runner.py', root / 'tools/training/training_probe.py'}
    if script not in allowed:
        parser.error("Only this repository's fixed protocol probes are allowed")
    from registry_inventory import inventory
    source = inventory('verl', args.checkout)
    baseline = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain'], text=True).strip():
        raise ValueError('Measurements require a clean integration checkout')
    from importlib.machinery import PathFinder
    spec = PathFinder.find_spec('verl', sys.path)
    if spec is None or not spec.origin:
        raise ValueError('Missing actual VERL installation')
    package = Path(spec.origin).resolve().parent
    before = package_files(package)
    runtime = command[command.index('--runtime') + 1]
    observer = SnapshotObserver(runtime, command[command.index('--device') + 1], script)
    if sys.getprofile() is not None:
        raise ValueError('Snapshot observations require an unprofiled worker')
    sys.argv = command
    captured = io.StringIO()
    try:
        sys.setprofile(observer)
        with redirect_stdout(captured):
            runpy.run_path(str(script), run_name='__main__')
    finally:
        sys.setprofile(None)
    binding = installed_distribution(source, importlib.import_module('verl'))
    if binding['installed_files_sha256'] != before or Path(binding['package']) != package:
        raise ValueError('Actual VERL installation changed during measurement')
    torch = sys.modules['torch']
    is_shim = hasattr(torch, '_torch_compat_install_context')
    if is_shim != (runtime == 'jittor'):
        raise ValueError('Wrong actual interpreter')
    binary = getattr(getattr(torch, '_C', None), '__file__', None) if not is_shim else None
    if not is_shim and (not binary or not Path(binary).is_file()):
        raise ValueError('Oracle requires binary PyTorch')
    paths = {script, root / 'tools/training/_ecosystem_cases.py', root / 'tools/training/_ecosystem_verl_cases.py', Path(__file__).resolve(), root / 'tools/training/_ecosystem_runner.py'}
    paths.update({root/'tools/training/protocol_runtime.py', root/'tools/training/registry_inventory.py', root/'support/training-protocol.json'})
    extra = dict(integration_commit=baseline, upstream=source['upstream'], hf_hub_offline=os.environ.get('HF_HUB_OFFLINE') == '1', downstream_distribution=binding, measurement_source_sha256={str(p.relative_to(root)): digest(p) for p in paths}, interpreter=dict(executable=sys.executable, pid=os.getpid(), is_shim=is_shim, torch_version=torch.__version__, binary_extension=binary, binary_sha256=digest(binary) if binary else None), measurement_command=[sys.executable, *command], tensor_observations=observer.records)
    if is_shim:
        from protocol_runtime import framework_identity
        extra['framework_identity'] = framework_identity()
        jt = sys.modules['jittor']
        extra['native_source'] = str(Path(jt.__file__).resolve())
        extra['native_runtime_flags'] = {name: int(getattr(jt.flags, name)) for name in ('use_cuda', 'auto_graph_replay', 'auto_graph_replay_retain_bytes')}
    output = Path(command[command.index('--output') + 1]) if '--output' in command else Path(command[2])
    records = []
    for line in captured.getvalue().splitlines():
        for marker in ('ECOSYSTEM_RESULT ', 'TRAINING_RESULT '):
            if line.startswith(marker):
                value = json.loads(line[len(marker):])
                value.update(extra)
                value['seed'] = int(command[command.index('--seed') + 1])
                weight = Path(command[command.index('--weights') + 1]) if '--weights' in command else output.with_name(output.stem + '.weights.npz')
                value.update(weights=str(weight), weights_sha256=digest(weight))
                records.append((marker, value))
    if len(records) != 1:
        raise ValueError('Expected one completed component record')
    if subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip() != baseline or subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain'], text=True).strip():
        raise ValueError('Integration source changed during measurement')
    (marker, value) = records[0]
    output.with_suffix('.json').write_text(json.dumps(value, indent=2) + '\n')
    print(marker + json.dumps(value))
if __name__ == '__main__':
    main()
