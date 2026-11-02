"""Explicit backend identity and device scopes shared by numerical tools."""
from contextlib import contextmanager, nullcontext
import importlib.metadata
import sys
import platform
import importlib.util
import hashlib
import json
from pathlib import Path

def verify_backend(torch, backend, jt=None):
    native = jt is not None and issubclass(torch.Tensor, jt.Var)
    if (backend == 'jittor') != native:
        raise RuntimeError('Requested backend does not own torch.Tensor')
    if backend == 'torch' and not torch.Tensor.__module__.startswith('torch'):
        raise RuntimeError('Oracle tensor is not owned by PyTorch')

def verify_device(probe, device):
    if str(probe.device).split(':')[0] != device or float(probe.item()) != 2.0:
        raise RuntimeError('Real tensor/device probe failed')

def synchronize(torch, jt, device):
    if jt is not None:
        jt.sync_all()
    elif device == 'cuda':
        torch.cuda.synchronize()

@contextmanager
def runtime(backend, device, library, version):
    import torch
    jt = None
    if backend == 'jittor':
        import jittor as jt
    verify_backend(torch, backend, jt or sys.modules.get('jittor'))
    actual = importlib.metadata.version(library)
    if actual != version:
        raise RuntimeError('Expected %s==%s, got %s' % (library, version, actual))
    if device == 'cuda' and getattr(torch.version, 'hip', None):
        raise RuntimeError('CUDA runner does not accept ROCm; separate hardware validation required')
    scope = jt.runtime.scope(use_cuda=int(device == 'cuda'), backend_fallback='error') if jt else nullcontext()
    with scope:
        before = int(jt.core.backend_fallback_count()) if jt else None
        probe = torch.ones(2, device=device).sum()
        if jt and not isinstance(probe, jt.Var):
            raise RuntimeError('Probe is not a Jittor tensor')
        verify_device(probe, device)
        synchronize(torch, jt, device)
        record = dict(backend=backend, device=device, library=library, library_version=actual,
                      torch_version=torch.__version__, torch_file=torch.__file__,
                      jittor_version=getattr(jt, '__version__', None), probe_device=str(probe.device),
                      platform_family=device, hardware=(torch.cuda.get_device_name() if device == 'cuda' else platform.machine() + ' / ' + (platform.processor() or 'CPU')),
                      placement_scope='Probe and parent-process fallback only; test workers and explicit alternate-device parameters require separate review.')
        if jt:
            record['fallback_before'] = before
            record['compat_version'] = importlib.metadata.version('jittor-compat')
            record['integration_version'] = importlib.metadata.version('jittor-' + library)
            package = 'jittor_' + library
            origin = Path(importlib.util.find_spec(package).origin).parent
            record['runtime_source_sha256'] = {package+'/'+p.relative_to(origin).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                               for p in sorted(origin.rglob('*.py'))}
            direct = importlib.metadata.distribution('jittor').read_text('direct_url.json')
            declared = json.loads((Path(__file__).resolve().parents[1]/'compatibility.json').read_text())['framework_source_commit']
            record['framework_source_commit'] = declared if direct and declared in json.loads(direct).get('url', '') else None
            compat_direct = importlib.metadata.distribution('jittor-compat').read_text('direct_url.json')
            record['compat_source_commit'] = declared if compat_direct and declared in json.loads(compat_direct).get('url', '') else None
        try:
            yield torch, jt, record
        finally:
            synchronize(torch, jt, device)
            if jt:
                record['fallback_after'] = int(jt.core.backend_fallback_count())
            if jt and record['fallback_after'] != before:
                raise RuntimeError('Unexpected backend fallback during execution')
