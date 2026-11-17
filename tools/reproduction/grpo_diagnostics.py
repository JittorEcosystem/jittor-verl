"""Opt-in observations around unchanged pinned verl loss/gradient operations."""
from functools import wraps
import hashlib
import importlib
import inspect
import itertools
import json
import math
import os
from pathlib import Path

ENGINE = 'verl.workers.engine.fsdp.transformer_impl'
CLIP = 'verl.utils.fsdp_utils'
MODULE_HASHES = {
    ENGINE: '79d8779fb2a0b8a1ac7b3ec85fba2521ac8cae079925a497c4366fd77f8abfbe',
    CLIP: '7cb46c36f46269ae89fd8be861ab37fdb05eaa3742fd96df74145989dfe9cd78',
}
FUNCTION_HASHES = {
    'optimizer_step': '08227531d730294918a226ed779835f4b9e0936ca51351a5512f6d218c999eb5',
    'forward_step': 'ec2681395b00c6549e17003cc3eb93703a537ab6689c69195e7ce983fedc60b7',
    'fsdp2_clip_grad_norm_': '256c4e4ed72add1c762341571d9363d0f5af8799390c3f10fe2c522d2ef17f7b',
}
_BATCH_SEQUENCE = itertools.count(1)


def capture_batch(batch):
    """Archive exact small training inputs, preserving numeric array dtypes."""
    import numpy as np
    from tensordict import NonTensorDataBase, NonTensorStack
    from jittor_verl.cuda_evidence import write_execution_evidence
    reference = 'batch-pid%d-%d' % (os.getpid(), next(_BATCH_SEQUENCE))
    write_execution_evidence('batch-index', {'reference': reference})
    destination = Path(os.environ['JITTOR_VERL_EXECUTION_EVIDENCE_DIR'])
    arrays, metadata = {}, {'fields': {}, 'batch_size': list(batch.batch_size)}
    def array(value):
        result = value.detach().cpu().numpy().copy()
        if result.dtype.hasobject:
            raise ValueError('Training tensor archive cannot contain object arrays')
        return result
    for key, value in batch.items():
        key = str(key)
        if isinstance(value, NonTensorStack):
            metadata['fields'][key] = {'kind': 'metadata', 'value': value.tolist()}
        elif isinstance(value, NonTensorDataBase):
            metadata['fields'][key] = {'kind': 'metadata', 'value': value.data}
        elif getattr(value, 'is_nested', False):
            arrays[key+'.values'] = array(value.values())
            arrays[key+'.offsets'] = array(value.offsets())
            if value.lengths() is not None:
                arrays[key+'.lengths'] = array(value.lengths())
            metadata['fields'][key] = {'kind': 'nested', 'shape': list(value.shape), 'dtype': str(value.dtype)}
        elif hasattr(value, 'detach') and hasattr(value, 'dtype'):
            arrays[key] = array(value)
            metadata['fields'][key] = {'kind': 'dense', 'dtype': str(value.dtype)}
        else:
            metadata['fields'][key] = {'kind': 'metadata', 'value': value}
    def encode(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        return {'unserialized_type': type(value).__module__ + '.' + type(value).__qualname__}
    np.savez(destination/(reference+'.npz'), **arrays)
    (destination/(reference+'.json')).write_text(json.dumps(metadata, default=encode, indent=2)+'\n')
    return reference


def emit(stage, record):
    import torch
    from jittor_verl.cuda_evidence import fallback_snapshot, write_execution_evidence
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    write_execution_evidence('training-diagnostic', dict(record, stage=stage, rank=rank,
                                                        fallback=fallback_snapshot()))


def summarize(parameters, names=None):
    import numpy as np
    from jittor_verl.fp32_master_optimizer import local_gradient
    count, bad, maximum = 0, [], 0.0
    for index, parameter in enumerate(parameters):
        if parameter.grad is None:
            continue
        value = local_gradient(parameter.grad)
        array = value.detach().float().cpu().numpy()
        count += 1
        finite = np.isfinite(array)
        finite_values = array[finite]
        if finite_values.size:
            maximum = max(maximum, float(np.abs(finite_values).max()))
        if not finite.all():
            bad.append(dict(index=index, name=names[index] if names else None,
                            shape=list(value.shape), dtype=str(value.dtype), device=str(value.device),
                            nan=int(np.isnan(array).sum()), inf=int(np.isinf(array).sum())))
    return dict(gradients=count, nonfinite_gradients=bad, finite_max_abs=maximum)


def observe_loss(loss, scaler, batch_reference):
    value = float(loss.detach().float().cpu().item())
    emit('loss_before_backward', dict(batch_reference=batch_reference, value=value if math.isfinite(value) else None,
        finite=math.isfinite(value), dtype=str(loss.dtype), device=str(loss.device),
        scale=scaler.get_scale() if scaler is not None and hasattr(scaler, 'get_scale') else None))


def wrap_forward(original):
    @wraps(original)
    def forward(self, micro_batch, loss_function, forward_only):
        if loss_function is not None and not forward_only:
            original_loss = loss_function
            batch_reference = capture_batch(micro_batch)
            def observed_loss(*args, **kwargs):
                result = original_loss(*args, **kwargs)
                observe_loss(result[0], getattr(self, 'scaler', None), batch_reference)
                return result
            loss_function = observed_loss
        return original(self, micro_batch, loss_function=loss_function, forward_only=forward_only)
    return forward


def wrap_step(original):
    @wraps(original)
    def step(self):
        named = list(self.module.named_parameters())
        emit('before_optimizer', dict(summarize([p for _, p in named], [name for name, _ in named]), scaling_policy='UNSCALED_FP16' if getattr(self, 'scaler', None) is None else 'original_scaler'))
        return original(self)
    return step


def wrap_clip(original):
    @wraps(original)
    def clip(parameters, *args, **kwargs):
        parameters = list(parameters)
        emit('before_original_clip', summarize(parameters))
        result = original(parameters, *args, **kwargs)
        emit('after_clip', summarize(parameters))
        return result
    return clip


def install():
    if os.environ.get('VERL_REPRO_DIAGNOSTICS') != '1':
        return
    if os.environ.get('VERL_REPRO_STACK_INTERVAL'):
        import atexit
        import faulthandler
        seconds = int(os.environ['VERL_REPRO_STACK_INTERVAL'])
        if seconds <= 0:
            raise ValueError('VERL_REPRO_STACK_INTERVAL must be positive')
        directory = Path(os.environ['JITTOR_VERL_EXECUTION_EVIDENCE_DIR'])
        directory.mkdir(parents=True, exist_ok=True)
        stream = (directory / ('python-stacks-pid%d.log' % os.getpid())).open('a')
        faulthandler.dump_traceback_later(seconds, repeat=True, file=stream)
        def finish_stack_capture():
            faulthandler.cancel_dump_traceback_later()
            stream.close()
        atexit.register(finish_stack_capture)
    if importlib.import_module('verl').__version__ != '0.9.1':
        raise RuntimeError('Diagnostic observation requires pinned verl 0.9.1')
    modules = {name: importlib.import_module(name) for name in MODULE_HASHES}
    for name, module in modules.items():
        if hashlib.sha256(Path(inspect.getsourcefile(module)).read_bytes()).hexdigest() != MODULE_HASHES[name]:
            raise RuntimeError('Diagnostic source differs: ' + name)
    engine, clip_module = modules[ENGINE], modules[CLIP]
    targets = [(engine.FSDPEngine, 'optimizer_step', wrap_step, engine),
               (engine.FSDPEngineWithLMHead, 'forward_step', wrap_forward, engine),
               (engine, 'fsdp2_clip_grad_norm_', wrap_clip, clip_module)]
    prepared = []
    for owner, name, wrap, original_module in targets:
        original = getattr(owner, name)
        pinned = original
        if name == 'fsdp2_clip_grad_norm_':
            from jittor_verl import fsdp_global_clip
        if name == 'fsdp2_clip_grad_norm_' and fsdp_global_clip.enabled():
            if original is not getattr(clip_module, name):
                raise RuntimeError('Diagnostic clip alias differs from the canonical consumer')
            # Revalidate the exact installed owner, closure, defaults, runtime
            # code and upstream source. Do not observe the old local-only clip.
            if fsdp_global_clip.patch_module(clip_module) is not False:
                raise RuntimeError('Diagnostic clip consumer was not already installed')
            pinned = original.__wrapped__
            if (pinned.__module__ != CLIP or pinned.__qualname__ != name
                    or pinned.__closure__ is not None or hasattr(pinned, '__wrapped__')
                    or not fsdp_global_clip._valid_defaults(pinned)
                    or fsdp_global_clip._code_contract(pinned.__code__) != fsdp_global_clip._code_contract(
                        fsdp_global_clip._original_code(Path(clip_module.__file__).read_bytes(), clip_module.__file__))):
                raise RuntimeError('Diagnostic wrapped original runtime differs: ' + name)
        if (pinned.__globals__ is not vars(original_module)
                or hashlib.sha256(inspect.getsource(pinned).encode()).hexdigest() != FUNCTION_HASHES[name]):
            raise RuntimeError('Diagnostic function differs: ' + name)
        prepared.append((owner, name, wrap(original)))
    for owner, name, replacement in prepared:
        setattr(owner, name, replacement)
