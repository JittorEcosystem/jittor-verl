"""Opt-in public AMP scaler state for the source-pinned verl FSDP engine.

The original engine owns model/optimizer/scheduler/RNG checkpoints. This
adapter adds the scaler's real public state; it never infers a growth counter
from the training step or changes the training algorithm.
"""
import functools
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import types

from ._common import require_version, required_patch, replace, UnsupportedAdapterVersion

MODULE = 'verl.workers.engine.fsdp.transformer_impl'
SOURCE_SHA256 = '79d8779fb2a0b8a1ac7b3ec85fba2521ac8cae079925a497c4366fd77f8abfbe'
FORMAT = 'jittor-verl-public-amp-state'
SCHEMA = 2
STATE_KEYS = {'scale', 'growth_factor', 'backoff_factor', 'growth_interval', '_growth_tracker'}


def enabled():
    value = os.environ.get('JITTOR_VERL_AMP_CHECKPOINT', '0')
    if value not in ('0', '1'):
        raise ValueError('JITTOR_VERL_AMP_CHECKPOINT must be 0 or 1')
    return value == '1'


def _identity(engine):
    import torch
    if not torch.distributed.is_initialized():
        raise RuntimeError('AMP checkpoint requires the original initialized process group')
    scaler = getattr(engine, 'scaler', None)
    return {
        'format': FORMAT, 'schema': SCHEMA,
        'rank': torch.distributed.get_rank(),
        'world_size': torch.distributed.get_world_size(),
        'scaler_type': None if scaler is None else type(scaler).__module__ + '.' + type(scaler).__qualname__,
        'enabled': False if scaler is None else bool(scaler.is_enabled()),
        'autocast_dtype': str(getattr(engine, '_autocast_dtype', None)),
        'engine_source_sha256': SOURCE_SHA256,
    }


def _path(local_path, identity):
    return Path(local_path) / ('jittor_amp_scaler_world_size_%d_rank_%d.json' %
                               (identity['world_size'], identity['rank']))


def _validate_state(state, identity):
    if identity['scaler_type'] is None:
        if state is not None:
            raise ValueError('checkpoint contains scaler state for an engine without a scaler')
        return
    if not identity['enabled']:
        if state != {}:
            raise ValueError('disabled scaler checkpoint must retain its empty public state')
        return
    if not isinstance(state, dict) or set(state) != STATE_KEYS:
        raise ValueError('public scaler state schema changed')
    for key in ('scale', 'growth_factor', 'backoff_factor'):
        if isinstance(state[key], bool) or not isinstance(state[key], (float, int)) or not math.isfinite(state[key]):
            raise ValueError('invalid public scaler scalar: ' + key)
    if state['scale'] <= 0 or state['growth_factor'] <= 1 or not 0 < state['backoff_factor'] < 1:
        raise ValueError('invalid public scaler growth/backoff configuration')
    for key in ('growth_interval', '_growth_tracker'):
        if type(state[key]) is not int:
            raise ValueError('invalid public scaler counter: ' + key)
    if state['growth_interval'] <= 0 or not 0 <= state['_growth_tracker'] < state['growth_interval']:
        raise ValueError('invalid public scaler growth tracker')


def capture(engine):
    identity = _identity(engine)
    scaler = getattr(engine, 'scaler', None)
    state = None if scaler is None else scaler.state_dict()
    _validate_state(state, identity)
    return {**identity, 'state': state}


def _agree(error):
    import torch
    errors = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(errors, error)
    if any(value is not None for value in errors):
        raise ValueError('AMP checkpoint admission failed: ' + repr(errors))


def save_state(engine, local_path):
    payload = capture(engine)
    target = _path(local_path, payload)
    error = None
    try:
        temporary = target.with_name(target.name + '.tmp-' + str(os.getpid()))
        temporary.write_text(json.dumps(payload, sort_keys=True, allow_nan=False) + '\n')
        os.replace(temporary, target)
    except OSError as exception:
        error = str(exception)
    _agree(error)
    return target


def read_state(engine, local_path):
    identity = _identity(engine)
    error = None
    payload = None
    try:
        payload = json.loads(_path(local_path, identity).read_text())
        if not isinstance(payload, dict) or set(payload) != set(identity) | {'state'}:
            raise ValueError('AMP checkpoint envelope schema changed')
        if any(type(payload[name]) is not type(value) or payload[name] != value for name, value in identity.items()):
            raise ValueError('AMP checkpoint rank/world/type/dtype/version differs from this engine')
        _validate_state(payload['state'], identity)
    except (OSError, ValueError, TypeError) as exception:
        error = str(exception)
    _agree(error)
    return payload['state']


def restore_state(engine, state):
    identity = _identity(engine)
    _validate_state(state, identity)
    scaler = getattr(engine, 'scaler', None)
    if scaler is not None:
        scaler.load_state_dict(state)
        if scaler.state_dict() != state:
            raise ValueError('public scaler state did not restore exactly')


def _wrap(original, name):
    signature = inspect.signature(original)

    @functools.wraps(original)
    def checkpoint(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        if bound.arguments.get('hdfs_path') is not None:
            raise NotImplementedError('AMP sidecars currently require a local checkpoint path')
        local_path = bound.arguments['local_path']
        state = read_state(self, local_path) if name == 'load_checkpoint' else None
        result = original(self, *args, **kwargs)
        if name == 'save_checkpoint':
            save_state(self, local_path)
        else:
            restore_state(self, state)
        return result

    checkpoint._jittor_verl_amp_checkpoint = SCHEMA
    return checkpoint


@required_patch
def patch_engine(module):
    if not enabled():
        return False
    from . import SUPPORTED_VERSIONS
    require_version('verl', SUPPORTED_VERSIONS)
    if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != SOURCE_SHA256:
        raise UnsupportedAdapterVersion('verl FSDPEngine AMP checkpoint source changed')
    owner = module.FSDPEngine
    prepared = []
    for name in ('save_checkpoint', 'load_checkpoint'):
        current = vars(owner)[name]
        if getattr(current, '_jittor_verl_amp_checkpoint', None) == SCHEMA:
            continue
        if not isinstance(current, types.FunctionType) or current.__globals__ is not vars(module) or hasattr(current, '__wrapped__'):
            raise UnsupportedAdapterVersion('verl checkpoint method ownership changed: ' + name)
        prepared.append((name, current, _wrap(current, name)))
    for name, current, replacement in prepared:
        replace(owner, name, replacement, current)
    return bool(prepared)


def register(register_module_patch):
    if enabled():
        register_module_patch(MODULE, patch_engine)
