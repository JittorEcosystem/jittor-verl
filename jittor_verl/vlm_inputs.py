"""Opt-in Qwen3.5 VLM transport from opaque TensorDict host payloads.

This only completes device placement between the unchanged verl input extractor
and model call. The original objective, tensors, dtype and gradient history are
preserved; TensorDict NonTensorData itself remains an opaque-data container.
"""
from functools import wraps
import hashlib
import inspect
import os
from pathlib import Path
from ._common import require_version, required_patch, replace, UnsupportedAdapterVersion

SOURCE_SHA256 = '79d8779fb2a0b8a1ac7b3ec85fba2521ac8cae079925a497c4366fd77f8abfbe'
FLAG = 'JITTOR_VERL_QWEN35_VLM_INPUTS'
_FIELDS = ('pixel_values', 'pixel_values_videos', 'image_grid_thw', 'video_grid_thw')

def _move(value, device, tensor_type):
    if isinstance(value, tensor_type):
        return value if value.device == device else value.to(device=device)
    if isinstance(value, dict):
        return type(value)((k, _move(v, device, tensor_type)) for k, v in value.items())
    if isinstance(value, list):
        return [_move(v, device, tensor_type) for v in value]
    if isinstance(value, tuple):
        items = [_move(v, device, tensor_type) for v in value]
        return type(value)(*items) if hasattr(value, '_fields') else tuple(items)
    return value

def _relocate(inputs, tensor_type):
    if not any(inputs.get(k) is not None for k in _FIELDS):
        return inputs
    ids = inputs.get('input_ids')
    if not isinstance(ids, tensor_type):
        raise UnsupportedAdapterVersion('Qwen3.5 VLM device placement needs actual input_ids Tensor')
    if ids.device.type != 'cuda':
        return inputs
    result = dict(inputs)
    for key in _FIELDS:
        if key in result:
            result[key] = _move(result[key], ids.device, tensor_type)
    return result

@required_patch
def patch_transformer_engine(module):
    raw = os.environ.get(FLAG, '0')
    if raw not in ('0', '1'):
        raise ValueError(FLAG + ' must be 0 or 1')
    if raw == '0':
        return False
    require_version('verl', frozenset(('0.9.1',)))
    owner = getattr(module, 'FSDPEngineWithLMHead', None)
    original = getattr(owner, 'prepare_model_inputs', None)
    if getattr(original, '_jittor_qwen35_vlm_inputs', False):
        return False
    source = inspect.getsourcefile(module)
    if not source or hashlib.sha256(Path(source).read_bytes()).hexdigest() != SOURCE_SHA256:
        raise UnsupportedAdapterVersion('original verl FSDP engine source changed')
    if not callable(original) or original.__module__ != module.__name__:
        raise UnsupportedAdapterVersion('original prepare_model_inputs owner changed')
    import torch
    @wraps(original)
    def prepared(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        config = getattr(getattr(self, 'model_config', None), 'hf_config', None)
        if getattr(config, 'model_type', None) != 'qwen3_5':
            return result
        inputs, output_args = result
        if not isinstance(inputs, dict):
            raise UnsupportedAdapterVersion('original model input dictionary contract changed')
        relocated = _relocate(inputs, torch.Tensor)
        return result if relocated is inputs else (relocated, output_args)
    prepared._jittor_qwen35_vlm_inputs = True
    prepared._jittor_verl_original = original
    replace(owner, 'prepare_model_inputs', prepared, original)
    return True

def register(register_module_patch):
    raw = os.environ.get(FLAG, '0')
    if raw not in ('0', '1'):
        raise ValueError(FLAG + ' must be 0 or 1')
    if raw == '1':
        register_module_patch('verl.workers.engine.fsdp.transformer_impl', patch_transformer_engine)
