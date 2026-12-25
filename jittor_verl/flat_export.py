"""Use the public Jittor state iterator for dense FSDP2 CUDA rollouts."""

import hashlib
import inspect
import os
from pathlib import Path
from types import FunctionType

from ._common import UnsupportedAdapterVersion, replace, require_version, required_patch
from .fsdp2_resident_reference import MODULE, SOURCE_SHA256, SUPPORTED_VERSIONS

OPT_IN = "JITTOR_VERL_CUDA_FLAT_EXPORT"
_METHOD_HASH = "30802c73cfcc5ba2d16c8e1936713bdb47cdc12d78abe0884d7e4f2ff293e8c3"


def _checked_weights(params, device, dtensor, stream):
    names = iter(params)
    end = object()
    count = 0
    for name, value in stream(params, device):
        if next(names, end) != name:
            raise RuntimeError("Out-of-order CUDA rollout weights")
        if isinstance(value, dtensor) or value.device.type != "cuda":
            raise RuntimeError("Expected unsharded CUDA rollout weights")
        count += 1
        yield name, value
    if not count or next(names, end) is not end:
        raise RuntimeError("Incomplete CUDA rollout weights")
    if os.environ.get("JITTOR_VERL_EXECUTION_EVIDENCE_DIR"):
        print(f"JITTOR_VERL_FULL_EXPORT tensors={count}", flush=True)


def _export(params, device, dtensor):
    from jittor.compat.torch import iter_full_tensors
    return _checked_weights(params, device, dtensor, iter_full_tensors)


@required_patch
def patch_engine(module):
    require_version("verl", SUPPORTED_VERSIONS)
    if module.__name__ != MODULE or hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != SOURCE_SHA256:
        raise UnsupportedAdapterVersion("verl FSDPEngine source changed")
    owner = module.FSDPEngine
    original = vars(owner)["get_per_tensor_param"]
    if getattr(original, "_jittor_flat_export", None) is _export:
        return False
    if (not isinstance(original, FunctionType) or original.__globals__ is not vars(module)
            or original.__closure__ or hasattr(original, "__wrapped__")):
        raise UnsupportedAdapterVersion("FSDP export ownership changed")
    source = inspect.getsource(original)
    if hashlib.sha256(source.encode()).hexdigest() != _METHOD_HASH:
        raise UnsupportedAdapterVersion("FSDP export method changed")
    # Replace only the lazy iterator, leaving the original staging, key
    # conversion, PEFT, MoE, and quantization code in the pinned function.
    before = "            per_tensor_param = unfuse_moe_params("
    if source.count(before) != 1:
        raise UnsupportedAdapterVersion("Expected the pinned weight iterator")
    code = source.replace(before, """            if (_skip_staging and peft_config is None and not self._qat_enabled
                    and not self._is_offload_param and not self._uses_fsdp2_cpu_offload_policy
                    and self.model_config.hf_config.model_type in ("qwen3_5", "qwen3_5_text")):
                per_tensor_param = _export(params, device, DTensor)
""" + before)
    factory = "def _bind(_export):\n" + code + "    return get_per_tensor_param\n"
    namespace = {}
    exec(compile(factory, original.__code__.co_filename, "exec"), vars(module), namespace)
    adapted = namespace["_bind"](_export)
    adapted.__qualname__ = original.__qualname__
    adapted._jittor_flat_export = _export
    replace(owner, "get_per_tensor_param", adapted, original)
    return True


def register(register_module_patch):
    mode = os.environ.get(OPT_IN, "0")
    if mode == "0":
        return
    if mode != "1" or os.environ.get("VERL_DEVICE") != "cuda":
        raise UnsupportedAdapterVersion("Flat export requires explicit CUDA opt-in")
    register_module_patch(MODULE, patch_engine)
