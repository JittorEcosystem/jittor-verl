"""Opt-in process-local CUDA pointer and fallback metadata; no model arithmetic."""
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import uuid

FLAG = "JITTOR_VERL_HF_ASYNC_EVIDENCE"
ARCHIVE_FLAG = "JITTOR_VERL_EXECUTION_EVIDENCE_DIR"


def write_execution_evidence(kind, record):
    """Persist opt-in observations and loaded source bytes in the actor process.

    This records measured scopes only; it is not a whole-process fallback guard.
    """
    destination = os.environ.get(ARCHIVE_FLAG)
    if not destination:
        return
    output = Path(destination)
    if not output.is_absolute():
        raise ValueError(ARCHIVE_FLAG + " must be an absolute external directory")
    repository = Path(__file__).resolve().parent.parent
    if output.resolve() == repository or repository in output.resolve().parents:
        raise ValueError(ARCHIVE_FLAG + " must be outside the package directory")
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / ("sources-pid%d.json" % os.getpid())
    if not receipt.exists():
        sources = {}
        for name, module in list(sys.modules.items()):
            if not name.startswith(('jittor', 'torch', 'verl', 'tensordict', 'transfer_queue')) or module is None:
                continue
            path = vars(module).get('__file__')
            if path and Path(path).is_file():
                path = str(Path(path).resolve())
                if path not in sources:
                    sources[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        receipt.write_text(json.dumps({'pid': os.getpid(), 'loaded_file_sha256': sources}, indent=2) + '\n')
    with (output / (kind + '-pid%d.jsonl' % os.getpid())).open('a') as stream:
        stream.write(json.dumps(dict(record, pid=os.getpid())) + '\n')


def enabled():
    value = os.environ.get(FLAG, "0")
    if value not in ("0", "1"):
        raise ValueError(FLAG + " must be 0 or 1")
    return value == "1"


def fallback_snapshot():
    jt = sys.modules.get("jittor")
    if jt is None:
        return {"kind": "not_a_jittor_runtime", "count": None}
    counter = getattr(jt.core, "backend_fallback_count", None)
    if not callable(counter):
        raise RuntimeError("actual Jittor fallback counter is unavailable")
    return {"kind": "actual_jittor_counter", "count": int(counter())}


def module_provenance(name):
    """Record loaded module metadata without requiring a file-backed module.

    Python modules may be dynamically published with a non-file ModuleSpec.
    Record that fact explicitly rather than inventing a path or rejecting real
    CUDA work. Device allocation and fallback checks remain independent.
    """
    module = sys.modules.get(name)
    if module is None:
        raise RuntimeError("module is not loaded: " + name)
    metadata = vars(module)
    spec = metadata.get("__spec__")
    module_type = type(module)
    type_module = sys.modules.get(module_type.__module__)
    return {
        "name": name,
        "file": metadata.get("__file__"),
        "spec_name": getattr(spec, "name", None),
        "spec_origin": getattr(spec, "origin", None),
        "spec_has_location": bool(getattr(spec, "has_location", False)),
        "module_type": module_type.__module__ + "." + module_type.__qualname__,
        "module_type_file": vars(type_module).get("__file__") if type_module is not None else None,
    }


def module_origin(name):
    """Return the actual file path when present; dynamic modules can have none."""
    metadata = module_provenance(name)
    return metadata["file"] or (
        metadata["spec_origin"] if metadata["spec_has_location"] else None
    )


def tensor_cuda_evidence(tensor):
    """Query this process's actual allocation, not the CUDA device label alone."""
    import torch

    if tensor.device.type != "cuda":
        raise RuntimeError("CUDA evidence requires a real CUDA tensor")
    torch.cuda.synchronize()
    pointer = int(tensor.data_ptr())
    driver = ctypes.CDLL("libcuda.so.1")
    driver.cuInit.argtypes = [ctypes.c_uint]
    driver.cuInit.restype = ctypes.c_int
    driver.cuPointerGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    driver.cuPointerGetAttribute.restype = ctypes.c_int
    if driver.cuInit(0) != 0:
        raise RuntimeError("CUDA driver initialization failed for pointer evidence")
    ordinal, memory_type = ctypes.c_int(-1), ctypes.c_int(-1)
    for attribute, value in ((9, ordinal), (2, memory_type)):
        status = driver.cuPointerGetAttribute(ctypes.byref(value), attribute, pointer)
        if status != 0:
            raise RuntimeError("CUDA pointer attribute query failed: " + str(status))
    if memory_type.value != 2:
        raise RuntimeError("reported CUDA tensor does not have CUDA device storage")
    class UUID(ctypes.Structure):
        _fields_ = [("bytes", ctypes.c_ubyte * 16)]
    get_uuid = getattr(driver, "cuDeviceGetUuid_v2", None)
    if get_uuid is None:
        get_uuid = driver.cuDeviceGetUuid
    get_uuid.argtypes = [ctypes.POINTER(UUID), ctypes.c_int]
    get_uuid.restype = ctypes.c_int
    value = UUID()
    status = get_uuid(ctypes.byref(value), ordinal.value)
    if status != 0:
        raise RuntimeError("CUDA device UUID query failed: " + str(status))
    jt = sys.modules.get("jittor")
    return {"pid": os.getpid(), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "is_jittor_tensor": jt is not None and isinstance(tensor, jt.Var),
            "tensor_type": type(tensor).__module__ + "." + type(tensor).__qualname__,
            "pointer": pointer, "pointer_memory_type": memory_type.value,
            "pointer_device_ordinal": ordinal.value,
            "GPU_UUID": "GPU-" + str(uuid.UUID(bytes=bytes(value.bytes))),
            "tensor_device": str(tensor.device), "tensor_dtype": str(tensor.dtype),
            "torch_file": module_origin("torch"),
            "torch_provenance": module_provenance("torch")}
