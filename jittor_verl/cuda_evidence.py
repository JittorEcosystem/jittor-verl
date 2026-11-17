"""Opt-in process-local CUDA pointer and fallback metadata; no model arithmetic."""
import ctypes
import importlib.util
import os
import sys
import uuid

FLAG = "JITTOR_VERL_HF_ASYNC_EVIDENCE"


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

    device = tensor.device
    device_type = getattr(device, "type", None)
    if device_type is None and isinstance(device, str):
        device_type = device.split(":", 1)[0]
    if device_type != "cuda":
        raise RuntimeError("CUDA evidence requires a real CUDA tensor")
    native = not callable(getattr(tensor, "data_ptr", None))
    if native:
        jt = sys.modules.get("jittor")
        if jt is None or not isinstance(tensor, jt.Var):
            raise TypeError("CUDA evidence requires a supported tensor storage accessor")
        # Native Var already has a public device pointer API. Only use it after
        # materialization proves device residency; never migrate a CPU tensor
        # merely to obtain evidence or wrap it through a different frontend.
        tensor.sync()
    torch.cuda.synchronize()
    if native:
        before = (str(tensor.device), tensor.location())
        if before[0].split(":", 1)[0] != "cuda" or before[1] != "device":
            raise RuntimeError("CUDA evidence requires existing device storage")
        pointer = int(tensor.device_raw_ptr)
        if (str(tensor.device), tensor.location()) != before:
            raise RuntimeError("Native pointer observation changed tensor residency")
    else:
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
    is_jittor_tensor = jt is not None and isinstance(tensor, jt.Var)
    return {"is_jittor_tensor": is_jittor_tensor, "pid": os.getpid(), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "pointer": pointer, "pointer_memory_type": memory_type.value,
            "pointer_device_ordinal": ordinal.value,
            "GPU_UUID": "GPU-" + str(uuid.UUID(bytes=bytes(value.bytes))),
            "tensor_device": str(tensor.device), "tensor_dtype": str(tensor.dtype),
            "torch_file": module_origin("torch"),
            "torch_provenance": module_provenance("torch")}


def write_execution_evidence(kind, fields):
    """Append real caller metadata; never synthesize training success flags."""
    import json
    from pathlib import Path
    import re
    import time

    if not isinstance(kind, str) or re.fullmatch(r"[a-z][a-z0-9-]{0,63}", kind) is None:
        raise ValueError("Execution evidence kind must be a plain event name")
    if not isinstance(fields, dict):
        raise TypeError("Execution evidence fields must be a dict")
    directory = os.environ.get("JITTOR_VERL_EXECUTION_EVIDENCE_DIR")
    if not directory or not Path(directory).is_absolute():
        raise RuntimeError("An absolute execution evidence directory is required")
    pid = os.getpid()
    record = dict(fields, writer_pid=pid, event_kind=kind, writer_time=time.time())
    line = json.dumps(record, allow_nan=False) + "\n"
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / (kind + "-pid" + str(pid) + ".jsonl")
    with destination.open("a") as stream:
        stream.write(line)
    return str(destination)


def record_completed_rollout(output, *, request_id, prompt_tokens, replica_rank):
    """Record an already constructed real TokenOutput, returning it unchanged.

    This consumes only its existing completed-generation metadata. It performs
    no tensor read, model call, sampling, gradient or parameter operation.
    """
    evidence = output.extra_fields.get("execution_evidence")
    if evidence is None:
        return output
    if not isinstance(evidence, dict):
        raise TypeError("Completed rollout execution evidence must be a dict")
    tokens = output.token_ids
    if not isinstance(tokens, list) or not tokens or any(type(token) is not int for token in tokens):
        raise ValueError("Completed rollout evidence requires actual nonempty integer token IDs")
    if type(prompt_tokens) is not int or prompt_tokens < 0:
        raise ValueError("Completed rollout prompt length must be a nonnegative integer")
    if type(replica_rank) is not int or replica_rank < 0:
        raise ValueError("Completed rollout replica rank must be a nonnegative integer")
    write_execution_evidence("rollout", dict(
        evidence, request_id=request_id, prompt_tokens=prompt_tokens,
        response_tokens=len(tokens), token_ids=list(tokens), replica_rank=replica_rank,
        global_steps=output.extra_fields.get("global_steps"),
        finish_reason=output.extra_fields.get("finish_reason"),
        scope="Actual completed HF generation metadata; not whole-flow acceptance"))
    return output


def visible_cuda_devices():
    """Read this process's actual CUDA ordinal/UUID enumeration without Torch."""
    driver = ctypes.CDLL("libcuda.so.1")
    driver.cuInit.argtypes = [ctypes.c_uint]
    driver.cuInit.restype = ctypes.c_int
    driver.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    driver.cuDeviceGetCount.restype = ctypes.c_int
    if driver.cuInit(0) != 0:
        raise RuntimeError("CUDA driver initialization failed for inventory")
    count = ctypes.c_int(-1)
    if driver.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value < 1:
        raise RuntimeError("CUDA inventory is unavailable")
    class UUID(ctypes.Structure):
        _fields_ = [("bytes", ctypes.c_ubyte * 16)]
    get_uuid = getattr(driver, "cuDeviceGetUuid_v2", None) or driver.cuDeviceGetUuid
    get_uuid.argtypes = [ctypes.POINTER(UUID), ctypes.c_int]
    get_uuid.restype = ctypes.c_int
    result = []
    for index in range(count.value):
        value = UUID()
        if get_uuid(ctypes.byref(value), index) != 0:
            raise RuntimeError("CUDA UUID inventory query failed")
        result.append(dict(ordinal=index, GPU_UUID="GPU-" + str(uuid.UUID(bytes=bytes(value.bytes)))))
    if len({row['GPU_UUID'] for row in result}) != len(result):
        raise RuntimeError("CUDA inventory contains duplicate UUIDs")
    return result
