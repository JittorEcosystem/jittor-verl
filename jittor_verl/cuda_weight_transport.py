"""Bounded, same-GPU Ray weight transport for the HF rollout adapter.

Only a dedicated allocation is exported. Framework allocations may contain
unrelated tensors and must never be shared via an IPC handle. Each RPC drains
its reads and closes the mapping before the writer reuses the allocation.
"""
from contextlib import contextmanager
import ctypes
import math
import os
import sys

from .cuda_evidence import visible_cuda_devices


def _mailbox_size():
    value = os.environ.get("JITTOR_VERL_CUDA_IPC_MIB", "16")
    if value not in ("16", "128"):
        raise ValueError("JITTOR_VERL_CUDA_IPC_MIB must be 16 or 128")
    return int(value) << 20


# The allocation and both validators use one fixed size per worker lifetime.
_CAPACITY = _mailbox_size()


class _Handle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


_PTR = ctypes.c_uint64
_WIDTHS = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}


def location():
    if sys.platform != "linux" or os.environ.get("JITTOR_VERL_RAY_CUDA_CONTEXT") != "1":
        return None
    import ray
    import torch

    index = torch.cuda.current_device()
    peer = (ray.get_runtime_context().get_node_id(), visible_cuda_devices()[index]["GPU_UUID"])
    return peer if _CAPACITY == 16 << 20 else (*peer, _CAPACITY)


def can_send(peer):
    """Reject conflicting mailbox limits before exporting a device pointer."""
    if peer is None:
        return False
    local = location()
    if local is None or local[:2] != peer[:2]:
        return False
    if peer != local:
        raise RuntimeError("CUDA IPC mailbox size mismatch between actor and rollout")
    return True


def _check(status):
    if status:
        raise RuntimeError(f"CUDA weight transport failed with driver status {status}")


@contextmanager
def _export(driver):
    ptr = _PTR()
    _check(driver.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(_CAPACITY)))
    try:
        handle = _Handle()
        _check(driver.cuIpcGetMemHandle(ctypes.byref(handle), ptr))
        yield ptr.value, bytes(handle)
    finally:
        _check(driver.cuMemFree_v2(ptr))


@contextmanager
def _import(driver, handle):
    ptr = _PTR()
    _check(driver.cuIpcOpenMemHandle_v2(ctypes.byref(ptr), _Handle.from_buffer_copy(handle), 1))
    try:
        yield ptr.value
    finally:
        _check(driver.cuIpcCloseMemHandle(ptr))


def _copy(driver, dst, src, size):
    _check(driver.cuMemcpyDtoD_v2(_PTR(dst), _PTR(src), ctypes.c_size_t(size)))


async def send(server, weights, to_array):
    """Pack contiguous weights in stream order, keeping a single RPC in flight."""
    import torch

    driver = ctypes.CDLL("libcuda.so.1")
    unknown = []
    with _export(driver) as (base, handle):
        batch = []
        used = 0

        async def flush():
            nonlocal used
            if batch:
                _check(driver.cuCtxSynchronize())
                unknown.extend(await server.update_cuda_batch.remote(handle, batch))
                batch.clear()
                used = 0

        for name, weight in weights:
            name = str(name)
            dtype = str(weight.dtype).removeprefix("torch.")
            if (dtype not in _WIDTHS or weight.device.type != "cuda"
                    or weight.device.index not in (None, torch.cuda.current_device())
                    or not weight.numel() or not weight.is_contiguous()):
                await flush()
                unknown.extend(await server.update_weights_batch.remote([(name, to_array(weight))]))
                continue
            size = weight.numel() * _WIDTHS[dtype]
            if used + size > _CAPACITY or len(batch) == 1024:
                await flush()
            ptr = weight.data_ptr()
            for start in range(0, size, _CAPACITY):
                length = min(_CAPACITY, size - start)
                _copy(driver, base + used, ptr + start, length)
                batch.append((name, tuple(weight.shape), dtype, used, start, length))
                used += length
                if used == _CAPACITY:
                    await flush()
            # The framework may recycle this tensor as soon as the iterator
            # advances. A device-to-device driver copy can be asynchronous.
            _check(driver.cuCtxSynchronize())
            del weight
        await flush()
    return unknown


def receive(server, handle, batch, lookup):
    import torch

    driver = ctypes.CDLL("libcuda.so.1")
    unknown = []
    with _import(driver, handle) as base, torch.no_grad():
        for name, shape, dtype, offset, start, length in batch:
            target = lookup(server._parameters, server._buffers, name, server._tied_output_weight)
            if target is None:
                unknown.append(name)
                continue
            size = math.prod(shape) * _WIDTHS[dtype]
            if (tuple(target.shape) != shape or not 0 <= offset < _CAPACITY
                    or not 0 <= start < size or length != min(_CAPACITY, size - start)
                    or offset + length > _CAPACITY):
                raise ValueError("Invalid CUDA weight extent")
            if start == 0:
                if server._partial_weight is not None:
                    raise ValueError("Interrupted CUDA weight")
                source = torch.empty(shape, dtype=getattr(torch, dtype), device=server.device)
            else:
                if server._partial_weight is None or server._partial_weight[:4] != (name, shape, dtype, start):
                    raise ValueError("Out-of-order CUDA weight")
                source = server._partial_weight[4]
            _copy(driver, source.data_ptr() + start, base + offset, length)
            _check(driver.cuCtxSynchronize())
            if start + length == size:
                server._partial_weight = None
                target.copy_(source)
                server._updated_names.add(name)
            else:
                server._partial_weight = (name, shape, dtype, start + length, source)
            del source
    return unknown
