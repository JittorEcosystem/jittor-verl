"""Check verl's real device-name consumer in an allocated Ascend runtime."""
import json
import math


def main():
    from jittor_verl.grpo_entry import prepare_worker
    prepare_worker()
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner

    if namespace_owner(torch) is None or not torch.npu.is_available():
        raise RuntimeError("Expected an installed Jittor frontend on Ascend")
    initial = torch.npu.current_device()
    before = jt.core.backend_fallback_count()
    from verl.utils.flops_counter import get_device_flops

    name = jt.core.backend_device_name("acl")
    for arg in (None, initial, f"npu:{initial}", torch.device(f"npu:{initial}")):
        if not name or torch.npu.get_device_name(device=arg) != name:
            raise RuntimeError(f"Device name mismatch for {arg!r}")
    rate = get_device_flops()
    if not math.isfinite(rate) or rate <= 0 or rate != get_device_flops(device_name=name):
        raise RuntimeError(f"Unrecognized Ascend device or inconsistent throughput for {name!r}")
    if initial != torch.npu.current_device() or before != jt.core.backend_fallback_count():
        raise RuntimeError("Device selection changed or backend fallback occurred")
    print(json.dumps(dict(device=name, theoretical_tflops=rate, fallback_delta=0)))


if __name__ == "__main__":
    main()
