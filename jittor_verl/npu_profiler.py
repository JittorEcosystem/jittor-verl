"""Route verl's pinned NPU profiler factory to Jittor's CANN capture."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from ._common import UnsupportedAdapterVersion, replace, require_version, required_patch


MODULE = "verl.utils.profiler.mstx_profile"
SOURCE_SHA256 = "b441bbf2f0b166b0bfb5092f3e715cf366138a076f1991d4e26cc21e42044160"
FLAG = "JITTOR_VERL_CANN_PROFILER"
DEFER_EXPORT = "JITTOR_VERL_CANN_DEFER_EXPORT"


class _DeferredCapture:
    def __init__(self, capture, path):
        self._capture = capture
        self._path = path

    def start(self):
        return self._capture.start()

    def step(self):
        return self._capture.step()

    def stop(self):
        self._capture.stop()
        captures = sorted(p.name for p in self._path.glob("PROF_*") if p.is_dir())
        if not captures:
            raise RuntimeError("CANN capture returned without a raw profile")
        pending = self._path / "deferred-export.tmp"
        pending.write_text(json.dumps({"captures": captures}, indent=2) + "\n")
        pending.replace(self._path / "deferred-export.json")


def get_npu_profiler(contents, profile_level, profile_save_path, analysis,
                     role=None, profile_step=None):
    import torch

    if profile_level != "level0":
        raise NotImplementedError("Jittor CANN profiling currently supports verl level0")
    if contents is None or set(contents) - {"cpu", "npu"} or "npu" not in contents:
        raise NotImplementedError("Jittor CANN profiling supports verl NPU and CPU timeline contents")
    capture = getattr(torch.npu, "cann_profile", None)
    if not callable(capture):
        raise UnsupportedAdapterVersion("verl requires the Jittor ACL CANN profiler")
    path = Path(profile_save_path)
    if profile_step:
        path /= profile_step
    if role:
        path /= role
    # verl's NPU deliverable checker discovers each capture under its stage.
    capture_dir = path / f"{os.getpid()}_ascend_{uuid4().hex}"
    defer = os.environ.get(DEFER_EXPORT, "0")
    if defer not in ("0", "1"):
        raise ValueError(f"{DEFER_EXPORT} must be 0 or 1")
    if analysis and defer == "1":
        return _DeferredCapture(capture(capture_dir, analysis=False), capture_dir)
    return capture(capture_dir, analysis=analysis)


@required_patch
def patch_profiler(module):
    require_version("verl", frozenset(("0.9.1",)))
    original = getattr(module, "get_npu_profiler", None)
    if original is get_npu_profiler:
        return False
    filename = inspect.getsourcefile(module)
    if (module.__name__ != MODULE or not filename
            or hashlib.sha256(Path(filename).read_bytes()).hexdigest() != SOURCE_SHA256
            or not callable(original) or original.__module__ != MODULE):
        raise UnsupportedAdapterVersion("Original verl NPU profiler factory changed")
    replace(module, "get_npu_profiler", get_npu_profiler, original)
    return True


def register(register_module_patch):
    setting = os.environ.get(FLAG, "0")
    if setting not in ("0", "1"):
        raise ValueError(f"{FLAG} must be 0 or 1")
    if setting == "1" and os.environ.get("VERL_DEVICE") == "npu":
        register_module_patch(MODULE, patch_profiler)
        module = sys.modules.get(MODULE)
        if module is not None:
            patch_profiler(module)
