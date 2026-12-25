"""Version-pinned Hugging Face async rollout for verl 0.9.1.

This backend is intentionally small and correctness-oriented.  It lets the
real async PPO trainer use the checkpoint-native Transformers generation model
when a compatible vLLM/SGLang build is unavailable.  Generation,
actor/ref/critic work and PPO updates remain owned by verl; this module only
supplies the two rollout plugin interfaces that 0.9.1 exposes in separate
registries.

The backend is opt-in and currently supports TP=PP=1.  Data-parallel trainers
get one independently updated rollout replica per actor rank.  Weight updates
stream through Ray in byte-limited batches with at most two RPCs in flight.
"""
from __future__ import annotations

import hashlib
import inspect
from collections import deque
from collections.abc import Sequence
import os
from pathlib import Path
from typing import Any

import numpy as np

from ._common import require_version, required_patch, replace, UnsupportedAdapterVersion
from .cuda_sampling import _sample_cuda
from . import npu_pair_decode


OPT_IN = "JITTOR_VERL_HF_ASYNC_ROLLOUT"
RAY_NPU_CONTEXT_OPT_IN = "JITTOR_VERL_RAY_NPU_CONTEXT"
NAME = "hf_async"
_WEIGHT_BATCH_BYTES = 128 * 1024 * 1024
_WEIGHT_BATCH_ITEMS = 1024  # Bound metadata even for empty tensors.
SUPPORTED_VERSIONS = frozenset(("0.9.1",))
BASE_SOURCE_SHA256 = "aaf4d73ea5afd5af62e607c4655c52ecabdd85ec3dfb303c771e02238b48bc1c"
REPLICA_SOURCE_SHA256 = "f54fa3326b80eaa83c0bc1cfadaa69e7a4717362eafd0f9915a3c1b99e0b5de0"


def enabled() -> bool:
    value = os.environ.get(OPT_IN)
    if value not in (None, "", "0", "1"):
        raise UnsupportedAdapterVersion(OPT_IN + " must be absent, 0 or 1")
    return value == "1"


def _check_source(module, expected: str) -> None:
    try:
        filename = inspect.getsourcefile(module)
        source = Path(filename).read_bytes() if filename else b""
    except (OSError, TypeError) as error:
        raise UnsupportedAdapterVersion("verl rollout source is required") from error
    if hashlib.sha256(source).hexdigest() != expected:
        raise UnsupportedAdapterVersion("verl rollout source changed: " + module.__name__)


def _filtered_distribution(logits: np.ndarray, temperature: float, top_k: int, top_p: float) -> np.ndarray:
    """Return a finite CPU probability vector using common rollout semantics."""
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise RuntimeError("HF async rollout received empty or non-finite logits")
    temperature = float(temperature)
    if temperature <= 0:
        result = np.zeros_like(values)
        result[int(values.argmax())] = 1.0
        return result
    values = values / temperature
    keep = np.ones(values.size, dtype=bool)
    top_k = int(top_k)
    if 0 < top_k < values.size:
        selected = np.argpartition(values, -top_k)[-top_k:]
        keep[:] = False
        keep[selected] = True
    masked = np.where(keep, values, -np.inf)
    masked -= np.max(masked)
    probs = np.exp(masked)
    probs /= probs.sum()
    top_p = float(top_p)
    if 0 < top_p < 1:
        order = np.argsort(-probs)
        cumulative = np.cumsum(probs[order])
        remove = cumulative > top_p
        if remove.any():
            remove[1:] = remove[:-1]
            remove[0] = False
            probs[order[remove]] = 0
            probs /= probs.sum()
    return probs


def _uniform_fp32_open_upper(uniform):
    """Explicit FP32 policy; preserve the original Host u64 and RNG state."""
    import math
    import struct
    uniform = float(uniform)
    if not math.isfinite(uniform) or not 0 <= uniform < 1:
        raise ValueError("HF async rollout uniform must be in [0, 1)")
    rounded = struct.unpack("f", struct.pack("f", uniform))[0]
    return min(rounded, float.fromhex("0x1.fffffep-1"))


def _filtered_distribution_npu(logits, temperature, top_k, top_p):
    """Unapplied current-policy candidate: actual NPU FP32, no Host vector."""
    import torch
    if float(temperature) != 1.0 or int(top_k) != -1 or float(top_p) != 1.0:
        raise NotImplementedError("NPU sampler candidate is scoped to temperature=1, top_k=-1, top_p=1")
    if logits.device.type != "npu":
        raise RuntimeError("NPU rollout requires NPU logits")
    values = logits.reshape(-1).to(dtype=torch.float32)
    if values.numel() == 0 or not bool(torch.isfinite(values).all().item()):
        raise RuntimeError("HF async rollout received empty or non-finite logits")
    # Same current unfiltered math as the mature CUDA branch. NPU never
    # relabels FP32 as FP64 or exports the vocabulary to CPU for this work.
    values = (values - values.max()) / float(temperature)
    return torch.softmax(values, dim=-1)


def _sample_npu(logits, temperature, top_k, top_p, uniform):
    """Unapplied FP32 CDF policy; only terminal scalars cross to Host."""
    import torch
    draw_value = _uniform_fp32_open_upper(uniform)
    if float(temperature) <= 0:
        # The caller already consumed one request-local uniform, exactly as
        # the old one-hot distribution -> choice route did for greedy.
        if logits.device.type != "npu":
            raise RuntimeError("NPU rollout requires NPU logits")
        values = logits.reshape(-1).to(dtype=torch.float32)
        if values.numel() == 0 or not bool(torch.isfinite(values).all().item()):
            raise RuntimeError("HF async rollout received empty or non-finite logits")
        # Public argmax owns the first-maximum tie rule; no Host probability
        # vector, no one_hot implementation, and log(1) is exactly zero.
        return int(torch.argmax(values).item()), 0.0
    probs = _filtered_distribution_npu(logits, temperature, top_k, top_p)
    cumulative = torch.cumsum(probs, dim=-1)
    cumulative = cumulative / cumulative[-1]
    cumulative[-1] = 1.0
    draw = torch.tensor([draw_value], dtype=torch.float32, device=probs.device)
    index = torch.searchsorted(cumulative, draw, right=True)
    token = int(index.item())
    # Reject an actual broken CDF/index; never issue an out-of-bounds gather.
    if not 0 <= token < probs.numel():
        raise RuntimeError("NPU sampler CDF returned an out-of-bounds token")
    selected = probs.gather(0, index).clamp_min(torch.finfo(probs.dtype).tiny)
    return token, float(torch.log(selected).item())


_CLASSES_READY = False
_CLASSES_BUILDING = False


def _ray_worker_location(worker):
    """Run inside the colocated Ray worker without capturing driver modules."""
    import ray
    from verl.utils.device import get_resource_name

    if os.environ.get("JITTOR_VERL_RAY_CUDA_CONTEXT") == "1":
        from .ray_cuda_context import assigned_visible_selector
        return ray.get_runtime_context().get_node_id(), assigned_visible_selector(worker)
    return (
        ray.get_runtime_context().get_node_id(),
        ray.get_runtime_context().get_accelerator_ids()[get_resource_name()][0],
    )


def _rollout_actor_runtime_env(visible_device, backend="npu"):
    """Bind the accelerator before deserializing the rollout actor payload."""
    visible = str(visible_device)
    if not visible.isdecimal():
        raise ValueError("hf_async requires exactly one physical device per replica")
    if backend == "npu":
        env_vars = {RAY_NPU_CONTEXT_OPT_IN: "1", "JITTOR_VERL_RAY_CUDA_CONTEXT": "0",
                    "ASCEND_RT_VISIBLE_DEVICES": visible}
    elif backend == "cuda":
        env_vars = {"JITTOR_VERL_RAY_CUDA_CONTEXT": "1", RAY_NPU_CONTEXT_OPT_IN: "0",
                    "CUDA_VISIBLE_DEVICES": visible}
    else:
        raise ValueError("hf_async supports only cuda or npu")
    if npu_pair_decode.enabled(backend):
        env_vars.update(JITTOR_VERL_NPU_PAIR_DECODE="1", JITTOR_VERL_HF_ASYNC_USE_CACHE="1")
    if npu_pair_decode.private_state_enabled(backend):
        env_vars["JITTOR_VERL_NPU_PRIVATE_STATES"] = "1"
    if npu_pair_decode.last_logit(backend):
        env_vars.update(JITTOR_VERL_NPU_LAST_LOGIT="1", JITTOR_VERL_HF_ASYNC_USE_CACHE="1")
    # Optional driver-owned output policy must reach this independent actor env.
    # This forwards metadata only; actual profile/ownership checks are caller-owned.
    for name in ("RAY_LOG_TO_STDERR", "VERL_SOURCE_EVIDENCE_ROOT"):
        if name in os.environ:
            value = os.environ[name]
            if type(value) is not str or not value.strip():
                raise ValueError("hf_async privacy environment requires nonempty strings")
            env_vars[name] = value
    return {"env_vars": env_vars}


def _teacher_prompt_scores(torch_api, logits, input_ids, num_logprobs):
    """Score actual prompt tokens on-device, using verl's shifted S-by-K wire format.

    verl's extract_prompt_logprobs drops the unscored first token and appends
    one zero dummy row at the END. The dummy is protocol padding, not a model
    prediction. All non-padding values come from the real prefill logits.
    """
    import operator

    if isinstance(num_logprobs, bool):
        raise TypeError("prompt_logprobs must be an integer, not bool")
    width = operator.index(num_logprobs)
    if width < 0:
        raise NotImplementedError("hf_async prompt_logprobs requires 0 or a positive top-k")
    if logits.ndim != 3 or logits.shape[0] != 1 or input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("hf_async prompt scoring requires one [1, sequence] request")
    sequence = int(input_ids.shape[1])
    if sequence < 1 or int(logits.shape[1]) != sequence:
        raise ValueError("prefill logits must cover the entire nonempty prompt")
    if logits.device != input_ids.device:
        raise ValueError("prompt scoring logits and token IDs must be on the same device")
    columns = max(width, 1)
    if columns > int(logits.shape[2]):
        raise ValueError("prompt_logprobs top-k exceeds the model vocabulary")
    ids_pad = torch_api.zeros((1, columns), device=input_ids.device, dtype=torch_api.long)
    scores_pad = torch_api.zeros((1, columns), device=logits.device, dtype=torch_api.float32)
    if sequence == 1:
        return ids_pad, scores_pad
    # Teacher probabilities are untempered, as in the upstream teacher manager.
    values = torch_api.nn.functional.log_softmax(logits[0, :-1].detach().float(), dim=-1)
    if width == 0:
        token_ids = input_ids[0, 1:].to(dtype=torch_api.long).unsqueeze(-1)
        scores = values.gather(-1, token_ids)
    else:
        scores, token_ids = torch_api.topk(values, k=width, dim=-1, largest=True, sorted=True)
    return torch_api.cat((token_ids, ids_pad), dim=0), torch_api.cat((scores, scores_pad), dim=0)


def _server_actor_name(replica_rank, is_teacher_model=False, name_suffix=""):
    """Keep existing actor names stable and separate immutable teacher replicas."""
    if not is_teacher_model:
        return f"hf_async_server_{replica_rank}_0"
    if not isinstance(name_suffix, str) or not name_suffix:
        raise ValueError("teacher replicas require their upstream model key suffix")
    key = hashlib.sha256(name_suffix.encode("utf-8")).hexdigest()
    return f"hf_async_teacher_{key}_{replica_rank}_0"


def _profile_option(config, name, default=None):
    """Read a public dataclass/DictConfig field without serializing its type."""
    if isinstance(config, dict):
        return config.get(name, default)
    getter = getattr(config, "get", None)
    return getter(name, default) if callable(getter) else getattr(config, name, default)


def _profile_primitive(value):
    """Keep the independent actor's unpickle boundary strictly JSON-only."""
    if value is None or type(value) in (bool, int, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_profile_primitive(item) for item in value]
    raise TypeError("hf_async profiler configuration requires JSON primitive fields")


def _rollout_profiler_payload(config, backend):
    profiler = _profile_option(config, "profiler")
    if profiler is None or _profile_option(profiler, "enable", False) is not True:
        return None
    tool_name = {"cuda": "torch", "npu": "npu"}.get(backend)
    if tool_name is None or _profile_option(profiler, "tool") != tool_name:
        raise NotImplementedError("hf_async profiling requires the tool matching the accelerator")
    tools = _profile_option(profiler, "tool_config")
    selected = _profile_option(tools, tool_name)
    if selected is None:
        raise ValueError(f"hf_async profiling requires the selected {tool_name} tool_config")
    tool = {name: _profile_primitive(_profile_option(selected, name, default)) for name, default in (
        ("contents", []), ("discrete", False), ("profile_token_start", None), ("profile_token_end", None))}
    if tool["profile_token_start"] is not None or tool["profile_token_end"] is not None:
        raise NotImplementedError("hf_async profiling currently supports only the complete response-token window")
    if tool_name == "npu":
        tool.update(level=_profile_primitive(_profile_option(selected, "level", "level0")),
                    analysis=_profile_primitive(_profile_option(selected, "analysis", False)))
    schedule = _profile_option(selected, "schedule") if tool_name == "torch" else None
    if schedule is not None:
        tool["schedule"] = {name: _profile_primitive(_profile_option(schedule, name, default))
                            for name, default in (("skip_first", 0), ("wait", 0), ("warmup", 0),
                                                  ("active", 0), ("repeat", 0))}
    result = {name: _profile_primitive(_profile_option(profiler, name, default)) for name, default in (
        ("tool", tool_name), ("enable", False), ("all_ranks", False), ("ranks", []),
        ("save_path", None), ("relocate_results", False), ("finish_hook_cmd", None),
        ("finish_hook_all_ranks", False), ("finish_hook_ranks", []))}
    if type(result["save_path"]) is not str or not result["save_path"].strip():
        raise ValueError("hf_async profiling requires a nonempty save_path")
    result["tool_config"] = tool
    return result


def _build_rollout_profiler(config, replica_rank, backend):
    if config is None:
        return None
    tool_name = {"cuda": "torch", "npu": "npu"}.get(backend)
    if tool_name is None or config.get("tool") != tool_name or config.get("enable") is not True:
        raise ValueError("hf_async actor received an unsupported profiler payload")
    from verl.utils.profiler import DistProfiler, ProfilerConfig

    values = dict(config)
    tool_values = dict(values.pop("tool_config"))
    replica_prefix = f"rollout-replica{int(replica_rank)}"
    if tool_name == "npu":
        from pathlib import Path

        from verl.utils.profiler.config import NPUToolConfig

        tool = NPUToolConfig(**tool_values)
        # The CANN backend uses save_path rather than save_file_prefix.
        values["save_path"] = str(Path(values["save_path"]) / replica_prefix)
    else:
        from verl.utils.profiler.config import TorchProfilerScheduleConfig, TorchProfilerToolConfig

        schedule = tool_values.get("schedule")
        if schedule is not None:
            tool_values["schedule"] = TorchProfilerScheduleConfig(**schedule)
        tool = TorchProfilerToolConfig(**tool_values)
    if tool.profile_token_start is not None or tool.profile_token_end is not None:
        raise NotImplementedError("hf_async profiling currently supports only the complete response-token window")
    resolved = ProfilerConfig(**values, tool_config=tool)
    # TP=PP=1 means the replica rank is also the original profiler global GPU rank.
    return DistProfiler(rank=int(replica_rank), config=resolved, tool_config=tool,
                        save_file_prefix=replica_prefix)


def _server_init_payload(config, model_config, rollout_mode, replica_rank: int, visible_device: str, backend="npu", *, is_teacher_model=False, teacher_name_suffix=""):
    """Return a stdlib-only actor payload that cannot import verl on unpickle.

    Ray deserializes actor arguments before invoking ``__init__``.  Passing
    verl dataclass/OmegaConf instances therefore imports ``verl`` before the
    actor can establish its ACL context; verl 0.9.1 transitively imports
    transfer_queue, which creates a module-level tensor.  Keep that boundary
    deliberately primitive instead of relying on runtime-env application
    order inside Ray.
    """
    payload = {
        "config": {
            "tensor_model_parallel_size": int(config.tensor_model_parallel_size),
            "pipeline_model_parallel_size": int(config.pipeline_model_parallel_size),
            "dtype": str(getattr(config, "dtype", "bfloat16")),
            "response_length": int(config.response_length),
            **({"seed": int(config.seed)} if os.environ.get("JITTOR_VERL_REQUEST_SCHEDULE") else {}),
        },
        "model": {
            "local_path": str(getattr(model_config, "local_path", "") or ""),
            "path": str(getattr(model_config, "path", "") or ""),
            "trust_remote_code": bool(getattr(model_config, "trust_remote_code", False)),
        },
        "rollout_mode": str(rollout_mode),
        "replica_rank": int(replica_rank),
        "visible_device": str(visible_device),
        "backend": str(backend),
    }

    # The trainer requests sleep even if the actor explicitly disabled
    # cache release. In that mode it skips the matching weights wake-up.
    if backend == "cuda" and not is_teacher_model and getattr(config, "free_cache_engine", True) is False:
        payload["config"]["free_cache_engine"] = False

    ignore_eos = getattr(config, "ignore_eos", False)
    if not isinstance(ignore_eos, bool):
        raise ValueError("rollout.ignore_eos must be a boolean")
    if ignore_eos:
        payload["config"]["ignore_eos"] = True

    if is_teacher_model:
        _server_actor_name(replica_rank, True, teacher_name_suffix)
        payload.update(is_teacher_model=True, teacher_name_suffix=teacher_name_suffix)
    profiler = _rollout_profiler_payload(config, backend)
    if profiler is not None:
        payload["config"]["profiler"] = profiler
    return payload


def _weight_array(weight):
    cpu = weight.detach().to("cpu")
    if str(cpu.dtype) == "torch.bfloat16":
        cpu = cpu.float()
    return cpu.numpy()


async def _send_weight_batches(server, weights):
    pending = deque()
    unknown = []
    batch = []
    batch_bytes = 0

    async def submit():
        nonlocal batch, batch_bytes
        oversized = batch_bytes > _WEIGHT_BATCH_BYTES
        pending.append(server.update_weights_batch.remote(batch))
        # Ray owns the submitted payload. Never refill that list or its arrays.
        batch, batch_bytes = [], 0
        if len(pending) == 2:
            unknown.extend(await pending.popleft())
        if oversized:
            # Don't gather another potentially huge embedding alongside this one.
            unknown.extend(await pending.popleft())

    try:
        for name, weight in weights:
            value = _weight_array(weight)
            del weight
            if batch and batch_bytes + value.nbytes > _WEIGHT_BATCH_BYTES:
                await submit()
            batch.append((str(name), value))
            batch_bytes += value.nbytes
            del value
            if batch_bytes >= _WEIGHT_BATCH_BYTES or len(batch) == _WEIGHT_BATCH_ITEMS:
                await submit()
        if batch:
            await submit()
    finally:
        # Even a failed gather must not leave writes racing with the next step.
        while pending:
            unknown.extend(await pending.popleft())
    return unknown


def _weight_target(parameters, buffers, name: str, tied_output_weight=None):
    """Resolve verl's actor-state name against a Transformers rollout model.

    Jittor's compatibility state stream preserves aliases, while PyTorch's
    ``named_parameters()`` removes duplicate objects by default.  Qwen3.5 ties
    ``lm_head.weight`` to the token embedding, so the former legitimately
    appears only in the actor stream.  Accept that one semantic alias without
    weakening rejection of genuinely unknown tensors.
    """
    target = parameters.get(name)
    if target is None:
        target = buffers.get(name)
    if target is None and name.startswith("model."):
        target = parameters.get(name[6:])
        if target is None:
            target = buffers.get(name[6:])
    if target is None and name == "lm_head.weight":
        target = tied_output_weight
    return target


def _rollout_dtype(torch_api, spelling):
    """Resolve the rollout loading dtype through the supplied runtime."""
    if not isinstance(spelling, str) or spelling not in ("bfloat16", "float16", "float32"):
        raise ValueError("hf_async dtype must be bfloat16, float16 or float32; got " + repr(spelling))
    return getattr(torch_api, spelling)


def _model_eos_ids(model):
    """Read the actual HF generation settings, then the public text config."""
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is None:
        config = model.config
        get_text_config = getattr(config, "get_text_config", None)
        config = get_text_config() if callable(get_text_config) else config
        eos = getattr(config, "eos_token_id", None)
    values = [] if eos is None else list(eos) if isinstance(eos, (list, tuple)) else [eos]
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("hf_async requires integer EOS token IDs from the model generation config")
    return set(values)


def _missing_weight_names(parameters, buffers, persistent_names, updated_names,
                          tied_output_weight=None):
    """Require the complete parameter/persistent-buffer stream, accounting for aliases.

    A tied output embedding and its input-embedding spelling are the same
    update target; nonpersistent rotary caches are not checkpoint weights.
    Object identity is used, never tensor equality or a host-value read.
    """
    required = dict(parameters)
    required.update({name: target for name, target in buffers.items() if name in persistent_names})
    updated_targets = set()
    for name in updated_names:
        target = _weight_target(parameters, buffers, name, tied_output_weight)
        if target is not None:
            updated_targets.add(id(target))
    return sorted(name for name, target in required.items() if id(target) not in updated_targets)


def _move_model_storage(model, target, torch_api, backend="npu") -> None:
    """Move a rollout model and return released blocks to the NPU allocator.

    verl colocates rollout and training workers and calls ``sleep_replicas``
    immediately after generation.  A backend that leaves its model resident at
    that boundary raises the critic/actor backward peak by one complete model
    per data-parallel rank.  Keep the movement in a small helper so the lifecycle
    can be tested without importing torch-npu in the host test process.
    """
    model.to(target)
    accelerator = getattr(torch_api, backend, None)
    if accelerator is not None:
        accelerator.synchronize()
        accelerator.empty_cache()


def _ensure_classes() -> None:
    global _CLASSES_READY, _CLASSES_BUILDING, HFAsyncServerAdapter, HFAsyncReplica, HFAsyncServer
    if _CLASSES_READY:
        return
    if _CLASSES_BUILDING:
        return
    _CLASSES_BUILDING = True

    import ray
    from torch.distributed.device_mesh import DeviceMesh
    from verl.workers.config import HFModelConfig, RolloutConfig
    from verl.workers.rollout.base import BaseRollout
    from verl.workers.rollout.replica import RolloutReplica

    class _HFAsyncServer:
        def __init__(
            self,
            payload,
        ):
            import asyncio

            config = payload["config"]
            model_config = payload["model"]
            visible_device = payload["visible_device"]
            backend = payload.get("backend", "npu")
            if int(config["tensor_model_parallel_size"]) != 1 or int(config["pipeline_model_parallel_size"]) != 1:
                raise NotImplementedError("hf_async requires tensor_model_parallel_size=1 and pipeline_model_parallel_size=1")
            if backend not in ("cuda", "npu"):
                raise ValueError("hf_async supports only cuda or npu")
            mask = "CUDA_VISIBLE_DEVICES" if backend == "cuda" else "ASCEND_RT_VISIBLE_DEVICES"
            if os.environ.get(mask) != str(visible_device):
                raise RuntimeError("HF async accelerator mask must be bound before the actor starts")
            import torch

            accelerator = getattr(torch, backend)
            if not accelerator.is_available():
                raise RuntimeError("hf_async requested unavailable " + backend)
            accelerator.set_device(0)
            from transformers import AutoConfig
            from verl.utils import model as verl_model_utils

            self.config = config
            self.model_config = model_config
            self.rollout_mode = payload["rollout_mode"]
            self.replica_rank = int(payload["replica_rank"])
            self.profiler = _build_rollout_profiler(config.get("profiler"), self.replica_rank, backend)
            self.global_steps = None
            self._rejecting = False
            self._lock = asyncio.Lock()
            self._model_resident = True
            self._updated_names: set[str] = set()
            model_path = model_config["local_path"] or model_config["path"]
            if not model_path:
                raise RuntimeError("HF async rollout requires model_config.local_path or path")
            dtype = _rollout_dtype(torch, config["dtype"])
            self.backend = backend
            self.device = torch.device(backend)
            # Reuse the exact original Actor factory selector: standard
            # Qwen3 uses its causal LM, while Qwen3.5 retains the full VLM
            # including its visual tower and complete actor weight stream.
            _check_source(verl_model_utils, "d38b260aa36c6eb93ae818c8e873008c49076a57fa8bae6d1a0e781661760f3c")
            hf_config = AutoConfig.from_pretrained(
                model_path, trust_remote_code=model_config["trust_remote_code"],
            )
            auto_class = verl_model_utils.get_hf_auto_model_class(hf_config=hf_config)
            self.model = auto_class.from_pretrained(
                model_path,
                config=hf_config,
                dtype=dtype,
                attn_implementation="eager",
                trust_remote_code=model_config["trust_remote_code"],
            ).to(self.device)
            self.model.eval()
            self.is_teacher_model = bool(payload.get("is_teacher_model", False))
            if self.is_teacher_model:
                self.model.requires_grad_(False)
            self._parameters = dict(self.model.named_parameters())
            self._buffers = dict(self.model.named_buffers())
            self._persistent_weight_names = set(self.model.state_dict())
            output_embeddings = self.model.get_output_embeddings()
            self._tied_output_weight = None
            if bool(getattr(self.model.config, "tie_word_embeddings", False)) and output_embeddings is not None:
                self._tied_output_weight = output_embeddings.weight
            self._eos_ids = _model_eos_ids(self.model)
            # Keep the actual model EOS metadata even with a fixed generation budget.
            self._stop_ids = frozenset() if self.config.get("ignore_eos", False) else self._eos_ids

        async def generate(
            self,
            request_id: str,
            prompt_ids: list[int],
            sampling_params: dict[str, Any],
            **kwargs,
        ):
            import torch
            from verl.workers.rollout.replica import TokenOutput

            if self._rejecting:
                raise RuntimeError("HF async rollout is paused")
            replay_rng_seed = None
            if os.environ.get("JITTOR_VERL_REQUEST_SCHEDULE"):
                from .request_schedule import claim, replay_seed
                seed_id = claim(self, prompt_ids, sampling_params, request_id, kwargs.pop("_jv_forwarded", None))
                if seed_id is None:
                    import ray
                    peer = ray.get_actor(f"hf_async_server_{1-int(self.replica_rank)}_0")
                    return await peer.generate.remote(request_id, prompt_ids, sampling_params,
                                                      _jv_forwarded=int(self.replica_rank), **kwargs)
                replay_rng_seed = replay_seed(seed_id, self.replica_rank, self.config["seed"])
            del kwargs
            async with self._lock:
                if not self._model_resident:
                    raise RuntimeError("HF async rollout generate called while weights are sleeping")
                def generate_response(server):
                    from .cuda_evidence import enabled as evidence_enabled, fallback_snapshot, tensor_cuda_evidence
                    capture = self.backend == "cuda" and evidence_enabled()
                    fallback_before = fallback_snapshot() if capture else None
                    ids = [int(value) for value in prompt_ids]
                    generated: list[int] = []
                    log_probs: list[float] = []
                    seed = replay_rng_seed
                    if seed is None:
                        payload = (str(request_id) + ":" + str(self.replica_rank)).encode()
                        seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
                    rng = np.random.default_rng(seed)
                    max_tokens = int(sampling_params.get("max_tokens", sampling_params.get("max_new_tokens", self.config["response_length"])))
                    temperature = float(sampling_params.get("temperature", 1.0))
                    top_k = int(sampling_params.get("top_k", -1))
                    top_p = float(sampling_params.get("top_p", 1.0))
                    prompt_request = sampling_params.get("prompt_logprobs")
                    prompt_scores = None
                    if prompt_request is not None and max_tokens < 1:
                        raise ValueError("hf_async prompt scoring requires at least one prefill generation step")
                    finish_reason = "length"
                    cache_flag = os.environ.get("JITTOR_VERL_HF_ASYNC_USE_CACHE", "0")
                    if cache_flag not in ("0", "1"):
                        raise ValueError("JITTOR_VERL_HF_ASYNC_USE_CACHE must be 0 or 1")
                    cache_enabled = cache_flag == "1"
                    if cache_enabled and self.backend == "npu":
                        model_type = getattr(self.model.config, "model_type", None)
                        if self.is_teacher_model or model_type != "qwen3_5":
                            raise ValueError("NPU cached rollout requires a dense Qwen3.5 actor")
                    # Cache validation above restricts this opt-in to a dense Qwen3.5 actor.
                    last_only = (prompt_request is None and cache_enabled and
                                 npu_pair_decode.last_logit(self.backend, self.is_teacher_model))
                    from . import cuda_cached_decode
                    fused_decode = cuda_cached_decode.enabled(self, cache_enabled, prompt_request)
                    past_key_values = None
                    decode_input_lengths = []
                    for _ in range(max_tokens):
                        step_ids = ids[-1:] if past_key_values is not None else ids
                        decode_input_lengths.append(len(step_ids))
                        input_ids = torch.tensor([step_ids], dtype=torch.long, device=self.device)
                        model_inputs = {"input_ids": input_ids, "use_cache": cache_enabled}
                        if last_only:
                            model_inputs["logits_to_keep"] = 1
                        if past_key_values is not None:
                            model_inputs["past_key_values"] = past_key_values
                        with torch.no_grad():
                            if fused_decode:
                                output = cuda_cached_decode.forward(self, model_inputs)
                            else:
                                output = self.model(**model_inputs)
                        if cache_enabled:
                            past_key_values = output.past_key_values
                            if past_key_values is None:
                                raise RuntimeError("cached rollout requested, but the model returned no cache")
                            if last_only and "past_key_values" not in model_inputs:
                                with torch.no_grad():
                                    npu_pair_decode.pack_conv_cache(past_key_values)
                        if prompt_request is not None and prompt_scores is None:
                            prompt_scores = _teacher_prompt_scores(torch, output.logits, input_ids, prompt_request)
                        logits = output.logits[0, -1].float().detach()
                        if self.backend == "cuda":
                            token, log_prob = _sample_cuda(logits, temperature, top_k, top_p, float(rng.random()))
                        elif self.backend == "npu":
                            token, log_prob = _sample_npu(logits, temperature, top_k, top_p, float(rng.random()))
                        else:
                            probs = _filtered_distribution(logits.cpu().numpy(), temperature, top_k, top_p)
                            token = int(rng.choice(probs.size, p=probs))
                            log_prob = float(np.log(max(float(probs[token]), np.finfo(np.float64).tiny)))
                        generated.append(token)
                        log_probs.append(log_prob)
                        ids.append(token)
                        if token in self._stop_ids:
                            finish_reason = "stop"
                            break
                    print(
                        "JITTOR_VERL_HF_ASYNC_GENERATE_OK "
                        f"request={request_id} prompt_tokens={len(prompt_ids)} response_tokens={len(generated)}",
                        flush=True,
                    )
                    execution_evidence = None
                    if capture:
                        from collections import Counter
                        execution_evidence = {
                            "logits": tensor_cuda_evidence(logits),
                            "cache_enabled": cache_enabled,
                            "decode_input_lengths": decode_input_lengths,
                            "cuda_gqa_decode": fused_decode,
                            "fallback_before": fallback_before, "fallback_after": fallback_snapshot(),
                            "parameter_dtypes": dict(Counter(str(value.dtype) for value in self._parameters.values())),
                            "parameter_devices": dict(Counter(str(value.device) for value in self._parameters.values())),
                            "buffer_dtypes": dict(Counter(str(value.dtype) for value in self._buffers.values())),
                            "sampling": "CUDA FP32 probabilities/FP64 CDF; one Host uniform control scalar",
                        }
                    prompt_fields = {}
                    if prompt_scores is not None:
                        prompt_token_ids, prompt_logprobs = prompt_scores
                        if capture:
                            execution_evidence["prompt_token_ids"] = tensor_cuda_evidence(prompt_token_ids)
                            execution_evidence["prompt_logprobs"] = tensor_cuda_evidence(prompt_logprobs)
                            execution_evidence["teacher_readonly"] = self.is_teacher_model
                        # Explicit RPC serialization follows real device scoring.
                        prompt_fields = {"prompt_ids": prompt_token_ids.cpu().tolist(),
                                         "prompt_logprobs": prompt_logprobs.cpu().tolist()}
                    result = TokenOutput(
                        token_ids=generated,
                        log_probs=log_probs if sampling_params.get("logprobs", False) else None,
                        stop_reason="completed",
                        num_preempted=0,
                        extra_fields={"global_steps": self.global_steps, "finish_reason": finish_reason,
                                      "termination": "eos_token" if finish_reason == "stop" else "max_tokens",
                                      "eos_token_ids": sorted(self._eos_ids),
                                      "execution_evidence": execution_evidence, **prompt_fields},
                    )
                    from .cuda_evidence import record_completed_rollout
                    return record_completed_rollout(result, request_id=request_id,
                        prompt_tokens=len(prompt_ids), replica_rank=self.replica_rank)

                if self.profiler is None:
                    return generate_response(self)
                from verl.utils.profiler import DistProfiler
                # Profile computation, rather than async coroutine construction.
                return DistProfiler.annotate(role="rollout_generate")(generate_response)(self)

        async def begin_weight_update(self):
            if self.is_teacher_model:
                raise RuntimeError("immutable teacher cannot receive actor weight updates")
            self._weight_generation = getattr(self, "_weight_generation", 0) + 1
            self._updating = True
            self._updated_names.clear()
            self._partial_weight = None
            if self.backend == "cuda":
                from .cuda_weight_transport import location
                return location()

        async def update_cuda_batch(self, handle, items):
            if self.is_teacher_model or self.backend != "cuda" or not self._model_resident:
                raise RuntimeError("CUDA weight updates require a resident CUDA actor")
            from .cuda_weight_transport import receive
            return receive(self, handle, items, _weight_target)

        async def update_weight(self, name: str, value: np.ndarray) -> bool:
            if self.is_teacher_model:
                raise RuntimeError("immutable teacher cannot receive actor weight updates")
            return not self._copy_weights([(name, value)])

        async def update_weights_batch(self, items) -> list[str]:
            if self.is_teacher_model:
                raise RuntimeError("immutable teacher cannot receive actor weight updates")
            return self._copy_weights(items)

        def _copy_weights(self, items):
            if not self._model_resident:
                raise RuntimeError("HF async rollout weight update requires resumed weights")
            import torch

            unknown = []
            with torch.no_grad():
                for name, value in items:
                    target = _weight_target(self._parameters, self._buffers, name, self._tied_output_weight)
                    if target is None:
                        unknown.append(name)
                        continue
                    # Ray can supply read-only arrays. Only the target is mutated.
                    array = np.asarray(value, order="C")
                    source = torch.from_numpy(array).to(device=self.device, dtype=target.dtype)
                    target.copy_(source)
                    self._updated_names.add(name)
                    del source
            return unknown

        async def finish_weight_update(self, global_steps: int | None = None):
            if self.is_teacher_model:
                raise RuntimeError("immutable teacher cannot receive actor weight updates")
            if getattr(self, "_partial_weight", None) is not None:
                raise RuntimeError("HF async rollout received a partial CUDA weight")
            if not self._updated_names:
                raise RuntimeError("HF async rollout received no actor weights")
            missing = _missing_weight_names(
                self._parameters, self._buffers, self._persistent_weight_names,
                self._updated_names, self._tied_output_weight,
            )
            if missing:
                raise RuntimeError("HF async rollout received incomplete actor weights: " + ", ".join(missing[:8]))
            # The ACK crosses a Ray process boundary. Drain this server's own
            # device copies before publishing the step; a driver-side wait
            # cannot complete work submitted in this process.
            import torch

            getattr(torch, self.backend).synchronize()
            self.global_steps = global_steps
            self._updating = False
            print(
                "JITTOR_VERL_HF_ASYNC_WEIGHT_SYNC_OK "
                f"global_steps={global_steps} tensors={len(self._updated_names)}",
                flush=True,
            )
            return len(self._updated_names)

        async def wake_up(self, tags=None):
            import torch

            requested = set(tags or ("weights", "kv_cache"))
            if "weights" not in requested:
                return
            async with self._lock:
                if self._model_resident:
                    return
                _move_model_storage(self.model, self.device, torch, self.backend)
                self._model_resident = True
                print("JITTOR_VERL_HF_ASYNC_WAKE_OK weights=" + self.backend, flush=True)

        async def sleep(self):
            import torch

            async with self._lock:
                if not self._model_resident or self.config.get("free_cache_engine", True) is False:
                    return
                _move_model_storage(self.model, torch.device("cpu"), torch, self.backend)
                self._model_resident = False
                print("JITTOR_VERL_HF_ASYNC_SLEEP_OK weights=cpu", flush=True)

        async def clear_kv_cache(self):
            return None

        async def release_kv_cache(self):
            return None

        async def resume_kv_cache(self):
            return None

        async def start_profile(self, **kwargs):
            if self.profiler is not None:
                return self.profiler.start(**kwargs)

        async def stop_profile(self):
            if self.profiler is not None:
                return self.profiler.stop(run_command=False)

        async def abort_all_requests(self, reject_request: bool = False):
            self._rejecting = bool(reject_request)
            return {"aborted_count": 0, "request_ids": []}

        async def resume_generation(self):
            self._rejecting = False

    class _HFAsyncReplica(RolloutReplica):
        def __init__(self, *args, **kwargs):
            import ray

            super().__init__(*args, **kwargs)
            if self.world_size != 1:
                raise NotImplementedError("hf_async supports TP=DP-within-replica=PP=1; use trainer data parallelism for multi-card")
            self.server_class = ray.remote(globals()["HFAsyncServer"])

        @property
        def max_concurrency(self) -> int:
            return 1

        async def launch_servers(self):
            import ray
            from verl.utils.device import get_device_name

            if len(self.workers) != 1:
                raise RuntimeError(f"hf_async replica expected one worker, got {len(self.workers)}")
            node_id, visible_device = await self.workers[0].__ray_call__.remote(
                _ray_worker_location
            )
            name = _server_actor_name(self.replica_rank, self.is_teacher_model, self.name_suffix)
            backend = get_device_name()
            server = self.server_class.options(
                scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(node_id=node_id, soft=False),
                name=name,
                # Allow two interleaved pairs to rendezvous. Model calls remain serialized.
                # Replayed requests can forward in both directions. Permit the
                # peer to receive them while a caller awaits a reply. The
                # per-server lock still serializes all actual model calls.
                max_concurrency=(8 if backend == "cuda" and os.environ.get("JITTOR_VERL_REQUEST_SCHEDULE")
                                 else 4 if npu_pair_decode.enabled(backend, self.is_teacher_model)
                                 else self.max_concurrency),
                runtime_env=_rollout_actor_runtime_env(visible_device, backend),
            ).remote(payload=_server_init_payload(
                self.config,
                self.model_config,
                self.rollout_mode,
                self.replica_rank,
                str(visible_device),
                backend,
                is_teacher_model=self.is_teacher_model,
                teacher_name_suffix=self.name_suffix,
            ))
            self.servers = [server]
            self._server_handle = server
            self._server_address = name

    class _HFAsyncServerAdapter(BaseRollout):
        def __init__(self, config: RolloutConfig, model_config: HFModelConfig, device_mesh: DeviceMesh, replica_rank: int = -1):
            super().__init__(config, model_config, device_mesh)
            rank = int(os.environ["RANK"])
            rollout_world_size = int(self.config.tensor_model_parallel_size) * int(self.config.data_parallel_size) * int(self.config.pipeline_model_parallel_size)
            self.replica_rank = rank // rollout_world_size if replica_rank == -1 else int(replica_rank)
            self.rollout_rank = rank % rollout_world_size
            self.is_leader_rank = self.rollout_rank == 0
            self.server_handle = None

        def _server(self):
            import ray

            if not self.is_leader_rank:
                return None
            if self.server_handle is None:
                self.server_handle = ray.get_actor(f"hf_async_server_{self.replica_rank}_0")
            return self.server_handle

        async def resume(self, tags: list[str]):
            server = self._server()
            if server is not None:
                await server.wake_up.remote(tags=tags)

        async def release(self):
            server = self._server()
            if server is not None:
                await server.sleep.remote()

        async def update_weights(self, weights, global_steps: int = None, wire_format: str = "named_tensors", **kwargs):
            del kwargs
            if wire_format != "named_tensors":
                raise NotImplementedError("hf_async only supports named_tensors weight updates")
            server = self._server()
            if server is None:
                for _ in weights:
                    pass
                return
            from . import cuda_weight_transport
            peer = await server.begin_weight_update.remote()
            if cuda_weight_transport.can_send(peer):
                unknown = await cuda_weight_transport.send(server, weights, _weight_array)
            elif hasattr(server, "update_weights_batch"):
                unknown = await _send_weight_batches(server, weights)
            else:
                unknown = []
                for name, weight in weights:
                    if not await server.update_weight.remote(str(name), _weight_array(weight)):
                        unknown.append(str(name))
            if unknown:
                raise RuntimeError("HF async rollout rejected actor weights: " + ", ".join(unknown[:8]))
            await server.finish_weight_update.remote(global_steps=global_steps)

    _HFAsyncServer.generate = npu_pair_decode.build_generate(
        _HFAsyncServer.generate, _sample_npu, wait_seconds=0.15
    )
    HFAsyncServer = _HFAsyncServer
    HFAsyncReplica = _HFAsyncReplica
    HFAsyncServerAdapter = _HFAsyncServerAdapter
    _CLASSES_READY = True
    _CLASSES_BUILDING = False


@required_patch
def patch_rollout_base(module):
    if not enabled():
        return False
    require_version("verl", SUPPORTED_VERSIONS)
    _check_source(module, BASE_SOURCE_SHA256)
    _ensure_classes()
    current = module._ROLLOUT_REGISTRY
    key = (NAME, "async")
    fqdn = __name__ + ".HFAsyncServerAdapter"
    if current.get(key) == fqdn:
        return False
    if key in current:
        raise UnsupportedAdapterVersion("verl already owns rollout registry key " + repr(key))
    updated = dict(current)
    updated[key] = fqdn
    replace(module, "_ROLLOUT_REGISTRY", updated, current)
    return True


@required_patch
def patch_rollout_replica(module):
    if not enabled():
        return False
    require_version("verl", SUPPORTED_VERSIONS)
    _check_source(module, REPLICA_SOURCE_SHA256)
    if not _CLASSES_BUILDING:
        _ensure_classes()
    registry = module.RolloutReplicaRegistry
    existing = registry._registry.get(NAME)
    if existing is not None:
        if getattr(existing, "_jittor_hf_async_loader", False):
            return False
        raise UnsupportedAdapterVersion("verl already owns rollout replica registry key " + NAME)

    def load_hf_async():
        return HFAsyncReplica

    load_hf_async._jittor_hf_async_loader = True
    registry.register(NAME, load_hf_async)
    return True


def register(register_module_patch):
    if enabled():
        from . import flat_export
        flat_export.register(register_module_patch)
        register_module_patch("verl.workers.rollout.base", patch_rollout_base)
        register_module_patch("verl.workers.rollout.replica", patch_rollout_replica)
