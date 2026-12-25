"""Pair compatible Qwen3.5 NPU rollouts without sharing RNG streams."""
import asyncio
from contextlib import ExitStack
from functools import wraps
import hashlib
import os


def enabled(backend, teacher=False):
    if backend != "npu" or teacher:
        return False
    flag = os.environ.get("JITTOR_VERL_NPU_PAIR_DECODE", "0")
    if flag not in {"0", "1"}:
        raise ValueError("JITTOR_VERL_NPU_PAIR_DECODE must be 0 or 1")
    return flag == "1" and os.environ.get("JITTOR_VERL_HF_ASYNC_USE_CACHE") == "1"


def last_logit(backend, teacher=False):
    if backend != "npu" or teacher:
        return False
    flag = os.environ.get("JITTOR_VERL_NPU_LAST_LOGIT", "0")
    if flag not in {"0", "1"}:
        raise ValueError("JITTOR_VERL_NPU_LAST_LOGIT must be 0 or 1")
    return flag == "1" and os.environ.get("JITTOR_VERL_HF_ASYNC_USE_CACHE") == "1"


def pack_conv_cache(cache):
    """Pack the private Qwen3.5 cache once, immediately after NPU prefill.

    A transposed prefill can leave the short time axis strided. Subsequent
    in-place convolution updates then issue one ACL copy per element.
    No cache object is shared between requests or exposed to the caller.
    """
    for layer in getattr(cache, "layers", ()):
        state = getattr(layer, "conv_states", None)
        if state is not None and not state.is_contiguous():
            layer.conv_states = state.contiguous()


def private_state_enabled(backend):
    if not enabled(backend):
        return False
    flag = os.environ.get("JITTOR_VERL_NPU_PRIVATE_STATES", "0")
    if flag not in ("0", "1"):
        raise ValueError("JITTOR_VERL_NPU_PRIVATE_STATES must be 0 or 1")
    return flag == "1"


def _advance_conv(layer):
    def update(hidden_states, conv_state, weight, bias=None, activation=None):
        import torch
        from torch.nn import functional as F

        if (conv_state is not layer.conv_states or conv_state.device.type != "npu"
                or hidden_states.shape[-1] != 1 or conv_state.dtype != weight.dtype
                or conv_state.shape[-1] != weight.shape[-1]):
            raise RuntimeError("Unexpected eager Qwen3.5 decode convolution layout")
        joined = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
        layer.conv_states = joined[:, :, -conv_state.shape[-1]:].contiguous()
        out = F.conv1d(joined, weight.unsqueeze(1), bias, padding=0, groups=hidden_states.shape[1])
        return F.silu(out[:, :, -1:]).to(hidden_states.dtype)
    return update


def _advance_recurrent(layers, cls):
    def update(recurrent_states, layer_idx):
        layer = layers[layer_idx]
        if type(layer) is not cls or not layer.is_recurrent_states_initialized:
            raise RuntimeError("Expected initialized Qwen3.5 linear attention")
        old = layer.recurrent_states
        if (old.device.type != "npu" or old.device != recurrent_states.device
                or old.shape != recurrent_states.shape):
            raise RuntimeError("Unexpected Qwen3.5 recurrent state layout")
        layer.recurrent_states = recurrent_states.to(dtype=old.dtype).contiguous()
        return layer.recurrent_states
    return update


def _bind_private_states(stack, model, cache, torch_api, dynamic, linear):
    """All caches and callbacks are exclusive to one locked, eager inference batch."""
    if (type(cache) is not dynamic or cache.offloading or torch_api.is_grad_enabled()
            or model.training or "update_recurrent_state" in vars(cache)):
        raise RuntimeError("Private states require an eager inference-only dynamic cache")
    blocks = {}
    for module in model.modules():
        if "causal_conv1d_update" not in vars(module):
            continue
        original = module.causal_conv1d_update
        if (getattr(original, "__name__", "") != "torch_causal_conv1d_update"
                or module.layer_idx in blocks or module.training):
            raise RuntimeError("Expected the eager Qwen3.5 convolution update")
        blocks[module.layer_idx] = module
    layers = cache.layers
    if not blocks or set(blocks) != {i for i, layer in enumerate(layers) if type(layer) is linear}:
        raise RuntimeError("Qwen3.5 cache and decoder layers disagree")
    cache.update_recurrent_state = _advance_recurrent(layers, linear)
    stack.callback(delattr, cache, "update_recurrent_state")
    for index, block in blocks.items():
        stack.callback(setattr, block, "causal_conv1d_update", block.causal_conv1d_update)
        block.causal_conv1d_update = _advance_conv(layers[index])
    print(f"JITTOR_VERL_NPU_PRIVATE_STATES layers={len(blocks)}", flush=True)


class Request:
    def __init__(self, request_id, prompt_ids, sampling_params, max_tokens):
        self.request_id = request_id
        self.prompt_ids = [int(x) for x in prompt_ids]
        self.max_tokens = max_tokens
        self.logprobs = bool(sampling_params.get("logprobs", False))
        self.tokens = []
        self.probabilities = []
        self.finished = False

    def seed_rng(self, rank, numpy):
        seed = hashlib.sha256((str(self.request_id) + ":" + str(rank)).encode()).digest()[:8]
        self.rng = numpy.random.default_rng(int.from_bytes(seed, "little"))


def generate_batch(server, requests, sample_npu):
    import numpy as np
    import torch

    for request in requests:
        request.seed_rng(server.replica_rank, np)
    rows = [request.prompt_ids for request in requests]
    past = None
    private = private_state_enabled(server.backend)
    with torch.no_grad(), ExitStack() as stack:
        for _ in range(requests[0].max_tokens):
            tokens = torch.tensor(rows, dtype=torch.long, device=server.device)
            args = {"past_key_values": past} if past is not None else {}
            output = server.model(input_ids=tokens, use_cache=True, logits_to_keep=1, **args)
            past = output.past_key_values
            if past is None:
                raise RuntimeError("NPU batched rollout requires a key/value cache")
            if not args:
                pack_conv_cache(past)
                if private:
                    from transformers.cache_utils import DynamicCache, LinearAttentionLayer
                    _bind_private_states(stack, server.model, past, torch, DynamicCache, LinearAttentionLayer)
            for index, request in enumerate(requests):
                if request.finished:
                    continue
                logits = output.logits[index, -1].float().detach()
                token, log_prob = sample_npu(logits, 1.0, -1, 1.0, float(request.rng.random()))
                request.tokens.append(token)
                request.probabilities.append(log_prob)
                request.finished = token in server._stop_ids
            if all(request.finished for request in requests):
                break
            rows = [[request.tokens[-1]] for request in requests]
            del output

    print(f"JITTOR_VERL_NPU_DECODE batch={len(requests)} prompt={len(requests[0].prompt_ids)}", flush=True)
    return finalize(server, requests)


def finalize(server, requests):
    from verl.workers.rollout.replica import TokenOutput
    from .cuda_evidence import record_completed_rollout

    results = []
    for request in requests:
        print(f"JITTOR_VERL_HF_ASYNC_GENERATE_OK request={request.request_id} "
              f"prompt_tokens={len(request.prompt_ids)} response_tokens={len(request.tokens)}",
              flush=True)
        output = TokenOutput(
            token_ids=request.tokens,
            log_probs=request.probabilities if request.logprobs else None,
            stop_reason="completed",
            num_preempted=0,
            extra_fields={"global_steps":server.global_steps,
                          "finish_reason":"stop" if request.finished else "length",
                          "termination":"eos_token" if request.finished else "max_tokens",
                          "eos_token_ids":sorted(server._eos_ids),"execution_evidence":None},
        )
        results.append(record_completed_rollout(output, request_id=request.request_id,
                       prompt_tokens=len(request.prompt_ids), replica_rank=server.replica_rank))
    return results


def build_generate(original, sample_npu, wait_seconds=0.05):
    """One rendezvous per shape. Only the owner executes the synchronous model."""
    @wraps(original)
    async def generate(self, request_id, prompt_ids, sampling_params, **kwargs):
        if (not enabled(self.backend, self.is_teacher_model) or self.profiler is not None
                or getattr(self.model.config, "model_type", None) != "qwen3_5"
                or sampling_params.get("prompt_logprobs") is not None
                or not prompt_ids):
            return await original(self, request_id, prompt_ids, sampling_params, **kwargs)
        limit = int(sampling_params.get("max_tokens", sampling_params.get(
            "max_new_tokens", self.config["response_length"])))
        if (limit < 1 or float(sampling_params.get("temperature", 1.0)) != 1.0
                or int(sampling_params.get("top_k", -1)) != -1
                or float(sampling_params.get("top_p", 1.0)) != 1.0):
            return await original(self, request_id, prompt_ids, sampling_params, **kwargs)
        if self._rejecting or not self._model_resident or getattr(self, "_updating", False):
            raise RuntimeError("HF async rollout is paused or sleeping")
        request = Request(request_id, prompt_ids, sampling_params, limit)
        step = self.global_steps, getattr(self, "_weight_generation", 0)
        key = (step, len(prompt_ids), limit)
        if not hasattr(self, "_npu_pending_pairs"):
            self._npu_pending_pairs = {}
        pending = self._npu_pending_pairs
        partner = pending.pop(key, None)
        if partner is not None:
            requests, ready, result = partner
            requests.append(request)
            ready.set()
            return await result
        requests = [request]
        ready = asyncio.Event()
        result = asyncio.get_running_loop().create_future()
        ticket = (requests, ready, result)
        pending[key] = ticket
        try:
            async with self._lock:
                if not ready.is_set():
                    try:
                        await asyncio.wait_for(ready.wait(), timeout=wait_seconds)
                    except asyncio.TimeoutError:
                        pass
                if self._rejecting or not self._model_resident:
                    raise RuntimeError("HF async rollout is paused or sleeping")
                if step != (self.global_steps, getattr(self, "_weight_generation", 0)) or getattr(self, "_updating", False):
                    raise RuntimeError("rollout weights changed while waiting for a partner")
                if result.cancelled():
                    requests = requests[:1]
                outputs = generate_batch(self, requests, sample_npu)
                if len(outputs) == 2:
                    result.set_result(outputs[1])
                return outputs[0]
        except asyncio.CancelledError:
            result.cancel()
            raise
        except Exception as error:
            if len(requests) == 2 and not result.done():
                result.set_exception(error)
            raise
        finally:
            if pending.get(key) is ticket:
                del pending[key]
    return generate
