"""Pinned standalone generation transport for the opt-in hf_async backend.

The upstream standalone CLI speaks HTTP; hf_async exposes a named Ray actor.
Only that private address namespace is dispatched here. Model generation and
sampling remain owned by the existing server.
"""
from functools import lru_cache, wraps
import hashlib
import inspect
from pathlib import Path
import re
import time
import uuid

from ._common import require_version, required_patch, replace, UnsupportedAdapterVersion
from .hf_async_rollout import enabled

SOURCE_SHA256 = "8c4cfe2462207e860f5fd7822ca613c0c49ba5add42732baaf2752948f2ae6bb"
_ADDRESS = re.compile(r"hf_async_server_[0-9]+_0\Z")
_SAMPLING = frozenset(("temperature", "top_p", "top_k", "max_tokens"))


@lru_cache(maxsize=1)
def _tokenizer(model_path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)


def _prompt_token_ids(tokenizer, messages):
    # Transformers may otherwise return BatchEncoding with mapping keys.
    prompt_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    if not isinstance(prompt_ids, list) or not prompt_ids or any(type(value) is not int or value < 0 for value in prompt_ids):
        raise TypeError("hf_async standalone requires one flat, nonempty list of token IDs")
    return prompt_ids


def _completion_reason(output, maximum):
    token_ids = output.token_ids
    fields = output.extra_fields
    reason = fields.get("finish_reason")
    if output.stop_reason != "completed" or reason not in ("stop", "length"):
        raise RuntimeError("hf_async server did not report its actual completion reason")
    if reason == "stop":
        if fields.get("termination") != "eos_token" or token_ids[-1] not in fields.get("eos_token_ids", ()):
            raise RuntimeError("hf_async EOS termination evidence is inconsistent")
    elif fields.get("termination") != "max_tokens" or len(token_ids) != maximum:
        raise RuntimeError("hf_async token-limit termination evidence is inconsistent")
    return reason


async def _submit_ray(server_address, request):
    import ray
    from openai.types.chat import ChatCompletion

    unknown = set(request) - {"model", "messages", "extra_headers"} - _SAMPLING
    if unknown or request.get("extra_headers"):
        raise NotImplementedError("hf_async standalone unsupported request fields: " + repr(sorted(unknown)))
    model_path = request.get("model")
    messages = request.get("messages")
    if not isinstance(model_path, str) or not model_path:
        raise ValueError("hf_async standalone requires a model path")
    if not isinstance(messages, list) or not messages or any(
        not isinstance(message, dict) or set(message) != {"role", "content"}
        or message["role"] not in ("system", "user", "assistant")
        or not isinstance(message["content"], str) for message in messages
    ):
        raise NotImplementedError("hf_async standalone supports text-only role/content messages")
    sampling = {key: request[key] for key in _SAMPLING if key in request}
    maximum = sampling.get("max_tokens")
    if type(maximum) is not int or maximum <= 0:
        raise ValueError("hf_async standalone requires positive integer max_tokens")
    tokenizer = _tokenizer(model_path)
    prompt_ids = _prompt_token_ids(tokenizer, messages)
    request_id = "chatcmpl-" + uuid.uuid4().hex
    output = await ray.get_actor(server_address).generate.remote(
        request_id=request_id, prompt_ids=prompt_ids, sampling_params=sampling)
    token_ids = output.token_ids
    if not isinstance(token_ids, list) or any(type(token) is not int for token in token_ids):
        raise TypeError("hf_async server did not return actual token IDs")
    if not token_ids or len(token_ids) > maximum:
        raise RuntimeError("hf_async server returned an invalid response length")
    reason = _completion_reason(output, maximum)
    if output.extra_fields.get("execution_evidence") is not None:
        import json
        print("JITTOR_VERL_STANDALONE_EXECUTION " + json.dumps({
            "request_id": request_id, "prompt_tokens": len(prompt_ids),
            "token_ids": token_ids, "finish_reason": reason,
            "eos_token_ids": output.extra_fields["eos_token_ids"],
            "actor": output.extra_fields["execution_evidence"],
        }, allow_nan=False), flush=True)
    return ChatCompletion(
        id=request_id, created=int(time.time()), model=model_path, object="chat.completion",
        choices=[{"index": 0, "finish_reason": reason,
                  "message": {"role": "assistant", "content": tokenizer.decode(token_ids, skip_special_tokens=True)}}],
        usage={"prompt_tokens": len(prompt_ids), "completion_tokens": len(token_ids),
               "total_tokens": len(prompt_ids) + len(token_ids)},
    )


@required_patch
def patch_generation_server(module):
    if not enabled():
        return False
    require_version("verl", frozenset(("0.9.1",)))
    filename = inspect.getsourcefile(module)
    if not filename or hashlib.sha256(Path(filename).read_bytes()).hexdigest() != SOURCE_SHA256:
        raise UnsupportedAdapterVersion("verl standalone generation source changed")
    original = module.submit_request
    if getattr(original, "_jittor_hf_async_standalone", False):
        return False
    if not inspect.iscoroutinefunction(original) or str(inspect.signature(original)) != "(server_address, **chat_complete_request)":
        raise UnsupportedAdapterVersion("verl standalone request signature changed")

    @wraps(original)
    async def submit_request(server_address, **chat_complete_request):
        if isinstance(server_address, str) and _ADDRESS.fullmatch(server_address):
            return await _submit_ray(server_address, chat_complete_request)
        return await original(server_address, **chat_complete_request)

    submit_request._jittor_hf_async_standalone = True
    replace(module, "submit_request", submit_request, original)
    return True


def register(register_module_patch):
    if enabled():
        register_module_patch("verl.trainer.main_generation_server", patch_generation_server)
