"""Opt-in single-request CUDA decode for the dense Qwen2.5 0.5B actor."""
import os
from types import SimpleNamespace


def enabled(server, cache_enabled, prompt_request):
    value = os.environ.get("JITTOR_VERL_CUDA_GQA_DECODE", "0")
    if value not in ("0", "1"):
        raise ValueError("JITTOR_VERL_CUDA_GQA_DECODE must be 0 or 1")
    if value == "0":
        return False
    if (server.backend != "cuda" or not cache_enabled or server.is_teacher_model
            or prompt_request is not None):
        raise ValueError("cached CUDA decode requires an inference actor and no prompt scores")
    return True


def _layers(model):
    config = model.config
    if (config.model_type != "qwen2" or config.hidden_size != 896
            or config.num_hidden_layers != 24 or config.intermediate_size != 4864
            or config.num_attention_heads != 14 or config.num_key_value_heads != 2
            or config.hidden_act != "silu" or config.rms_norm_eps != 1e-6
            or getattr(config, "use_sliding_window", False)
            or len(model.model.layers) != 24):
        raise ValueError("CUDA decoder requires full-context dense Qwen2.5-0.5B")
    import jittor as jt
    plans = []
    for layer in model.model.layers:
        attn, mlp = layer.self_attn, layer.mlp
        if (attn.scaling != 0.125 or any(p.bias is not None for p in
                (attn.o_proj, mlp.up_proj, mlp.gate_proj, mlp.down_proj))):
            raise ValueError("unsupported attention scaling or projection bias")
        plans.append(jt.nn.prepare_cached_gqa_896((
            layer.input_layernorm.weight, attn.q_proj.weight, attn.q_proj.bias,
            attn.k_proj.weight, attn.k_proj.bias, attn.v_proj.weight, attn.v_proj.bias,
            attn.o_proj.weight, layer.post_attention_layernorm.weight,
            mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)))
    return plans


def forward(server, inputs):
    import torch

    model = server.model
    if torch.is_grad_enabled() or model.training or getattr(server, "_updating", False):
        raise RuntimeError("cached decode requires frozen inference weights")
    previous = inputs.get("past_key_values")
    generation = (id(model), getattr(server, "_weight_generation", 0), server.global_steps)
    if previous is None:
        if getattr(server, "_gqa_generation", None) != generation:
            server._gqa_layers = _layers(model)
            server._gqa_generation = generation
        return model(**inputs, logits_to_keep=1)
    if generation != server._gqa_generation or tuple(inputs["input_ids"].shape) != (1, 1):
        raise RuntimeError("stale cached decode or unexpected token batch")
    if isinstance(previous, tuple):
        version, length, kv, reference = previous
        if version != generation:
            raise RuntimeError("cached keys belong to a different actor version")
    else:
        kv = [(layer.keys.contiguous(), layer.values.contiguous()) for layer in previous.layers]
        length = int(kv[0][0].shape[-2])
        reference = previous if getattr(server, "_gqa_checks", 0) < 4 else None
    if len(kv) != len(server._gqa_layers) or not 0 < length < 1280:
        raise ValueError("unexpected layer count or context length")
    x = model.model.embed_tokens(inputs["input_ids"]).contiguous()
    pos = torch.tensor([[length]], device=server.device, dtype=torch.long)
    cos, sin = model.model.rotary_emb(x, pos)
    cos, sin = cos.contiguous(), sin.contiguous()
    updated = []
    for plan, (keys, values) in zip(server._gqa_layers, kv):
        if int(keys.shape[2]) != length:
            raise ValueError("inconsistent cached positions")
        x, keys, values = plan(x, cos, sin, keys, values)
        updated.append((keys, values))
    logits = model.lm_head(model.model.norm(x))
    if reference is not None:
        import numpy as np
        original = model(input_ids=inputs["input_ids"], past_key_values=reference,
                         use_cache=True, logits_to_keep=1)
        actual = logits.float().detach().cpu().numpy().copy().ravel()
        expected = original.logits.float().detach().cpu().numpy().copy().ravel()
        error = np.linalg.norm(actual - expected) / max(1e-8, np.linalg.norm(expected))
        if not np.isfinite(error) or error > 0.01:
            raise RuntimeError(f"cached CUDA decode relative L2 error {error}")
        server._gqa_checks = getattr(server, "_gqa_checks", 0) + 1
        print(f"CUDA_GQA_CHECK rank={server.replica_rank} length={length} rel_l2={error:.7g} "
              f"top1={actual.argmax()},{expected.argmax()}", flush=True)
        reference = original.past_key_values if server._gqa_checks < 4 else None
    return SimpleNamespace(logits=logits,
                           past_key_values=(generation, length + 1, updated, reference))
