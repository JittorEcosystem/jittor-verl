"""Offline private-policy contracts; fixture has no model or tensor compute."""
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types
import weakref
import pytest


@pytest.fixture
def engine_fixture(monkeypatch, tmp_path):
    policy = importlib.import_module('jittor_verl.grpo_fp16_policy')
    # Stand-in loaded package owner for this offline fixture; no real verl
    # import or model execution belongs to this policy-control test.
    imported_verl = types.ModuleType('verl')
    imported_verl.__version__ = '0.9.1'
    monkeypatch.setitem(sys.modules, 'verl', imported_verl)
    source = """class FSDPEngine:
    def _build_model_optimizer(self, value=7):
        self.calls += 1
        if self.fail:
            raise RuntimeError('original builder failed')
        self._autocast_dtype = self.requested_dtype
        return value
"""
    path = tmp_path/'fixture_engine.py'
    path.write_text(source)
    module = types.ModuleType(policy.ENGINE)
    module.__file__ = str(path)
    module.torch = types.SimpleNamespace(float16='FP16')
    exec(compile(source,str(path),'exec'), vars(module))
    monkeypatch.setattr(policy, 'ENGINE_SHA', hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(policy, '_INSTALLED', weakref.WeakKeyDictionary())
    monkeypatch.setenv(policy.FLAG, '1')
    monkeypatch.setenv('JITTOR_VERL_EXECUTION_EVIDENCE_DIR', str(tmp_path/'events'))
    monkeypatch.delenv('JITTOR_VERL_GRPO_INITIAL_SCALE', raising=False)
    api = types.ModuleType('jittor.compat.module_patcher')
    patches=[]
    def patch_method(owner,name,replacement,expected):
        assert vars(owner)[name] is expected
        patches.append((owner,name,expected,replacement))
        setattr(owner,name,replacement)
    api.patch_method=patch_method
    monkeypatch.setitem(sys.modules,api.__name__,api)
    item=module.FSDPEngine()
    item.calls=0
    item.fail=False
    item.requested_dtype='FP16'
    item.scaler=object()
    item.optimizer=object()
    item.parameters=[object(),object()]
    return policy,module,item,patches,tmp_path


def test_private_None_policy_runs_original_once_and_keeps_optimizer_parameters(engine_fixture):
    policy,module,item,patches,root=engine_fixture
    original_optimizer=item.optimizer
    parameters=item.parameters
    assert policy.patch_engine(module) is True
    assert item._build_model_optimizer(41)==41
    assert item.calls==1 and item.scaler is None
    assert item.optimizer is original_optimizer and item.parameters is parameters
    assert item._autocast_dtype=='FP16' and len(patches)==1
    rows=[json.loads(s)for p in(root/'events').glob('*.jsonl')for s in p.read_text().splitlines()]
    assert len(rows)==1 and rows[0]['policy']=='UNSCALED_FP16'
    assert rows[0]['original_finite_norm_step_branch'] is True
    assert rows[0]['dynamic_AMP_supported_claim'] is False


def test_private_policy_install_is_idempotent(engine_fixture):
    policy,module,item,patches,_=engine_fixture
    assert policy.patch_engine(module) is True
    installed=module.FSDPEngine._build_model_optimizer
    assert policy.patch_engine(module) is False
    assert module.FSDPEngine._build_model_optimizer is installed and len(patches)==1


def test_original_builder_error_propagates_before_policy_mutation(engine_fixture):
    policy,module,item,_,root=engine_fixture
    scaler=item.scaler
    item.fail=True
    policy.patch_engine(module)
    with pytest.raises(RuntimeError,match='original builder failed'):item._build_model_optimizer()
    assert item.calls==1 and item.scaler is scaler
    assert not(root/'events').exists()


def test_non_FP16_request_rejects_before_disabling_original_scaler(engine_fixture):
    policy,module,item,_,_=engine_fixture
    scaler=item.scaler
    item.requested_dtype='FP32'
    policy.patch_engine(module)
    with pytest.raises(ValueError,match='actual FP16'):item._build_model_optimizer()
    assert item.calls==1 and item.scaler is scaler


def test_changed_engine_file_is_not_patched(engine_fixture):
    policy,module,item,patches,_=engine_fixture
    Path(module.__file__).write_text(Path(module.__file__).read_text()+'# changed\n')
    with pytest.raises(policy.UnsupportedAdapterVersion,match='source changed'):policy.patch_engine(module)
    assert not patches and item.calls==0


def test_changed_runtime_builder_is_not_patched(engine_fixture):
    policy,module,item,patches,_=engine_fixture
    exec('def altered(self): return 99',vars(module))
    module.FSDPEngine._build_model_optimizer=module.altered
    with pytest.raises(policy.UnsupportedAdapterVersion,match='runtime code changed'):policy.patch_engine(module)
    assert not patches and item.calls==0


def test_unscaled_and_explicit_scaling_are_exclusive(engine_fixture,monkeypatch):
    policy,_,_,_,_=engine_fixture
    monkeypatch.setenv('JITTOR_VERL_GRPO_INITIAL_SCALE','1')
    with pytest.raises(ValueError,match='mutually exclusive'):policy.register(lambda *args:None)


def test_disabled_policy_registers_no_hook(engine_fixture,monkeypatch):
    policy,_,_,_,_=engine_fixture
    monkeypatch.setenv(policy.FLAG,'0')
    hooks=[]
    policy.register(lambda *args:hooks.append(args))
    assert hooks==[]


def test_reference_without_optimizer_keeps_original_dtype_and_scaler(engine_fixture):
    policy,module,item,_,root=engine_fixture
    scaler=item.scaler
    item.optimizer=None
    item.requested_dtype='BF16'
    policy.patch_engine(module)
    assert item._build_model_optimizer(51)==51
    assert item.calls==1 and item.scaler is scaler and item._autocast_dtype=='BF16'
    rows=[json.loads(line)for p in(root/'events').glob('*.jsonl')for line in p.read_text().splitlines()]
    assert rows[0]['policy']=='REFERENCE_ORIGINAL'
    assert rows[0]['original_scaler_preserved'] is True
    assert rows[0]['unscaled_training_applied'] is False


# R48 FP32-g affected-only HOST contracts
QWEN_ORIGINAL_SOURCE = '# Copyright 2024 Bytedance Ltd. and/or its affiliates\n#\n# Licensed under the Apache License, Version 2.0 (the "License");\n# you may not use this file except in compliance with the License.\n# You may obtain a copy of the License at\n#\n#     http://www.apache.org/licenses/LICENSE-2.0\n#\n# Unless required by applicable law or agreed to in writing, software\n# distributed under the License is distributed on an "AS IS" BASIS,\n# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n# See the License for the specific language governing permissions and\n# limitations under the License.\n\nimport logging\nimport os\nfrom dataclasses import dataclass\nfrom importlib import import_module\nfrom inspect import signature\nfrom typing import Optional\n\nimport torch\nimport torch.distributed as dist\nimport torch.nn.functional as F\nfrom torch.distributed.tensor import DTensor\nfrom transformers.models.qwen3_5.modeling_qwen3_5 import (\n    Qwen3_5CausalLMOutputWithPast,\n    Qwen3_5ForConditionalGeneration,\n)\n\nfrom verl.utils.ulysses import (\n    get_ulysses_sequence_parallel_group,\n    get_ulysses_sequence_parallel_world_size,\n    ulysses_pad_and_slice_inputs,\n)\n\nlogger = logging.getLogger(__file__)\nlogger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))\n\n\ndef _call_accepts_kwarg(fn, name: str) -> bool:\n    params = signature(fn).parameters\n    return name in params or any(param.kind == param.VAR_KEYWORD for param in params.values())\n\n\ndef _prepare_packed_seq_idx(cu_seqlens: torch.LongTensor, cu_seqlens_cpu: Optional[torch.LongTensor]):\n    try:\n        from fla.ops.utils import prepare_sequence_ids\n\n        return prepare_sequence_ids(cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu).to(torch.int32).unsqueeze(0)\n    except Exception:\n        offsets = (cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.detach().cpu()).tolist()\n        seq_idx = [\n            torch.full((end - start,), i, device=cu_seqlens.device, dtype=torch.int32)\n            for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True))\n        ]\n        return torch.cat(seq_idx, dim=0).unsqueeze(0)\n\n\ndef _split_packed_args(\n    cu_seqlens: torch.LongTensor,\n    tensors: tuple[torch.Tensor, ...],\n    cu_seqlens_cpu: Optional[torch.LongTensor] = None,\n    dim: int = 1,\n):\n    offsets = (cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.detach().cpu()).tolist()\n    for start, end in zip(offsets[:-1], offsets[1:], strict=True):\n        chunks = []\n        for tensor in tensors:\n            split_dim = dim if dim >= 0 else tensor.ndim + dim\n            slices = [slice(None)] * tensor.ndim\n            slices[split_dim] = slice(start, end)\n            chunks.append(tensor[tuple(slices)])\n        yield tuple(chunks)\n\n\nclass _ConvPrefixExchange(torch.autograd.Function):\n    @staticmethod\n    def forward(ctx, tails: torch.Tensor, group: dist.ProcessGroup):\n        from fla.ops.cp.comm import conv_cp_send_recv_fwd\n\n        ctx.group = group\n        return conv_cp_send_recv_fwd(tails.contiguous(), group)\n\n    @staticmethod\n    def backward(ctx, grad_prefix: torch.Tensor):\n        from fla.ops.cp.comm import conv_cp_send_recv_bwd\n\n        return conv_cp_send_recv_bwd(grad_prefix.contiguous(), ctx.group), None\n\n\ndef _build_fla_cp_context(\n    cu_seqlens: torch.LongTensor,\n    cu_seqlens_cpu: Optional[torch.LongTensor],\n    conv_kernel_size: int,\n):\n    group = get_ulysses_sequence_parallel_group()\n    if group is None:\n        return None\n    from fla.ops.cp.context import build_cp_context\n\n    return build_cp_context(\n        cu_seqlens=cu_seqlens,\n        cu_seqlens_cpu=cu_seqlens_cpu,\n        group=group,\n        conv1d_kernel_size=conv_kernel_size,\n    )\n\n\ndef _prepend_cp_conv_prefix(mixed_qkv: torch.Tensor, cp_context) -> tuple[torch.Tensor, int]:\n    prefix_len = max(int(cp_context.conv1d_kernel_size or 0) - 1, 0)\n    if prefix_len == 0:\n        return mixed_qkv, 0\n\n    if mixed_qkv.shape[-1] >= prefix_len:\n        tails = mixed_qkv[..., -prefix_len:]\n    else:\n        tails = F.pad(mixed_qkv, (prefix_len - mixed_qkv.shape[-1], 0))\n\n    prefix = _ConvPrefixExchange.apply(tails, cp_context.group)\n    valid_prefix_len = min(prefix_len, int(cp_context.pre_num_conv_tokens or 0))\n    if valid_prefix_len < prefix_len:\n        prefix = prefix.clone()\n        prefix[..., : prefix_len - valid_prefix_len] = 0\n    return torch.cat((prefix, mixed_qkv), dim=-1), prefix_len\n\n\ndef _as_channel_last_conv1d_input(x: torch.Tensor) -> torch.Tensor:\n    if x.stride(1) == 1:\n        return x\n    return x.transpose(1, 2).contiguous().transpose(1, 2)\n\n\ndef _prepare_cp_conv_seq_idx(\n    cu_seqlens: torch.LongTensor,\n    cu_seqlens_cpu: Optional[torch.LongTensor],\n    prefix_len: int,\n):\n    seq_idx = _prepare_packed_seq_idx(cu_seqlens, cu_seqlens_cpu)\n    if prefix_len == 0:\n        return seq_idx\n    prefix_idx = seq_idx[:, :1].expand(seq_idx.shape[0], prefix_len)\n    return torch.cat((prefix_idx, seq_idx), dim=1)\n\n\ndef _packed_causal_conv1d_fallback(\n    self,\n    mixed_qkv: torch.Tensor,\n    cu_seqlens: torch.LongTensor,\n    cu_seqlens_cpu: Optional[torch.LongTensor] = None,\n):\n    outputs = []\n    for (segment,) in _split_packed_args(cu_seqlens, (mixed_qkv,), cu_seqlens_cpu=cu_seqlens_cpu, dim=2):\n        outputs.append(F.silu(self.conv1d(segment)[:, :, : segment.shape[-1]]))\n    return torch.cat(outputs, dim=-1)\n\n\ndef _packed_chunk_gated_delta_rule(self, query, key, value, g, beta, cu_seqlens, cu_seqlens_cpu, cp_context=None):\n    kwargs = {\n        "g": g,\n        "beta": beta,\n        "initial_state": None,\n        "output_final_state": False,\n        "use_qk_l2norm_in_kernel": True,\n    }\n    if cu_seqlens is None:\n        return self.chunk_gated_delta_rule(query, key, value, **kwargs)\n\n    if cp_context is not None:\n        if not _call_accepts_kwarg(self.chunk_gated_delta_rule, "cp_context"):\n            raise NotImplementedError("Qwen3.5 Ulysses SP requires FLA chunk_gated_delta_rule cp_context support.")\n        kwargs["cp_context"] = cp_context\n        return self.chunk_gated_delta_rule(query, key, value, **kwargs)\n\n    if _call_accepts_kwarg(self.chunk_gated_delta_rule, "cu_seqlens"):\n        kwargs["cu_seqlens"] = cu_seqlens\n        if _call_accepts_kwarg(self.chunk_gated_delta_rule, "cu_seqlens_cpu"):\n            kwargs["cu_seqlens_cpu"] = cu_seqlens_cpu\n        return self.chunk_gated_delta_rule(query, key, value, **kwargs)\n\n    outputs = []\n    for q_i, k_i, v_i, g_i, beta_i in _split_packed_args(\n        cu_seqlens, (query, key, value, g, beta), cu_seqlens_cpu=cu_seqlens_cpu\n    ):\n        split_kwargs = dict(kwargs)\n        split_kwargs["g"] = g_i\n        split_kwargs["beta"] = beta_i\n        out_i, _ = self.chunk_gated_delta_rule(q_i, k_i, v_i, **split_kwargs)\n        outputs.append(out_i)\n    return torch.cat(outputs, dim=1), None\n\n\ndef qwen3_5_gated_delta_net_forward(\n    self,\n    hidden_states: torch.Tensor,\n    cache_params=None,\n    attention_mask: Optional[torch.Tensor] = None,\n    cu_seqlens: Optional[torch.LongTensor] = None,\n    cu_seqlens_cpu: Optional[torch.LongTensor] = None,\n):\n    if cu_seqlens is not None and cache_params is not None:\n        raise NotImplementedError("Packed Qwen3.5 linear attention does not support cached forward.")\n\n    module = import_module(self.__class__.__module__)\n    hidden_states = module.apply_mask_to_padding_states(hidden_states, attention_mask)\n\n    batch_size, seq_len, _ = hidden_states.shape\n    cp_context = None\n    model_cu_seqlens = cu_seqlens\n    model_cu_seqlens_cpu = cu_seqlens_cpu\n    if cu_seqlens is not None:\n        if batch_size != 1:\n            raise ValueError("Packed Qwen3.5 linear attention expects batch size 1.")\n        total_seq_len = int(cu_seqlens[-1].item())\n        ulysses_sp_size = get_ulysses_sequence_parallel_world_size()\n        if total_seq_len != seq_len:\n            if (\n                ulysses_sp_size <= 1\n                or total_seq_len % ulysses_sp_size != 0\n                or seq_len != total_seq_len // ulysses_sp_size\n            ):\n                raise ValueError(f"Packed cu_seqlens end {total_seq_len} does not match seq_len {seq_len}.")\n            cp_context = _build_fla_cp_context(cu_seqlens, cu_seqlens_cpu, self.conv_kernel_size)\n            model_cu_seqlens = cp_context.cu_seqlens\n            model_cu_seqlens_cpu = cp_context.cu_seqlens_cpu\n\n    use_precomputed_states = cache_params is not None and cache_params.has_previous_state and seq_len == 1\n    if cache_params is not None:\n        conv_state = cache_params.conv_states[self.layer_idx]\n        recurrent_state = cache_params.recurrent_states[self.layer_idx]\n\n    mixed_qkv = self.in_proj_qkv(hidden_states)\n    mixed_qkv = mixed_qkv.transpose(1, 2)\n\n    z = self.in_proj_z(hidden_states)\n    z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)\n\n    b = self.in_proj_b(hidden_states)\n    a = self.in_proj_a(hidden_states)\n\n    if use_precomputed_states:\n        mixed_qkv = self.causal_conv1d_update(\n            mixed_qkv,\n            conv_state,\n            self.conv1d.weight.squeeze(1),\n            self.conv1d.bias,\n            self.activation,\n        )\n    else:\n        if cache_params is not None:\n            conv_state = F.pad(mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0))\n            cache_params.conv_states[self.layer_idx] = conv_state\n        if self.causal_conv1d_fn is not None:\n            conv_prefix_len = 0\n            conv_input = mixed_qkv\n            if cp_context is not None:\n                conv_input, conv_prefix_len = _prepend_cp_conv_prefix(mixed_qkv, cp_context)\n            if model_cu_seqlens is not None:\n                conv_input = _as_channel_last_conv1d_input(conv_input)\n            seq_idx = (\n                _prepare_cp_conv_seq_idx(model_cu_seqlens, model_cu_seqlens_cpu, conv_prefix_len)\n                if model_cu_seqlens is not None\n                else None\n            )\n            conv_output = self.causal_conv1d_fn(\n                x=conv_input,\n                weight=self.conv1d.weight.squeeze(1),\n                bias=self.conv1d.bias,\n                activation=self.activation,\n                seq_idx=seq_idx,\n            )\n            mixed_qkv = conv_output[..., conv_prefix_len:] if conv_prefix_len else conv_output\n        elif model_cu_seqlens is not None:\n            if cp_context is not None:\n                mixed_qkv, conv_prefix_len = _prepend_cp_conv_prefix(mixed_qkv, cp_context)\n                model_cu_seqlens = model_cu_seqlens + conv_prefix_len\n                model_cu_seqlens[0] = 0\n                if model_cu_seqlens_cpu is not None:\n                    model_cu_seqlens_cpu = model_cu_seqlens_cpu + conv_prefix_len\n                    model_cu_seqlens_cpu[0] = 0\n                mixed_qkv = _packed_causal_conv1d_fallback(self, mixed_qkv, model_cu_seqlens, model_cu_seqlens_cpu)[\n                    ..., conv_prefix_len:\n                ]\n            else:\n                mixed_qkv = _packed_causal_conv1d_fallback(self, mixed_qkv, model_cu_seqlens, model_cu_seqlens_cpu)\n        else:\n            mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])\n\n    mixed_qkv = mixed_qkv.transpose(1, 2)\n    query, key, value = torch.split(\n        mixed_qkv,\n        [\n            self.key_dim,\n            self.key_dim,\n            self.value_dim,\n        ],\n        dim=-1,\n    )\n\n    query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)\n    key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)\n    value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)\n\n    beta = b.sigmoid()\n    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)\n    if self.num_v_heads // self.num_k_heads > 1:\n        query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)\n        key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)\n\n    if not use_precomputed_states:\n        core_attn_out, last_recurrent_state = _packed_chunk_gated_delta_rule(\n            self, query, key, value, g, beta, model_cu_seqlens, model_cu_seqlens_cpu, cp_context\n        )\n    else:\n        core_attn_out, last_recurrent_state = self.recurrent_gated_delta_rule(\n            query,\n            key,\n            value,\n            g=g,\n            beta=beta,\n            initial_state=recurrent_state,\n            output_final_state=cache_params is not None,\n            use_qk_l2norm_in_kernel=True,\n        )\n\n    if cache_params is not None:\n        cache_params.recurrent_states[self.layer_idx] = last_recurrent_state\n\n    core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)\n    z = z.reshape(-1, self.head_v_dim)\n    core_attn_out = self.norm(core_attn_out, z)\n    core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)\n\n    output = self.out_proj(core_attn_out)\n    return output\n\n\ndef qwen3_5_decoder_layer_forward(\n    self,\n    hidden_states: torch.Tensor,\n    position_embeddings: tuple[torch.Tensor, torch.Tensor],\n    attention_mask: Optional[torch.Tensor] = None,\n    position_ids: Optional[torch.LongTensor] = None,\n    past_key_values=None,\n    **kwargs,\n):\n    cu_seqlens = kwargs.pop("cu_seqlens", None)\n    cu_seqlens_cpu = kwargs.pop("cu_seqlens_cpu", None)\n    residual = hidden_states\n\n    hidden_states = self.input_layernorm(hidden_states)\n\n    if self.layer_type == "linear_attention":\n        hidden_states = self.linear_attn(\n            hidden_states=hidden_states,\n            cache_params=past_key_values,\n            attention_mask=attention_mask,\n            cu_seqlens=cu_seqlens,\n            cu_seqlens_cpu=cu_seqlens_cpu,\n        )\n    elif self.layer_type == "full_attention":\n        hidden_states, _ = self.self_attn(\n            hidden_states=hidden_states,\n            attention_mask=attention_mask,\n            position_ids=position_ids,\n            past_key_values=past_key_values,\n            position_embeddings=position_embeddings,\n            **kwargs,\n        )\n\n    hidden_states = residual + hidden_states\n\n    residual = hidden_states\n    hidden_states = self.post_attention_layernorm(hidden_states)\n    hidden_states = self.mlp(hidden_states)\n    if isinstance(hidden_states, tuple):\n        hidden_states, _ = hidden_states\n    hidden_states = residual + hidden_states\n\n    return hidden_states\n\n\ndef fast_pos_embed_interpolate(self, grid_thw):\n    grid_thw_list = grid_thw.tolist()\n    grid_ts = [row[0] for row in grid_thw_list]\n    grid_hs = [row[1] for row in grid_thw_list]\n    grid_ws = [row[2] for row in grid_thw_list]\n    # Modification: # Get device from grid_thw to avoid self.pos_embed being on CPU when FSDP2 enables cpu_offload\n    device = grid_thw.device\n\n    idx_list = [[] for _ in range(4)]\n    weight_list = [[] for _ in range(4)]\n\n    for t, h, w in grid_thw_list:\n        h_idxs = torch.linspace(0, self.num_grid_per_side - 1, h)\n        w_idxs = torch.linspace(0, self.num_grid_per_side - 1, w)\n\n        h_idxs_floor = h_idxs.int()\n        w_idxs_floor = w_idxs.int()\n        h_idxs_ceil = (h_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)\n        w_idxs_ceil = (w_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)\n\n        dh = h_idxs - h_idxs_floor\n        dw = w_idxs - w_idxs_floor\n\n        base_h = h_idxs_floor * self.num_grid_per_side\n        base_h_ceil = h_idxs_ceil * self.num_grid_per_side\n\n        indices = [\n            (base_h[None].T + w_idxs_floor[None]).flatten(),\n            (base_h[None].T + w_idxs_ceil[None]).flatten(),\n            (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),\n            (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),\n        ]\n\n        weights = [\n            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),\n            ((1 - dh)[None].T * dw[None]).flatten(),\n            (dh[None].T * (1 - dw)[None]).flatten(),\n            (dh[None].T * dw[None]).flatten(),\n        ]\n\n        for i in range(4):\n            idx_list[i].extend(indices[i].tolist())\n            weight_list[i].extend(weights[i].tolist())\n\n    idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=device)\n    weight_tensor = torch.tensor(weight_list, dtype=self.pos_embed.weight.dtype, device=device)\n    pos_embeds = self.pos_embed(idx_tensor).to(device) * weight_tensor[:, :, None]\n    patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]\n\n    patch_pos_embeds = patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws, strict=False)])\n\n    patch_pos_embeds_permute = []\n    merge_size = self.config.spatial_merge_size\n    for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws, strict=False):\n        pos_embed = pos_embed.repeat(t, 1)\n        pos_embed = (\n            pos_embed.view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)\n            .permute(0, 1, 3, 2, 4, 5)\n            .flatten(0, 4)\n        )\n        patch_pos_embeds_permute.append(pos_embed)\n    patch_pos_embeds = torch.cat(patch_pos_embeds_permute)\n    return patch_pos_embeds\n\n\ndef _get_input_embeds(\n    model: "Qwen3_5CausalLMOutputWithPast",\n    input_ids: torch.LongTensor,\n    attention_mask: Optional[torch.Tensor] = None,\n    pixel_values: Optional[torch.FloatTensor] = None,\n    pixel_values_videos: Optional[torch.FloatTensor] = None,\n    image_grid_thw: Optional[torch.LongTensor] = None,\n    video_grid_thw: Optional[torch.LongTensor] = None,\n):\n    inputs_embeds = model.get_input_embeddings()(input_ids)\n    if pixel_values is not None:\n        pixel_values = pixel_values.type(model.visual.dtype)\n        image_embeds = model.visual(pixel_values, grid_thw=image_grid_thw).pooler_output\n        n_image_tokens = (input_ids == model.config.image_token_id).sum().item()\n        n_image_features = image_embeds.shape[0]\n        if n_image_tokens != n_image_features:\n            raise ValueError(\n                f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"\n            )\n\n        mask = input_ids == model.config.image_token_id\n        mask_unsqueezed = mask.unsqueeze(-1)\n        mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)\n        image_mask = mask_expanded.to(inputs_embeds.device)\n\n        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)\n        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)\n\n    if pixel_values_videos is not None:\n        pixel_values_videos = pixel_values_videos.type(model.visual.dtype)\n        video_embeds = model.visual(pixel_values_videos, grid_thw=video_grid_thw).pooler_output\n        n_video_tokens = (input_ids == model.config.video_token_id).sum().item()\n        n_video_features = video_embeds.shape[0]\n        if n_video_tokens != n_video_features:\n            raise ValueError(\n                f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"\n            )\n\n        mask = input_ids == model.config.video_token_id\n        mask_unsqueezed = mask.unsqueeze(-1)\n        mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)\n        video_mask = mask_expanded.to(inputs_embeds.device)\n\n        video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)\n        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)\n\n    if pixel_values is None and pixel_values_videos is None:\n        config = model.config.vision_config\n        patch_dim = config.in_channels * config.temporal_patch_size * config.patch_size**2\n        pixel_values = torch.zeros((16, patch_dim), dtype=inputs_embeds.dtype, device=inputs_embeds.device)\n        image_grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long, device=inputs_embeds.device)\n        image_embeds = model.visual(pixel_values, grid_thw=image_grid_thw).pooler_output\n        inputs_embeds = inputs_embeds + 0.0 * image_embeds.mean()\n\n    if attention_mask is not None:\n        attention_mask = attention_mask.to(inputs_embeds.device)\n\n    return {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}\n\n\ndef qwen3_5_base_forward(\n    self: "Qwen3_5ForConditionalGeneration",\n    input_ids: torch.LongTensor,\n    attention_mask: Optional[torch.Tensor] = None,\n    pixel_values: Optional[torch.FloatTensor] = None,\n    pixel_values_videos: Optional[torch.FloatTensor] = None,\n    image_grid_thw: Optional[torch.LongTensor] = None,\n    video_grid_thw: Optional[torch.LongTensor] = None,\n    **kwargs,\n):\n    input_kwargs = _get_input_embeds(\n        self, input_ids, attention_mask, pixel_values, pixel_values_videos, image_grid_thw, video_grid_thw\n    )  # avoid lora module having multiple keyword arguments\n    kwargs.update(input_kwargs)\n    return self.language_model(\n        input_ids=None,\n        **kwargs,\n    )\n\n\n@dataclass\nclass Qwen3_5CausalLMOutputForPPO(Qwen3_5CausalLMOutputWithPast):\n    log_probs: Optional[torch.FloatTensor] = None\n    entropy: Optional[torch.FloatTensor] = None\n\n\ndef forward_with_normal_backend(\n    self: "Qwen3_5ForConditionalGeneration",\n    input_ids: torch.LongTensor = None,\n    labels: Optional[torch.LongTensor] = None,\n    temperature: float = 1.0,\n    cu_seqlens: Optional[torch.LongTensor] = None,\n    cu_seqlens_cpu: Optional[torch.LongTensor] = None,\n    **kwargs,\n) -> "Qwen3_5CausalLMOutputForPPO":\n    if cu_seqlens is not None:\n        kwargs["cu_seqlens"] = cu_seqlens\n    if cu_seqlens_cpu is not None:\n        kwargs["cu_seqlens_cpu"] = cu_seqlens_cpu\n    outputs = self.model(input_ids, **kwargs)\n    hidden_states = outputs[0]\n    logits = self.lm_head(hidden_states)\n    return Qwen3_5CausalLMOutputForPPO(\n        logits=logits,\n        hidden_states=outputs.hidden_states,\n    )\n\n\ndef forward_with_torch_backend(\n    self: "Qwen3_5ForConditionalGeneration",\n    input_ids: torch.LongTensor = None,\n    labels: Optional[torch.LongTensor] = None,\n    temperature: float = 1.0,\n    shift_labels: Optional[torch.LongTensor] = None,\n    cu_seqlens: Optional[torch.LongTensor] = None,\n    cu_seqlens_cpu: Optional[torch.LongTensor] = None,\n    **kwargs,\n) -> "Qwen3_5CausalLMOutputForPPO":\n    from verl.utils.experimental.torch_functional import FusedLinearForPPO\n\n    if cu_seqlens is not None:\n        kwargs["cu_seqlens"] = cu_seqlens\n    if cu_seqlens_cpu is not None:\n        kwargs["cu_seqlens_cpu"] = cu_seqlens_cpu\n    outputs = self.model(input_ids, **kwargs)\n    hidden_states = outputs[0]\n\n    # See `dense_common.forward_with_torch_backend` for the `shift_labels`\n    # rationale (issue #6068).\n    if shift_labels is not None:\n        rolled_labels = shift_labels\n    elif labels is not None:\n        rolled_labels = torch.roll(labels, shifts=-1, dims=-1)\n    elif input_ids is not None:\n        rolled_labels = torch.roll(input_ids, shifts=-1, dims=-1)\n    else:\n        raise RuntimeError("To use forward_with_torch_backend, either labels or input_ids must be provided.")\n\n    fused_linear_for_ppo = FusedLinearForPPO(impl_backend=getattr(self, "_verl_fused_kernels_backend", "torch"))\n    vocab_weights = self.lm_head.weight\n    if isinstance(vocab_weights, DTensor):\n        vocab_weights = vocab_weights.full_tensor()\n\n    ulysses_sequence_parallel_size = get_ulysses_sequence_parallel_world_size()\n    if shift_labels is None and ulysses_sequence_parallel_size > 1:\n        rolled_labels, _, _ = ulysses_pad_and_slice_inputs(\n            rolled_labels, position_ids_rmpad=None, sp_size=ulysses_sequence_parallel_size\n        )\n    hidden_states = hidden_states.to(vocab_weights.dtype)  # bf16 to float\n    log_probs, entropy = fused_linear_for_ppo.forward(\n        hidden_states=hidden_states,\n        vocab_weights=vocab_weights,\n        input_ids=rolled_labels,\n        temperature=temperature,\n    )\n    return Qwen3_5CausalLMOutputForPPO(\n        log_probs=log_probs,\n        entropy=entropy,\n        hidden_states=outputs.hidden_states,\n    )\n\n\ndef forward_with_triton_backend(\n    self: "Qwen3_5ForConditionalGeneration",\n    input_ids: torch.LongTensor = None,\n    labels: Optional[torch.LongTensor] = None,\n    temperature: float = 1.0,\n    shift_labels: Optional[torch.LongTensor] = None,\n    cu_seqlens: Optional[torch.LongTensor] = None,\n    cu_seqlens_cpu: Optional[torch.LongTensor] = None,\n    **kwargs,\n) -> "Qwen3_5CausalLMOutputForPPO":\n    from verl.utils.kernel.linear_cross_entropy import linear_cross_entropy\n\n    if cu_seqlens is not None:\n        kwargs["cu_seqlens"] = cu_seqlens\n    if cu_seqlens_cpu is not None:\n        kwargs["cu_seqlens_cpu"] = cu_seqlens_cpu\n    outputs = self.model(input_ids, **kwargs)\n    hidden_states = outputs[0]\n\n    # See `dense_common.forward_with_torch_backend` for the `shift_labels`\n    # rationale (issue #6068).\n    if shift_labels is not None:\n        rolled_labels = shift_labels\n    elif labels is not None:\n        rolled_labels = torch.roll(labels, shifts=-1, dims=-1)\n    elif input_ids is not None:\n        rolled_labels = torch.roll(input_ids, shifts=-1, dims=-1)\n    else:\n        raise RuntimeError("To use forward_with_triton_backend, either labels or input_ids must be provided.")\n    ulysses_sequence_parallel_size = get_ulysses_sequence_parallel_world_size()\n    if shift_labels is None and ulysses_sequence_parallel_size > 1:\n        rolled_labels, _, _ = ulysses_pad_and_slice_inputs(\n            rolled_labels, position_ids_rmpad=None, sp_size=ulysses_sequence_parallel_size\n        )\n\n    vocab_weights = self.lm_head.weight\n    hidden_states = hidden_states.to(vocab_weights.dtype)\n    if isinstance(vocab_weights, DTensor):\n        vocab_weights = vocab_weights.full_tensor()\n\n    log_probs, entropy = linear_cross_entropy(\n        hidden_states,\n        vocab_weights,\n        rolled_labels,\n        temperature,\n        "none",\n    )\n    return Qwen3_5CausalLMOutputForPPO(\n        log_probs=log_probs,\n        entropy=entropy,\n        hidden_states=outputs.hidden_states,\n    )\n'
"""HOST contracts only: expression tags are metadata, never numerical evidence.

The licensed upstream fixture is compiled, not executed/imported. These tests
use the real own _common and public module-patcher transaction implementations.
"""
import ast
import contextlib
import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest


class TraceTorch:
    def __init__(self, frontend=True):
        self.events, self.active = [], 'outer-FP16'
        if frontend:
            self.compat_report_torch_api_version = lambda: 'HOST-metadata'

    @staticmethod
    def device(value):
        return types.SimpleNamespace(type=str(value).split(':')[0])

    @contextlib.contextmanager
    def autocast(self, *, device_type, enabled):
        self.events.append(('enter', device_type, enabled))
        previous, self.active = self.active, enabled
        try:
            yield
        finally:
            self.active = previous
            self.events.append(('exit', device_type, enabled))


class ExpressionTag:
    """Record the original expression and precision scope without arithmetic."""
    def __init__(self, tree, torch, device='cuda:0'):
        self.tree, self.torch, self.device = tree, torch, device

    def operation(self, name, *others):
        self.torch.events.append((name, self.torch.active))
        return ExpressionTag((name, self.tree, *(v.tree for v in others)), self.torch, self.device)

    def float(self):
        return self.operation('float')

    def exp(self):
        return self.operation('exp')

    def __neg__(self):
        return self.operation('negative')

    def __add__(self, other):
        return self.operation('add', other)

    def __mul__(self, other):
        return self.operation('multiply', other)


class TestQwenFP32GPolicy(unittest.TestCase):
    def setUp(self):
        self.previous_modules, self.previous_env = dict(sys.modules), dict(os.environ)
        self.temp = tempfile.TemporaryDirectory(prefix='HOST-qwen-g-')
        self.root = Path(self.temp.name)
        here = Path(__file__).resolve().parent
        self.product = next(path for path in (here.parent/'jittor_verl', here.parent/'product/jittor_verl')
                            if (path/'grpo_fp16_policy.py').is_file())
        self.original = self.root/'licensed-original-qwen.py'
        self.original.write_text(QWEN_ORIGINAL_SOURCE)
        paths = self.load('_qwen_g_host_paths', here/'_paths.py')
        public = types.ModuleType('_qwen_g_host_public')
        public.__path__ = [str(paths.compat_source())]
        sys.modules[public.__name__] = public
        self.patcher = importlib.import_module(public.__name__+'.module_patcher')
        self.handles, self.real_patch = [], self.patcher.patch_method

        def record_patch(*args, **kwargs):
            handle = self.real_patch(*args, **kwargs)
            self.handles.append(handle)
            return handle

        self.patcher.patch_method = record_patch
        for name in ('jittor', 'jittor.compat'):
            fake = types.ModuleType(name)
            fake.__path__ = []
            sys.modules[name] = fake
        sys.modules['jittor.compat.module_patcher'] = self.patcher
        package = types.ModuleType('jittor_verl')
        package.__path__ = [str(self.product)]
        sys.modules[package.__name__] = package
        self.common = self.load('jittor_verl._common', self.product/'_common.py')
        self.policy = self.load('jittor_verl.grpo_fp16_policy', self.product/'grpo_fp16_policy.py')
        verl = types.ModuleType('verl')
        verl.__version__ = '0.9.1'
        sys.modules['verl'] = verl
        os.environ[self.policy.FLAG] = '0'
        os.environ[self.policy.QWEN_G_FLAG] = '1'
        self.serial = 0

    @staticmethod
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    def target(self):
        self.serial += 1
        filename = self.root/('qwen-%d.py' % self.serial)
        shutil.copyfile(self.original, filename)
        self.assertEqual(hashlib.sha256(filename.read_bytes()).hexdigest(), self.policy.QWEN_G_SHA)
        module = types.ModuleType(self.policy.QWEN_G_MODULE)
        module.__file__ = str(filename)
        compiled = compile(filename.read_bytes(), str(filename), 'exec', dont_inherit=True)
        code = next(value for value in compiled.co_consts
                    if isinstance(value, types.CodeType) and value.co_name == self.policy.QWEN_G_NAME)
        function = types.FunctionType(code, vars(module), self.policy.QWEN_G_NAME, (None,)*4)
        setattr(module, self.policy.QWEN_G_NAME, function)
        sys.modules[module.__name__] = module
        return module, function

    def tearDown(self):
        for handle in reversed(self.handles):
            self.patcher.restore_method(handle)
        self.patcher.patch_method = self.real_patch
        for name in tuple(sys.modules):
            if name not in self.previous_modules:
                del sys.modules[name]
        sys.modules.update(self.previous_modules)
        os.environ.clear()
        os.environ.update(self.previous_env)
        self.temp.cleanup()

    def test_real_source_owner_alias_idempotency_and_transaction_restore(self):
        module, original = self.target()
        alias = types.ModuleType('verl._qwen_g_bound_alias')
        setattr(alias, self.policy.QWEN_G_NAME, original)
        sys.modules[alias.__name__] = alias
        self.assertTrue(self.policy.patch_qwen_g(module))
        replacement = getattr(module, self.policy.QWEN_G_NAME)
        self.assertIs(getattr(alias, self.policy.QWEN_G_NAME), replacement)
        self.assertIs(replacement.__wrapped__, original)
        self.assertIs(replacement.__globals__, vars(module))
        self.assertEqual(replacement.__defaults__, (None,)*4)
        self.assertIsNone(replacement.__kwdefaults__)
        self.assertEqual(tuple(cell.cell_contents for cell in replacement.__closure__),
                         (self.policy._fp32_qwen_g,))
        count = len(self.handles)
        self.assertFalse(self.policy.patch_qwen_g(module))
        self.assertEqual(len(self.handles), count)
        foreign = object()
        setattr(alias, self.policy.QWEN_G_NAME, foreign)
        for handle in reversed(self.handles):
            self.patcher.restore_method(handle)
        self.assertIs(getattr(module, self.policy.QWEN_G_NAME), original)
        self.assertIs(getattr(alias, self.policy.QWEN_G_NAME), foreign)

    def test_original_expression_and_cuda_scope_only_with_metadata_tags(self):
        expected = ('multiply', ('negative', ('exp', ('float', 'A'))),
                    ('softplus', ('add', ('float', 'a'), 'dt')))
        for frontend, device in ((True, 'cuda:0'), (True, 'cpu'), (False, 'cuda:0')):
            with self.subTest(frontend=frontend, device=device):
                torch = TraceTorch(frontend)
                owner = types.SimpleNamespace(A_log=ExpressionTag('A', torch, device),
                                              dt_bias=ExpressionTag('dt', torch, device))
                a = ExpressionTag('a', torch, device)
                functional = types.SimpleNamespace(softplus=lambda value: value.operation('softplus'))
                result = self.policy._fp32_qwen_g(owner, a, torch, functional)
                self.assertEqual(result.tree, expected)
                scoped = frontend and device.startswith('cuda')
                context_events = [row for row in torch.events if row[0] in ('enter', 'exit')]
                self.assertEqual(context_events, [('enter', 'cuda', False), ('exit', 'cuda', False)] if scoped else [])
                self.assertTrue(all(row[1] is False if scoped else row[1] == 'outer-FP16'
                                    for row in torch.events if row[0] not in ('enter', 'exit')))
                self.assertEqual(torch.active, 'outer-FP16')

    def test_unknown_source_version_owner_runtime_or_defaults_fail_closed(self):
        for damage in ('source', 'version', 'owner', 'runtime', 'defaults', 'kwdefaults'):
            with self.subTest(damage=damage):
                module, original = self.target()
                sys.modules['verl'].__version__ = '0.9.1'
                if damage == 'source':
                    Path(module.__file__).write_bytes(Path(module.__file__).read_bytes()+b'\n# altered\n')
                elif damage == 'version':
                    sys.modules['verl'].__version__ = 'unknown'
                elif damage == 'owner':
                    original.__module__ = 'foreign'
                elif damage == 'runtime':
                    original.__code__ = (lambda *args, **kwargs: None).__code__
                elif damage == 'defaults':
                    original.__defaults__ = (None,)*3
                else:
                    original.__kwdefaults__ = {'extra': None}
                count = len(self.handles)
                with self.assertRaises(self.common.UnsupportedAdapterVersion):
                    self.policy.patch_qwen_g(module)
                self.assertEqual(len(self.handles), count)

    def test_owned_replacement_default_or_external_owner_is_not_overwritten(self):
        for damage in ('defaults', 'external'):
            with self.subTest(damage=damage):
                module, _ = self.target()
                self.assertTrue(self.policy.patch_qwen_g(module))
                current = getattr(module, self.policy.QWEN_G_NAME)
                if damage == 'defaults':
                    current.__defaults__ = (None,)*3
                else:
                    setattr(module, self.policy.QWEN_G_NAME, object())
                count = len(self.handles)
                with self.assertRaises(self.common.UnsupportedAdapterVersion):
                    self.policy.patch_qwen_g(module)
                self.assertEqual(len(self.handles), count)

    def test_opt_in_registration_and_original_g_is_unique(self):
        hooks = []
        self.policy.register(lambda *args: hooks.append(args))
        self.assertEqual(hooks, [(self.policy.QWEN_G_MODULE, self.policy.patch_qwen_g)])
        hooks.clear()
        os.environ[self.policy.QWEN_G_FLAG] = '0'
        self.policy.register(lambda *args: hooks.append(args))
        self.assertEqual(hooks, [])
        os.environ[self.policy.QWEN_G_FLAG] = 'invalid'
        with self.assertRaises(ValueError):
            self.policy.register(lambda *args: None)
        tree = ast.parse(self.original.read_bytes())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == self.policy.QWEN_G_NAME)
        matches = [node for node in ast.walk(function) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == 'g']
        self.assertEqual(len(matches), 1)
        self.assertEqual(ast.unparse(matches[0].value),
                         '-self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)')


if __name__ == '__main__':
    unittest.main()
