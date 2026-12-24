"""Source-pinned fused CUDA advantage estimators for verl 0.9.1.

Accelerates `compute_grpo_outcome_advantage` (single-launch per-group CUDA
reduction + broadcast) and `compute_gae_advantage_return` (single-launch
reverse-time GAE scan + fused masked whitening) without changing CPU, non-FP32,
or edge-case semantics. Uses only public Jittor and Torch APIs.
"""
import ast
import functools
import hashlib
import math
from pathlib import Path
import types

import numpy as np

from ._common import (
    UnsupportedAdapterVersion,
    replace,
    replace_bound_aliases,
    require_version,
    required_patch,
)

SUPPORTED_VERSIONS = frozenset(("0.9.1",))
TARGET_MODULE = "verl.trainer.ppo.core_algos"
SOURCE_SHA256 = "a54b6d812db4441e8b0989ae69d2c46b0a0a7b584296f73d8316f264462c37cb"
FUNCTION_SHA256 = {
    "compute_gae_advantage_return": "2cc2b4ad3cedc32f1081ce32d2511db33fa7362a9e9481796e6521f516384ea0",
    "compute_grpo_outcome_advantage": "343fabd42b57239dab8be3459627af7c39134ffb2b22ef38917eb55e6e048a1c",
}
_PATCH_TAG = "jittor_verl_core_algos_cuda_v1"
_MAX_GRPO_GROUP_SIZE = 1024

_GRPO_CUDA_HEADER = r"""
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float jv_warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, d);
    }
    return v;
}

__global__ void jv_grpo_outcome_f32_k(
    const float* __restrict__ rewards,
    const float* __restrict__ mask,
    const int32_t* __restrict__ meta,
    float* __restrict__ out,
    int32_t G,
    int32_t L,
    float eps,
    int32_t norm_std
) {
    const int g = blockIdx.x;
    if (g >= G) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const int32_t* offsets = meta;
    const int32_t* members = meta + (G + 1);
    const int32_t start = offsets[g];
    const int32_t end = offsets[g + 1];
    const int32_t cnt = end - start;
    if (cnt <= 0) return;

    __shared__ float s_scores[1024];
    __shared__ float s_red[8];
    __shared__ float s_mean;
    __shared__ float s_inv_denom;

    const bool vec4_ok = ((L & 3) == 0)
        && ((((uintptr_t)rewards) & 15u) == 0u)
        && ((((uintptr_t)mask) & 15u) == 0u)
        && ((((uintptr_t)out) & 15u) == 0u);
    const int L4 = L >> 2;

    for (int32_t k = 0; k < cnt; ++k) {
        const int64_t r = (int64_t)members[start + k];
        const float* r_ptr = rewards + r * L;
        float acc = 0.0f;
        if (vec4_ok) {
            const float4* r4 = reinterpret_cast<const float4*>(r_ptr);
            for (int i = tid; i < L4; i += 256) {
                float4 v = r4[i];
                acc += (v.x + v.y) + (v.z + v.w);
            }
        } else {
            for (int i = tid; i < L; i += 256) {
                acc += r_ptr[i];
            }
        }
        acc = jv_warp_sum(acc);
        if (lane == 0) s_red[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 8) ? s_red[lane] : 0.0f;
            wv = jv_warp_sum(wv);
            if (lane == 0) s_scores[k] = wv;
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (cnt == 1) {
            s_mean = 0.0f;
            s_inv_denom = norm_std ? (1.0f / (1.0f + eps)) : 1.0f;
        } else {
            float sum = 0.0f;
            for (int32_t k = 0; k < cnt; ++k) sum += s_scores[k];
            float mean = sum / (float)cnt;
            s_mean = mean;
            if (norm_std) {
                float sq = 0.0f;
                for (int32_t k = 0; k < cnt; ++k) {
                    float d = s_scores[k] - mean;
                    sq += d * d;
                }
                float std_v = sqrtf(sq / (float)(cnt - 1));
                s_inv_denom = 1.0f / (std_v + eps);
            } else {
                s_inv_denom = 1.0f;
            }
        }
    }
    __syncthreads();

    const float mean = s_mean;
    const float inv_denom = s_inv_denom;
    for (int32_t k = 0; k < cnt; ++k) {
        const int64_t r = (int64_t)members[start + k];
        const float scale = (s_scores[k] - mean) * inv_denom;
        const float* m_ptr = mask + r * L;
        float* o_ptr = out + r * L;
        if (vec4_ok) {
            const float4* m4 = reinterpret_cast<const float4*>(m_ptr);
            float4* o4 = reinterpret_cast<float4*>(o_ptr);
            for (int i = tid; i < L4; i += 256) {
                float4 mv = m4[i];
                o4[i] = make_float4(scale * mv.x, scale * mv.y, scale * mv.z, scale * mv.w);
            }
        } else {
            for (int i = tid; i < L; i += 256) {
                o_ptr[i] = scale * m_ptr[i];
            }
        }
    }
}
"""

_GRPO_CUDA_SRC = r"""
const int32_t G = data["G"];
const int32_t L = data["L"];
const float eps = data["eps"];
const int32_t norm_std = data["norm_std"];
if (G > 0 && L > 0) {
    jv_grpo_outcome_f32_k<<<G, 256>>>(
        in0_p, in1_p, in2_p, out0_p, G, L, eps, norm_std);
    CHECK(0 == cudaGetLastError());
}
"""

_GAE_CUDA_HEADER = r"""
#include <math.h>
#include <stdint.h>

__global__ void jv_gae_scan_f32_k(
    const float* __restrict__ rewards,
    const float* __restrict__ values,
    const float* __restrict__ mask,
    float* __restrict__ adv_out,
    float* __restrict__ ret_out,
    int32_t B,
    int32_t L,
    float gamma,
    float lam
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float gl = gamma * lam;
    const int64_t base = (int64_t)b * L;
    float nextval = 0.0f;
    float lastgae = 0.0f;
    for (int t = L - 1; t >= 0; --t) {
        const int64_t idx = base + t;
        const float r = rewards[idx];
        const float v = values[idx];
        const float m = mask[idx];
        const float one_m = 1.0f - m;
        const float delta = r + gamma * nextval - v;
        const float cur = delta + gl * lastgae;
        nextval = v * m + one_m * nextval;
        lastgae = cur * m + one_m * lastgae;
        adv_out[idx] = lastgae;
        ret_out[idx] = lastgae + v;
    }
}
"""

_GAE_CUDA_SRC = r"""
const int32_t B = data["B"];
const int32_t L = data["L"];
const float gamma = data["gamma"];
const float lam = data["lam"];
if (B > 0 && L > 0) {
    const int block = (B < 64) ? 32 : ((B < 128) ? 64 : 128);
    const int grid = (B + block - 1) / block;
    jv_gae_scan_f32_k<<<grid, block>>>(
        in0_p, in1_p, in2_p, out0_p, out1_p, B, L, gamma, lam);
    CHECK(0 == cudaGetLastError());
}
"""

_MASKED_WHITEN_STATS_HEADER = r"""
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float jv_mw_warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, d);
    }
    return v;
}

// Single-block reduction computing [mask_sum, mean, var_unbiased_or_0] for
// exact masked_whiten parity (including NaN suppression outside mask).
__global__ void jv_masked_whiten_stats_f32_k(
    const float* __restrict__ vals,
    const float* __restrict__ mask,
    float* __restrict__ stats,
    int64_t N
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ float s_m[8];
    __shared__ float s_v[8];
    __shared__ float s_mean;

    float m_sum = 0.0f;
    float v_sum = 0.0f;
    for (int64_t i = tid; i < N; i += 256) {
        float m = mask[i];
        m_sum += m;
        if (m != 0.0f) {
            v_sum += vals[i] * m;
        }
    }
    m_sum = jv_mw_warp_sum(m_sum);
    v_sum = jv_mw_warp_sum(v_sum);
    if (lane == 0) {
        s_m[wid] = m_sum;
        s_v[wid] = v_sum;
    }
    __syncthreads();
    if (wid == 0) {
        float tm = (lane < 8) ? s_m[lane] : 0.0f;
        float tv = (lane < 8) ? s_v[lane] : 0.0f;
        tm = jv_mw_warp_sum(tm);
        tv = jv_mw_warp_sum(tv);
        if (lane == 0) {
            stats[0] = tm;
            float mean = tv / (tm + 1e-8f);
            stats[1] = mean;
            s_mean = mean;
        }
    }
    __syncthreads();

    const float mean = s_mean;
    float sq_sum = 0.0f;
    for (int64_t i = tid; i < N; i += 256) {
        float m = mask[i];
        if (m != 0.0f) {
            float d = vals[i] - mean;
            sq_sum += (d * d) * m;
        }
    }
    sq_sum = jv_mw_warp_sum(sq_sum);
    if (lane == 0) s_v[wid] = sq_sum;
    __syncthreads();
    if (wid == 0) {
        float tsq = (lane < 8) ? s_v[lane] : 0.0f;
        tsq = jv_mw_warp_sum(tsq);
        if (lane == 0) {
            float tm = stats[0];
            float var = tsq / (tm + 1e-8f);
            if (tm != 0.0f && tm != 1.0f) {
                var = var * (tm / (tm - 1.0f));
            }
            stats[2] = var;
        }
    }
}

__global__ void jv_masked_whiten_apply_f32_k(
    const float* __restrict__ vals,
    const float* __restrict__ stats,
    float* __restrict__ out,
    int64_t N
) {
    const float mean = stats[1];
    const float inv_std = rsqrtf(stats[2] + 1e-8f);
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < N; i += stride) {
        out[i] = (vals[i] - mean) * inv_std;
    }
}
"""

_MASKED_WHITEN_STATS_SRC = r"""
const int64_t N = in0->numel();
if (N > 0) {
    jv_masked_whiten_stats_f32_k<<<1, 256>>>(in0_p, in1_p, out0_p, N);
    CHECK(0 == cudaGetLastError());
}
"""

_MASKED_WHITEN_APPLY_SRC = r"""
const int64_t N = in0->numel();
if (N > 0) {
    const int block = 256;
    const int grid = (int)std::min<int64_t>((N + block - 1) / block, 1024);
    jv_masked_whiten_apply_f32_k<<<grid, block>>>(in0_p, in1_p, out0_p, N);
    CHECK(0 == cudaGetLastError());
}
"""


def _function_digests(source_text):
    tree = ast.parse(source_text)
    lines = source_text.splitlines(keepends=True)
    digests = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNCTION_SHA256:
            body_text = "".join(lines[node.lineno - 1 : node.end_lineno])
            digests[node.name] = hashlib.sha256(body_text.encode("utf-8")).hexdigest()
    return digests


def _verify_module(module):
    require_version("verl", SUPPORTED_VERSIONS)
    if getattr(module, "__name__", None) != TARGET_MODULE:
        raise UnsupportedAdapterVersion(f"unexpected module for core_algos adapter: {getattr(module, '__name__', None)!r}")
    module_file = getattr(module, "__file__", None)
    if not module_file:
        raise UnsupportedAdapterVersion("verl.trainer.ppo.core_algos has no source file")
    raw = Path(module_file).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise UnsupportedAdapterVersion("verl.trainer.ppo.core_algos source SHA-256 mismatch")
    digests = _function_digests(raw.decode("utf-8"))
    for name, expected_sha in FUNCTION_SHA256.items():
        if digests.get(name) != expected_sha:
            raise UnsupportedAdapterVersion(f"verl core_algos function source changed: {name}")


def _verify_function_owner(module, name):
    fn = vars(module).get(name)
    if getattr(fn, "_jittor_verl_core_algos_cuda", None) == _PATCH_TAG:
        return fn, True
    if (not isinstance(fn, types.FunctionType)
            or fn.__globals__ is not vars(module)
            or hasattr(fn, "__wrapped__")):
        raise UnsupportedAdapterVersion(f"verl core_algos function changed by another owner: {name}")
    return fn, False


def _is_eligible_mask_dtype(torch, dtype):
    return dtype in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int64,
        torch.int32,
        torch.int16,
        torch.int8,
        torch.uint8,
        torch.bool,
    )


def _extract_scalar_float(val):
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return f if math.isfinite(f) else None
    if hasattr(val, "numel") and int(val.numel()) == 1:
        f = float(val.item())
        return f if math.isfinite(f) else None
    return None


def _pack_groups(index, bsz):
    keys = index.tolist() if (hasattr(index, "tolist") and getattr(index, "ndim", 1) == 1) else index
    if len(keys) < bsz:
        return None
    groups = {}
    buckets = []
    for i in range(bsz):
        k = keys[i]
        b = groups.get(k)
        if b is None:
            b = [i]
            groups[k] = b
            buckets.append(b)
        else:
            b.append(i)
    num_groups = len(buckets)
    if num_groups == 0:
        return None
    max_cnt = max(len(b) for b in buckets)
    if max_cnt > _MAX_GRPO_GROUP_SIZE:
        return None
    meta = np.empty(num_groups + 1 + bsz, dtype=np.int32)
    pos = 0
    for g, b in enumerate(buckets):
        meta[g] = pos
        n = len(b)
        meta[num_groups + 1 + pos : num_groups + 1 + pos + n] = b
        pos += n
    meta[num_groups] = pos
    return num_groups, meta


def _wrap_grpo(original, module):
    @functools.wraps(original)
    def compute_grpo_outcome_advantage(
        token_level_rewards,
        response_mask,
        index,
        epsilon=1e-6,
        norm_adv_by_std_in_grpo=True,
        config=None,
    ):
        torch = module.torch
        try:
            import jittor as jt
        except ImportError:
            return original(
                token_level_rewards, response_mask, index,
                epsilon=epsilon, norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo, config=config,
            )
        if (not jt.flags.use_cuda
                or not isinstance(token_level_rewards, jt.Var)
                or not isinstance(response_mask, jt.Var)
                or token_level_rewards.ndim != 2
                or response_mask.ndim != 2
                or tuple(token_level_rewards.shape) != tuple(response_mask.shape)
                or token_level_rewards.device.type != "cuda"
                or response_mask.device.type != "cuda"
                or token_level_rewards.dtype != torch.float32
                or not _is_eligible_mask_dtype(torch, response_mask.dtype)):
            return original(
                token_level_rewards, response_mask, index,
                epsilon=epsilon, norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo, config=config,
            )
        bsz, seq_len = int(token_level_rewards.shape[0]), int(token_level_rewards.shape[1])
        if bsz <= 0 or seq_len <= 0:
            return original(
                token_level_rewards, response_mask, index,
                epsilon=epsilon, norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo, config=config,
            )
        packed = _pack_groups(index, bsz)
        if packed is None:
            return original(
                token_level_rewards, response_mask, index,
                epsilon=epsilon, norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo, config=config,
            )
        num_groups, meta_np = packed
        with torch.no_grad():
            rew = token_level_rewards.contiguous()
            msk = (response_mask if response_mask.dtype == torch.float32 else response_mask.float()).contiguous()
            meta = jt.array(meta_np)
            out = jt.code(
                (bsz, seq_len),
                rew.dtype,
                [rew, msk, meta],
                data={
                    "G": int(num_groups),
                    "L": int(seq_len),
                    "eps": float(epsilon),
                    "norm_std": 1 if norm_adv_by_std_in_grpo else 0,
                },
                cuda_header=_GRPO_CUDA_HEADER,
                cuda_src=_GRPO_CUDA_SRC,
            )
        return out, out

    compute_grpo_outcome_advantage._jittor_verl_core_algos_cuda = _PATCH_TAG
    return compute_grpo_outcome_advantage


def _wrap_gae(original, module):
    @functools.wraps(original)
    def compute_gae_advantage_return(
        token_level_rewards,
        values,
        response_mask,
        gamma,
        lam,
    ):
        torch = module.torch
        try:
            import jittor as jt
        except ImportError:
            return original(token_level_rewards, values, response_mask, gamma, lam)
        g_val = _extract_scalar_float(gamma)
        l_val = _extract_scalar_float(lam)
        if (g_val is None or l_val is None
                or not jt.flags.use_cuda
                or not isinstance(token_level_rewards, jt.Var)
                or not isinstance(values, jt.Var)
                or not isinstance(response_mask, jt.Var)
                or token_level_rewards.ndim != 2
                or values.ndim != 2
                or response_mask.ndim != 2
                or tuple(token_level_rewards.shape) != tuple(values.shape)
                or tuple(token_level_rewards.shape) != tuple(response_mask.shape)
                or token_level_rewards.device.type != "cuda"
                or values.device.type != "cuda"
                or response_mask.device.type != "cuda"
                or token_level_rewards.dtype != torch.float32
                or values.dtype != torch.float32
                or not _is_eligible_mask_dtype(torch, response_mask.dtype)):
            return original(token_level_rewards, values, response_mask, gamma, lam)
        bsz, seq_len = int(token_level_rewards.shape[0]), int(token_level_rewards.shape[1])
        if bsz <= 0 or seq_len <= 0:
            return original(token_level_rewards, values, response_mask, gamma, lam)
        with torch.no_grad():
            rew = token_level_rewards.contiguous()
            val = values.contiguous()
            msk = (response_mask if response_mask.dtype == torch.float32 else response_mask.float()).contiguous()
            adv_raw, returns = jt.code(
                [(bsz, seq_len), (bsz, seq_len)],
                [rew.dtype, rew.dtype],
                [rew, val, msk],
                data={
                    "B": int(bsz),
                    "L": int(seq_len),
                    "gamma": g_val,
                    "lam": l_val,
                },
                cuda_header=_GAE_CUDA_HEADER,
                cuda_src=_GAE_CUDA_SRC,
            )
            stats = jt.code(
                (3,),
                rew.dtype,
                [adv_raw, msk],
                cuda_header=_MASKED_WHITEN_STATS_HEADER,
                cuda_src=_MASKED_WHITEN_STATS_SRC,
            )
            mask_sum = float(stats[0].item())
            if mask_sum == 0.0:
                raise ValueError("At least one element in the mask has to be 1.")
            if mask_sum == 1.0:
                raise ValueError("The sum of the mask is one, which can cause a division by zero.")
            advantages = jt.code(
                (bsz, seq_len),
                rew.dtype,
                [adv_raw, stats],
                cuda_header=_MASKED_WHITEN_STATS_HEADER,
                cuda_src=_MASKED_WHITEN_APPLY_SRC,
            )
        return advantages, returns

    compute_gae_advantage_return._jittor_verl_core_algos_cuda = _PATCH_TAG
    return compute_gae_advantage_return


def _replace_registry_item(registry, key, replacement, expected):
    if registry.get(key) is not expected:
        return False
    from jittor.compat.module_patcher import current_runtime_hook
    hook = current_runtime_hook()
    if hook is not None:
        def undo():
            if registry.get(key) is replacement:
                registry[key] = expected
        hook.record(registry, key, expected, replacement, undo=undo)
    registry[key] = replacement
    return True


def patch_core_algos(module):
    _verify_module(module)
    gae_orig, gae_done = _verify_function_owner(module, "compute_gae_advantage_return")
    grpo_orig, grpo_done = _verify_function_owner(module, "compute_grpo_outcome_advantage")
    if gae_done and grpo_done:
        return False
    if gae_done != grpo_done:
        raise UnsupportedAdapterVersion("verl core_algos functions are partially patched")

    gae_wrapped = _wrap_gae(gae_orig, module)
    grpo_wrapped = _wrap_grpo(grpo_orig, module)

    replace(module, "compute_gae_advantage_return", gae_wrapped, gae_orig)
    replace(module, "compute_grpo_outcome_advantage", grpo_wrapped, grpo_orig)

    registry = getattr(module, "ADV_ESTIMATOR_REGISTRY", None)
    if isinstance(registry, dict):
        _replace_registry_item(registry, "gae", gae_wrapped, gae_orig)
        _replace_registry_item(registry, "grpo", grpo_wrapped, grpo_orig)

    replace_bound_aliases("verl", "compute_gae_advantage_return", gae_orig, gae_wrapped)
    replace_bound_aliases("verl", "compute_grpo_outcome_advantage", grpo_orig, grpo_wrapped)
    return True


def register(register_module_patch):
    register_module_patch(TARGET_MODULE, required_patch(patch_core_algos))
