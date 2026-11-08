"""Existing verified CUDA sampler; Host uniforms are request control metadata.

Copied without formula changes from the preserved mature verl adapter.
"""

def _filtered_distribution_cuda(logits, temperature: float, top_k: int, top_p: float):
    """Filter a vocabulary vector on CUDA; never export that vector to host."""
    import math
    import torch

    if logits.device.type != "cuda":
        raise RuntimeError("CUDA rollout requires CUDA logits")
    # Preserve the model rollout's standard FP32 logits policy on CUDA.
    values = logits.reshape(-1).to(dtype=torch.float32)
    if values.numel() == 0 or not bool(torch.isfinite(values).all().item()):
        raise RuntimeError("HF async rollout received empty or non-finite logits")
    temperature = float(temperature)
    if not math.isfinite(temperature):
        raise ValueError("HF async rollout temperature must be finite")
    if temperature <= 0:
        index = torch.argmax(values).reshape(1)
        result = torch.zeros_like(values)
        result[index] = 1.0
        return result
    values = (values - values.max()) / temperature
    top_k = int(top_k)
    if 0 < top_k < values.numel():
        # Define cutoff ties by token index, using each real CUDA stable sort.
        selected = torch.sort(values, descending=True, stable=True).indices[:top_k]
        keep = torch.zeros_like(values, dtype=torch.bool)
        keep[selected] = True
        values = values.masked_fill(~keep, float("-inf"))
    probs = torch.softmax(values, dim=-1)
    top_p = float(top_p)
    if 0 < top_p < 1:
        sorted_probs, order = torch.sort(probs, descending=True, stable=True)
        remove = torch.cumsum(sorted_probs, dim=-1) > top_p
        remove = torch.cat((torch.zeros_like(remove[:1]), remove[:-1]), dim=0)
        retained = sorted_probs.masked_fill(remove, 0)
        retained = retained / retained.sum()
        probs = torch.zeros_like(probs)
        probs[order] = retained
    return probs


def _sample_cuda(logits, temperature: float, top_k: int, top_p: float, uniform: float):
    """Use one request-local uniform scalar and GPU CDF inversion.

    The uniform is control metadata, not a transferred probability vector.
    Only the selected token and its log probability cross back to the caller.
    Both supported frameworks use their real CUDA operations for this policy.
    """
    import math
    import torch

    uniform = float(uniform)
    if not math.isfinite(uniform) or not 0 <= uniform < 1:
        raise ValueError("HF async rollout uniform must be in [0, 1)")
    probs = _filtered_distribution_cuda(logits, temperature, top_k, top_p)
    # Sum and normalize in FP64 on the same CUDA device. In FP32, a
    # normalized distribution can still sum below one; forcing only its last
    # CDF entry to one would assign rounding mass to a zero-probability tail.
    cumulative = torch.cumsum(probs.to(dtype=torch.float64), dim=-1)
    cumulative = cumulative / cumulative[-1]
    cumulative[-1] = 1.0
    draw = torch.tensor([uniform], dtype=cumulative.dtype, device=probs.device)
    index = torch.searchsorted(cumulative, draw, right=True).clamp(max=probs.numel() - 1)
    selected = probs.gather(0, index).clamp_min(torch.finfo(probs.dtype).tiny)
    return int(index.item()), float(torch.log(selected).item())
