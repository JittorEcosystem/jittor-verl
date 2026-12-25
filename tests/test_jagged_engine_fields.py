"""HOST-only private field contracts; fake gradients are metadata, never VJP credit."""
import ast
import copy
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


# Full licensed original module, exact source pin; never execute its imports in HOST.
LOSS_ORIGINAL_SOURCE = '# Copyright 2025 Bytedance Ltd. and/or its affiliates\n#\n# Licensed under the Apache License, Version 2.0 (the "License");\n# you may not use this file except in compliance with the License.\n# You may obtain a copy of the License at\n#\n#     http://www.apache.org/licenses/LICENSE-2.0\n#\n# Unless required by applicable law or agreed to in writing, software\n# distributed under the License is distributed on an "AS IS" BASIS,\n# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n# See the License for the specific language governing permissions and\n# limitations under the License.\n\n\nimport torch\nfrom tensordict import TensorDict\n\nfrom verl.trainer.ppo.core_algos import agg_loss, compute_value_loss, get_policy_loss_fn, kl_penalty\nfrom verl.utils import tensordict_utils as tu\nfrom verl.utils.dataset.dataset_utils import DatasetPadMode\nfrom verl.utils.metric import AggregationType, Metric\nfrom verl.utils.torch_functional import masked_mean, masked_sum\nfrom verl.workers.config import ActorConfig, CriticConfig\nfrom verl.workers.utils.padding import no_padding_2_padding\n\n\ndef sft_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):\n    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)\n    dp_size = data["dp_size"]\n    batch_num_tokens = data["batch_num_tokens"]\n\n    log_prob = model_output["log_probs"]\n\n    if pad_mode == DatasetPadMode.NO_PADDING:\n        # log_prob and loss mask are nested tensors of shape [bsz, j1]\n        # for each sample, loss mask shape is [1, prompt_length + response_length]\n        loss_mask = data["loss_mask"]\n\n        log_prob_flatten = log_prob.values()\n        loss_mask_flatten = loss_mask.values()\n\n        # left-shift the loss mask by one token to align with log_prob\n        loss_mask_flatten = torch.roll(loss_mask_flatten, shifts=-1, dims=0)\n\n        # NOTE: loss is averaged over all tokens in the batch across all data parallel groups,\n        # For FSDP backend, the loss is directly used for backward; while for Megatron backend,\n        # the loss should be scaled by `num_microbatches` for pp schedule.\n        loss = -masked_sum(log_prob_flatten, loss_mask_flatten) / batch_num_tokens * dp_size\n    else:\n        response_mask = data["response_mask"].to(bool)\n        loss = -masked_sum(log_prob, response_mask) / batch_num_tokens * dp_size\n\n    return loss, {}\n\n\ndef ppo_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):\n    """Computes ppo loss from model output (log_prob, entropy, values, etc. ) and old_log_probs from data."""\n    log_prob = no_padding_2_padding(model_output["log_probs"], data)\n    entropy = model_output.get("entropy", None)\n    if entropy is not None:\n        entropy = no_padding_2_padding(entropy, data)\n\n    # global batch info for loss aggregation\n    config.global_batch_info["dp_size"] = data["dp_size"]\n    config.global_batch_info["batch_num_tokens"] = data["batch_num_tokens"]\n    config.global_batch_info["global_batch_size"] = data["global_batch_size"]\n    config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor\n\n    # assumes that if any of the global batch info is set, the policy_loss_fn will\n    # normalize using dp_size/global_bsz/global_token; in this case, metric aggregation should be SUM\n    # to reflect the mean loss over the global batch\n    if (\n        data["dp_size"] > 1\n        or data["batch_num_tokens"] is not None\n        or data["global_batch_size"] is not None\n        or config.loss_scale_factor is not None\n    ):\n        metric_aggregation = AggregationType.SUM\n    else:\n        metric_aggregation = AggregationType.MEAN\n\n    metrics = {}\n\n    # select fields and convert to padded tensor\n    fields = ["response_mask", "old_log_probs", "advantages"]\n    if "rollout_is_weights" in data:\n        fields.append("rollout_is_weights")\n    if "ref_log_prob" in data:\n        fields.append("ref_log_prob")\n    data = data.select(*fields).to_padded_tensor()\n\n    response_mask = data["response_mask"].to(bool)\n    # compute policy loss\n    old_log_prob = data["old_log_probs"]\n    advantages = data["advantages"]\n    rollout_is_weights = data.get("rollout_is_weights", None)\n\n    loss_agg_mode = config.loss_agg_mode\n\n    loss_mode = config.policy_loss.get("loss_mode", "vanilla")\n\n    policy_loss_fn = get_policy_loss_fn(loss_mode)\n    pg_loss, pg_metrics = policy_loss_fn(\n        old_log_prob=old_log_prob,\n        log_prob=log_prob,\n        advantages=advantages,\n        response_mask=response_mask,\n        loss_agg_mode=loss_agg_mode,\n        config=config,\n        rollout_is_weights=rollout_is_weights,\n    )\n\n    # AggregationType.MEAN for pg metrics: assumes policy_loss_fn normalizes by local_bsz/local_tokens\n    # Ex: in compute_policy_loss_vanilla, pg_metrics are pg_clipfrac, ppo_kl, pg_clipfrac_lower\n    pg_metrics = Metric.from_dict(pg_metrics, aggregation=AggregationType.MEAN)\n\n    metrics.update(pg_metrics)\n    metrics["actor/pg_loss"] = Metric(value=pg_loss, aggregation=metric_aggregation)\n    policy_loss = pg_loss\n\n    # add entropy loss\n    if entropy is not None:\n        entropy_loss = agg_loss(\n            loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode, **config.global_batch_info\n        )\n        entropy_coeff = config.entropy_coeff\n        policy_loss -= entropy_coeff * entropy_loss\n        metrics["actor/entropy_loss"] = Metric(value=entropy_loss, aggregation=metric_aggregation)\n\n    # add kl loss\n    if config.use_kl_loss:\n        ref_log_prob = data["ref_log_prob"]\n        # compute kl loss\n        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=config.kl_loss_type)\n        kl_loss = agg_loss(\n            loss_mat=kld, loss_mask=response_mask, loss_agg_mode=config.loss_agg_mode, **config.global_batch_info\n        )\n\n        policy_loss += kl_loss * config.kl_loss_coef\n        metrics["kl_loss"] = Metric(value=kl_loss, aggregation=metric_aggregation)\n        metrics["kl_coef"] = config.kl_loss_coef\n\n    return policy_loss, metrics\n\n\ndef value_loss(config: CriticConfig, model_output, data: TensorDict, dp_group=None):\n    """value loss\n\n    Args:\n        config: CriticConfig\n        model_output: model output from the model\n        data: the input to the model\n        dp_group: data paralle group\n\n    Returns:\n        value loss\n    """\n    vpreds = no_padding_2_padding(model_output["values"], data)  # (bsz, response_length)\n\n    # Normalize the value loss over the global mini-batch (dp_size / batch_num_tokens /\n    # global_batch_size) instead of the local micro-batch, so the accumulated critic gradient is\n    # invariant to how the mini-batch is split into micro-batches (as the actor\'s ppo_loss does).\n    dp_size = data["dp_size"]\n    batch_num_tokens = data["batch_num_tokens"]\n    global_batch_size = data["global_batch_size"]\n\n    # When the loss is normalized over the global batch, each micro-batch contributes a partial sum,\n    # so the loss metric must be aggregated with SUM to reflect the global-batch mean.\n    if (\n        dp_size > 1\n        or batch_num_tokens is not None\n        or global_batch_size is not None\n        or config.loss_scale_factor is not None\n    ):\n        metric_aggregation = AggregationType.SUM\n    else:\n        metric_aggregation = AggregationType.MEAN\n\n    # select fields and convert to padded tensor\n    data = data.select("values", "returns", "response_mask").to_padded_tensor()\n    values = data["values"]\n    returns = data["returns"]\n    response_mask = data["response_mask"].to(bool)\n\n    vf_loss, vf_clipfrac = compute_value_loss(\n        vpreds=vpreds,\n        values=values,\n        returns=returns,\n        response_mask=response_mask,\n        cliprange_value=config.cliprange_value,\n        loss_agg_mode=config.loss_agg_mode,\n        dp_size=dp_size,\n        batch_num_tokens=batch_num_tokens,\n        global_batch_size=global_batch_size,\n        loss_scale_factor=config.loss_scale_factor,\n    )\n\n    metrics = {\n        "critic/vf_loss": Metric(value=vf_loss, aggregation=metric_aggregation),\n        "critic/vf_clipfrac": vf_clipfrac.detach().item(),\n        "critic/vpred_mean": masked_mean(vpreds, response_mask).detach().item(),\n    }\n\n    return vf_loss, metrics\n'

REPORT_ORIGINAL_SOURCE = '# Copyright 2024 Bytedance Ltd. and/or its affiliates\n#\n# Licensed under the Apache License, Version 2.0 (the "License");\n# you may not use this file except in compliance with the License.\n# You may obtain a copy of the License at\n#\n#     http://www.apache.org/licenses/LICENSE-2.0\n#\n# Unless required by applicable law or agreed to in writing, software\n# distributed under the License is distributed on an "AS IS" BASIS,\n# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n# See the License for the specific language governing permissions and\n# limitations under the License.\n\nimport os\nimport random\n\nimport numpy as np\nimport torch\nfrom tensordict import TensorDict\n\nfrom verl.utils import tensordict_utils as tu\nfrom verl.utils.dataset.dataset_utils import DatasetPadMode\nfrom verl.utils.device import is_npu_available\nfrom verl.utils.device import manual_seed as device_manual_seed\nfrom verl.utils.device import manual_seed_all as device_manual_seed_all\nfrom verl.utils.py_functional import append_to_dict\nfrom verl.utils.seqlen_balancing import rearrange_micro_batches, restore_dynamic_batch\n\n\ndef enable_full_determinism(seed: int):\n    """\n    Helper function for reproducibility in distributed training.\n    See https://pytorch.org/docs/stable/notes/randomness.html for details.\n    """\n\n    os.environ["PYTHONHASHSEED"] = str(seed)\n    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"\n    os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"\n    os.environ["NCCL_DETERMINISTIC"] = "1"\n    os.environ["NCCL_ALGO"] = "Ring"\n    os.environ["NCCL_PROTO"] = "Simple"\n    # flash-attn\'s Triton cross-entropy kernel (used by logprobs_from_logits to\n    # compute log_probs) has a non-deterministic reduction that is NOT covered by\n    # FLASH_ATTENTION_DETERMINISTIC (only governs attention kernels\' backward) nor\n    # by torch.use_deterministic_algorithms (Triton custom ops don\'t trigger\n    # warn_only). Force the pure-PyTorch log_softmax+gather path instead.\n    os.environ.setdefault("VERL_DISABLE_FLASH_ATTN_CE", "1")\n    if is_npu_available:\n        # The environment variable required to enable deterministic mode on Ascend NPUs.\n        os.environ["HCCL_DETERMINISTIC"] = "true"\n        os.environ["CLOSE_MATMUL_K_SHIFT"] = "1"\n\n    random.seed(seed)\n    np.random.seed(seed)\n    torch.manual_seed(seed)\n    device_manual_seed(seed)\n    device_manual_seed_all(seed)\n    torch.use_deterministic_algorithms(True, warn_only=True)\n    # Enable CUDNN deterministic mode\n    torch.backends.cudnn.deterministic = True\n    torch.backends.cudnn.benchmark = False\n    torch.backends.cudnn.enabled = False\n\n\ndef pad_packed_inputs(\n    input_ids_rmpad: torch.Tensor,\n    position_ids_rmpad: torch.Tensor | None,\n    pad_size: int,\n    pad_value: float = 0,\n):\n    """Right-pad a packed ``(1, total_nnz)`` batch by ``pad_size`` tokens.\n\n    Mirrors the padding :func:`verl.utils.ulysses.ulysses_pad` applies to reach a multiple of the\n    sequence-parallel size: the appended ``position_ids`` restart from 0, so the pad tokens form\n    one trailing varlen segment instead of extending the last real sequence.\n    """\n    if pad_size <= 0:\n        return input_ids_rmpad, position_ids_rmpad\n\n    input_ids_rmpad = torch.nn.functional.pad(input_ids_rmpad, (0, pad_size), value=pad_value)\n    if position_ids_rmpad is not None:\n        pad_position_ids = torch.arange(\n            pad_size, dtype=position_ids_rmpad.dtype, device=position_ids_rmpad.device\n        ).unsqueeze(0)\n        if position_ids_rmpad.dim() == 3:  # (rope_dim, 1, total_nnz) mRoPE layout\n            pad_position_ids = pad_position_ids.unsqueeze(0).repeat(position_ids_rmpad.size(0), 1, 1)\n        position_ids_rmpad = torch.cat((position_ids_rmpad, pad_position_ids), dim=-1)\n    return input_ids_rmpad, position_ids_rmpad\n\n\ndef prepare_micro_batches(\n    data: TensorDict,\n    dp_group=None,\n    num_batches_divided_by=None,\n    same_micro_num_in_dp=True,\n    min_num_micro_batch=None,\n    use_dynamic_bsz_balance=True,\n):\n    """\n    Prepare micro batches from data.\n    """\n    use_dynamic_bsz = tu.get_non_tensor_data(data=data, key="use_dynamic_bsz", default=True)\n    sp_size = tu.get_non_tensor_data(data=data, key="sp_size", default=1)\n\n    force_group_size = tu.get_non_tensor_data(data=data, key="force_group_size", default=1)\n\n    if use_dynamic_bsz:\n        assert "max_token_len_per_gpu" in data.keys(), "max_token_len_per_gpu must be set when use_dynamic_bsz is True"\n        max_token_len_per_gpu = data["max_token_len_per_gpu"]\n        max_token_len = max_token_len_per_gpu * sp_size\n        micro_batches, batch_idx_list = rearrange_micro_batches(\n            data,\n            max_token_len=max_token_len,\n            dp_group=dp_group,\n            num_batches_divided_by=num_batches_divided_by,\n            same_micro_num_in_dp=same_micro_num_in_dp,\n            min_num_micro_batch=min_num_micro_batch,\n            use_dynamic_bsz_balance=use_dynamic_bsz_balance,\n            force_group_size=force_group_size,\n        )\n    else:\n        total_data_size = len(data)\n        micro_batch_size_per_gpu = data["micro_batch_size_per_gpu"]\n        assert total_data_size % (force_group_size * micro_batch_size_per_gpu) == 0, (\n            "data size must be divisible by force_group_size * micro_batch_size_per_gpu"\n        )\n        micro_batches = tu.chunk_tensordict(data, total_data_size // (micro_batch_size_per_gpu * force_group_size))\n        batch_idx_list = None\n    return micro_batches, batch_idx_list\n\n\ndef detach_tree(obj):\n    """Strip the autograd graph from reported tensors, keeping the data.\n\n    Every backend accumulates one per-micro-batch output entry for the whole\n    mini-batch -- ``output_lst`` in the single-program engines, Megatron\'s\n    ``forward_data_store`` (megatron/core/pipeline_parallel/schedules.py) -- and\n    only consumes it in :func:`postprocess_batch_func`, long after each backward\n    has run. Anything grad-attached that lands there pins that micro-batch\'s\n    entire autograd graph, so residency grows with the micro-batch count instead\n    of staying flat: under PEFT\'s ``enable_input_require_grads`` the checkpointed\n    embedding output and its gradient buffer, and under Megatron 1F1B also the\n    graph\'s input, which is a freshly allocated P2P receive buffer\n    (p2p_communication.py::create_tensor_recv_prev).\n\n    Gradients are unaffected: backward runs on the separately returned live loss.\n    """\n    if isinstance(obj, torch.Tensor):\n        return obj.detach() if obj.requires_grad else obj\n    if isinstance(obj, dict):\n        return {k: detach_tree(v) for k, v in obj.items()}\n    if isinstance(obj, list | tuple):\n        return type(obj)(detach_tree(v) for v in obj)\n    return obj\n\n\ndef postprocess_batch_func(output_lst, indices, data: TensorDict):\n    """postprocess the output of a forward_backward_batch.\n    output_lst is a list of dict containing outputs for each micro-batch\n    reorder entropy and outputs. Return None for other pp ranks\n    only on last rank. It should be on every tp rank\n\n    each losses_reduced contains 1. model_output, 2. loss, 3. metrics.\n    """\n\n    use_dynamic_bsz = tu.get_non_tensor_data(data=data, key="use_dynamic_bsz", default=True)\n    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)\n    assert pad_mode == DatasetPadMode.NO_PADDING, "postprocess_batch_func only support NO_PADDING pad_mode"\n\n    # losses_reduced is a list of dict containing outputs for each micro-batch\n    # reorder entropy and outputs. Return None for other pp ranks\n    # only on last rank. It should be on every tp rank\n\n    # losses_reduced contains 1. model_output, 2. loss, 3. metrics.\n    # We perform reverse\n\n    model_output = {}\n    losses = []\n    aggregated_metrics = {}\n\n    # model output\n    for o in output_lst:\n        if "model_output" in o:\n            for key, val in o["model_output"].items():\n                if key not in model_output:\n                    model_output[key] = []\n                model_output[key].append(val)\n\n    # concat results from micro batches\n    for key, val in model_output.items():\n        if pad_mode == DatasetPadMode.NO_PADDING:\n            tensors = [tensor for nt in model_output[key] for tensor in nt.unbind()]\n            model_output[key] = torch.nested.as_nested_tensor(tensors, layout=torch.jagged)\n        else:\n            raise NotImplementedError(f"pad_mode {pad_mode} not implemented")\n\n        # reverse with dynamic bsz\n        if use_dynamic_bsz:\n            model_output[key] = restore_dynamic_batch(model_output[key], indices)\n\n    # loss\n    for o in output_lst:\n        if "loss" in o:\n            losses.append(o["loss"])\n\n    # metrics\n    for o in output_lst:\n        if "metrics" in o:\n            metrics = o["metrics"]\n            append_to_dict(aggregated_metrics, metrics)\n\n    output = {\n        "model_output": model_output,\n        "loss": losses,\n        "metrics": aggregated_metrics,\n    }\n\n    return output\n\n\n# ---- sharded-delta HF export (backend side) --------------------------------\n# The delta checkpoint engine consumes FINAL HF-coordinate deltas; everything\n# backend-specific -- the weight->HF naming, the to-HF conversion, the diff and\n# its snapshot -- happens here, on the backend side of the contract. The engine\n# keeps only collectives, bucketing and the wire. This module holds only the\n# DTensor-generic pieces both backends share; EP/converter machinery lives in\n# the veomni backend\'s own utils.\n\n\ndef _prodshape(shape) -> int:\n    n = 1\n    for x in shape:\n        n *= int(x)\n    return n\n\n\ndef _hf_entry_identity(name, spec, place, lidx, lval):\n    """Identity profile: the param IS its own single slot (weight name == HF name)\n    -- translate the shard-local delta to within-param coordinates. int32\n    positions: the wire is int32 anyway and the engine asserts the range."""\n    from .spec import translate_flat_indices\n\n    gidx = (translate_flat_indices(lidx, place) if lidx.numel() else lidx).to(torch.int32)\n    counts = torch.zeros(1, dtype=torch.int64)\n    counts[0] = int(gidx.numel())\n    return [(name, tuple(spec.full_shape))], str(lval.dtype).replace("torch.", ""), counts, gidx, lval\n\n\ndef hf_delta_export(gen, snaps: dict, entry_fn):\n    """STEADY export: wrap a raw ``(name, local_shard, spec)`` exporter into final\n    HF-coordinate delta entries ``(slots, dtype_str, counts, hf_idx, hf_val,\n    gather_group)`` -- diff against the pinned snapshot, refresh it, then hand the\n    shard-local delta to ``entry_fn(name, spec, place, lidx, lval)``, the engine\'s\n    per-param entry builder (FSDP: identity only; veomni adds the EP converter).\n    The delta engine consumes these entries verbatim (batch -> gather -> wire); no\n    spec, no placement and no conversion cross the boundary. Requires a prior seed\n    pass."""\n    from verl.checkpoint_engine.delta_sync.sparse_gather import shard_delta_indices\n\n    from .spec import derive_dtensor_placement\n\n    for name, local, spec in gen:\n        local = local.detach().contiguous().view(-1)\n        snap = snaps.get(name)\n        assert snap is not None and snap.numel() == local.numel(), (\n            f"{name}: no seed snapshot for this shard; run the seed export first"\n        )\n        if spec.place is not None:\n            # explicit exporter override: the backend declared the whole triple\n            # (hybrid geometries are not derivable from DTensor facts alone).\n            place, contributes, pg = spec.place, spec.contributes, spec.gather_group\n        else:\n            place, contributes, pg = derive_dtensor_placement(spec)\n        if contributes:\n            base = snap.to(local.device, non_blocking=True)\n            lidx, lval = shard_delta_indices(local, base, 0)\n        else:\n            # replicated param owned by another rank; empty delta keeps lockstep.\n            lidx = torch.empty(0, dtype=torch.int64, device=local.device)\n            lval = torch.empty(0, dtype=local.dtype, device=local.device)\n        snap.copy_(local, non_blocking=True)\n        yield (*entry_fn(name, spec, place, lidx, lval), pg)\n\n\ndef prime_delta_snapshots(gen, snaps: dict, pin: bool) -> None:\n    """Snapshot each rank\'s current shards to CPU as the steady diff base. Run\n    right after the seed\'s full-weight sync: weights do not move during the\n    sync, so the snapshots equal exactly what the rollout side received.\n\n    ``pin`` selects pinned vs pageable host memory and is the ENGINE\'s call\n    (``BaseEngine.delta_pin_snapshots``): pinning a whole shard set\n    (cudaHostAlloc) competes with everything else that pins on the node and its\n    failure surfaces as a CUDA out-of-memory; pageable costs a slower H2D on\n    the diff read-back but cannot OOM the device."""\n    for name, local, _spec in gen:\n        local = local.detach().contiguous().view(-1)\n        snap = snaps.get(name)\n        if snap is None or snap.numel() != local.numel():\n            snap = torch.empty_like(local, device="cpu", pin_memory=pin)\n            snaps[name] = snap\n        snap.copy_(local, non_blocking=True)\n'

def shape_of(data):
    return (len(data),) + (shape_of(data[0]) if data and isinstance(data[0], list) else ())


class Dense:
    def __init__(self, data, dtype='int64', device='cuda:0', grad=False):
        self.data, self.dtype, self.device, self.requires_grad = copy.deepcopy(data), dtype, device, grad
    @property
    def shape(self): return shape_of(self.data)
    @property
    def ndim(self): return len(self.shape)
    def dim(self): return len(self.shape)
    def detach(self): return Dense(self.data, self.dtype, self.device, False)
    def cpu(self): return Dense(self.data, self.dtype, 'cpu', self.requires_grad)
    def tolist(self): return copy.deepcopy(self.data)
    def __getitem__(self, key):
        def select(data, keys):
            if not keys: return data
            index, *rest = keys
            if isinstance(index, slice): return [select(item, rest) for item in data[index]]
            return select(data[index], rest)
        return Dense(select(self.data, list(key) if isinstance(key, tuple) else [key]),
                     self.dtype, self.device, self.requires_grad)


class Nested:
    def __init__(self, values, offsets, channels=False):
        self.buffer, self.starts = values, Dense(offsets)
        self.counts = None
        self.shape = ((len(offsets) - 1, values.shape[0], -1) if channels else (len(offsets) - 1, -1))
        self.rows = ([values[:, a:b] for a, b in zip(offsets, offsets[1:])] if channels
                     else [values[a:b] for a, b in zip(offsets, offsets[1:])])
    def dim(self): return len(self.shape)
    @property
    def dtype(self): return self.buffer.dtype
    @property
    def device(self): return self.buffer.device
    def values(self): return self.buffer
    def offsets(self): return self.starts
    def lengths(self): return self.counts
    def unbind(self, dim=0):
        if dim != 0: raise ValueError('HOST only sample unbind')
        return tuple(self.rows)


class Torch:
    uint8, int8, int16, int32, int64 = 'uint8', 'int8', 'int16', 'int32', 'int64'
    bool, float16, bfloat16, float32, float64 = 'bool', 'float16', 'bfloat16', 'float32', 'float64'
    def __init__(self): self.nn = types.SimpleNamespace(functional=types.SimpleNamespace(pad=self.pad))
    def pad(self, row, widths, mode='constant', value=0):
        if widths[0] != 0 or mode != 'constant': raise AssertionError('only public right pad expected')
        data = ([item + [value] * widths[1] for item in row.data] if row.dim() == 2
                else row.data + [value] * widths[1])
        return Dense(data, row.dtype, row.device, row.requires_grad)
    def stack(self, rows, dim):
        if dim != 0: raise AssertionError('actual batch axis only')
        return Dense([row.data for row in rows], rows[0].dtype, rows[0].device,
                     any(row.requires_grad for row in rows))
    def cat(self, rows):
        return Dense([value for row in rows for value in row.data], rows[0].dtype, rows[0].device,
                     any(row.requires_grad for row in rows))


class TestJaggedEngineFields(unittest.TestCase):
    def setUp(self):
        self.before_modules = dict(sys.modules)
        self.old_flag = os.environ.pop('JITTOR_VERL_JAGGED_ENGINE_FIELDS', None)
        self.temp = tempfile.TemporaryDirectory(prefix='HOST-engine-fields-'); self.root = Path(self.temp.name)
        here = Path(__file__).resolve().parent
        self.product = next(p for p in [here.parent/'jittor_verl', here.parent/'product/jittor_verl']
                            if (p/'jagged_engine_fields.py').is_file())
        self.fixture = here/'fixtures'
        package = types.ModuleType('jittor_verl'); package.__path__ = []; sys.modules[package.__name__] = package
        common = types.ModuleType('jittor_verl._common')
        class Unsupported(ImportError): pass
        self.Unsupported = common.UnsupportedAdapterVersion = Unsupported
        def version(name, allowed):
            if sys.modules[name].__version__ not in allowed: raise Unsupported('unsupported exact version')
        def required(fn): fn._jittor_required_patch = True; return fn
        common.require_version, common.required_patch = version, required
        common.replace = self.replace
        def aliases(prefix, name, original, replacement):
            for path, module in tuple(sys.modules.items()):
                if module is not None and (path == prefix or path.startswith(prefix + '.')) and vars(module).get(name) is original:
                    self.replace(module, name, replacement, original)
        common.replace_bound_aliases = aliases; sys.modules[common.__name__] = common
        positions = types.ModuleType('jittor_verl.jagged_positions')
        positions._position_is_dense = lambda value, torch: isinstance(value, Dense)
        def grad(value, torch):
            flags = ([row.requires_grad for row in (value.values(),) + value.unbind(0)]
                     if isinstance(value, Nested) else [value.requires_grad])
            if any(type(flag) is not bool for flag in flags): raise ValueError('actual boolean metadata required')
            return any(flags)
        positions._position_requires_grad = grad
        positions._ragged_dimension = lambda value, torch: type(value) is int and value == -1
        sys.modules[positions.__name__] = positions
        for name in ('jittor', 'jittor.compat', 'jittor.compat.torch'):
            module = types.ModuleType(name); module.__path__ = []; sys.modules[name] = module
        sys.modules['jittor.compat.torch'].nested_tensor_type = lambda: Nested
        # Code fingerprint helper is loaded from its real own source, not copied.
        self.load('jittor_verl.jagged_loss_mask', self.product/'jagged_loss_mask.py')
        self.adapter = self.load('jittor_verl.jagged_engine_fields', self.product/'jagged_engine_fields.py')
        verl = types.ModuleType('verl'); verl.__version__ = '0.9.1'; sys.modules['verl'] = verl
        paths = self.load('_engine_fields_host_paths', here/'_paths.py')
        public = types.ModuleType('_engine_fields_host_compat'); public.__path__ = [str(paths.compat_source())]
        sys.modules[public.__name__] = public
        self.patcher = importlib.import_module(public.__name__ + '.module_patcher'); self.handles = []
        self.torch = Torch(); self.modules = {}
        for name, specs in self.adapter._SPECS.items():
            filename = self.root/({self.adapter.ENGINE: 'engine.py', self.adapter.PADDING: 'padding.py', self.adapter.TRAINER: 'trainer.py', self.adapter.LOSSES: 'losses.py'}[name])
            if name == self.adapter.LOSSES:
                filename.write_text(LOSS_ORIGINAL_SOURCE)
            else:
                shutil.copyfile(self.fixture/({self.adapter.ENGINE: 'verl_fsdp_transformer_impl.original.txt',
                                             self.adapter.PADDING: 'verl_padding.original.txt',
                                             self.adapter.TRAINER: 'verl_trainer_base.original.txt'}[name]), filename)
            module = types.ModuleType(name); module.__file__ = str(filename)
            for owner_name, function_name, defaults in specs:
                code = self.adapter._original_code(filename.read_bytes(), str(filename), owner_name, function_name)
                function = types.FunctionType(code, vars(module), function_name, defaults)
                if owner_name:
                    owner = getattr(module, owner_name, None)
                    if owner is None:
                        owner = type(owner_name, (), {'__module__': name}); setattr(module, owner_name, owner)
                    setattr(owner, function_name, function)
                else: setattr(module, function_name, function)
            sys.modules[name] = module; self.modules[name] = module
        filename = self.root/'report_utils.py'; filename.write_text(REPORT_ORIGINAL_SOURCE)
        module = types.ModuleType(self.adapter.REPORT_UTILS); module.__file__ = str(filename)
        code = self.adapter._original_code(filename.read_bytes(), str(filename), None, 'detach_tree')
        module.detach_tree = types.FunctionType(code, vars(module), 'detach_tree')
        module.torch = types.SimpleNamespace(Tensor=Dense)
        sys.modules[module.__name__] = module
        self.modules[self.adapter.ENGINE].detach_tree = module.detach_tree
        self.modules[self.adapter.ENGINE].build_attention_mask_from_nested = self.modules[
            self.adapter.PADDING].build_attention_mask_from_nested
        self.modules[self.adapter.LOSSES].no_padding_2_padding = self.modules[self.adapter.PADDING].no_padding_2_padding
        for name in ('response_from_nested', 'response_to_nested'):
            setattr(self.modules[self.adapter.TRAINER], name, getattr(self.modules[self.adapter.PADDING], name))

    @staticmethod
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path); module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module; spec.loader.exec_module(module); return module

    def tearDown(self):
        for handle in reversed(self.handles): self.patcher.restore_method(handle)
        for name in tuple(sys.modules):
            if name not in self.before_modules: del sys.modules[name]
        sys.modules.update(self.before_modules)
        os.environ.pop(self.adapter.FLAG, None)
        if self.old_flag is not None: os.environ[self.adapter.FLAG] = self.old_flag
        self.temp.cleanup()

    def replace(self, owner, name, replacement, original):
        self.handles.append(self.patcher.patch_method(owner, name, replacement, expected=original))

    def test_integer_token_and_four_channel_padding_preserves_values_device_dtype_and_originals(self):
        for channels in (False, True):
            with self.subTest(channels=channels):
                original = ([list(range(i * 100, i * 100 + 8)) for i in range(4)] if channels else list(range(8)))
                field = Nested(Dense(original), [0, 3, 8], channels)
                output = self.adapter._padded_field(field, 99 if not channels else 0,
                    (2, 4, 5) if channels else (2, 5), self.torch, 'position_ids' if channels else 'input_ids')
                expected = ([[row[:3] + [0, 0] for row in original], [row[3:] for row in original]] if channels
                            else [original[:3] + [99, 99], original[3:]])
                self.assertEqual(output.data, expected)
                self.assertEqual((output.dtype, output.device), (field.dtype, field.device))
                self.assertEqual(field.values().data, original)
                self.assertFalse(hasattr(field, 'to_padded_tensor'))

    def test_bad_padding_offsets_holes_rows_channels_or_requested_size_fail(self):
        for damage in ('end', 'order', 'holes', 'row_device', 'row_length', 'channels', 'small', 'grad'):
            with self.subTest(damage=damage):
                field = Nested(Dense([list(range(8)) for _ in range(4)]), [0, 3, 8], True)
                size = (2, 4, 5)
                if damage == 'end': field.offsets().data[-1] = 7
                elif damage == 'order': field.offsets().data[1] = 9
                elif damage == 'holes': field.counts = Dense([2, 5])
                elif damage == 'row_device': field.rows[0].device = 'cpu'
                elif damage == 'row_length': field.rows[0].data[0].append(0)
                elif damage == 'channels':
                    field = Nested(Dense([list(range(8)) for _ in range(3)]), [0, 3, 8], True)
                elif damage == 'small': size = (2, 4, 4)
                elif damage == 'grad': field.values().requires_grad = True
                with self.assertRaises(ValueError):
                    self.adapter._padded_field(field, 0, size, self.torch, 'position_ids')

    def test_pack_returns_real_valid_dense_slices_and_preserves_grad_metadata(self):
        for vector in (False, True):
            with self.subTest(vector=vector):
                source = ([[[100*b + 10*t + v for v in range(3)] for t in range(5)] for b in range(2)] if vector
                          else [[100*b + t for t in range(5)] for b in range(2)])
                tensor = Dense(source, 'float32', grad=True)
                rows = self.adapter._packed_rows(tensor, Dense([0, 0]), Dense([3, 5]), self.torch)
                self.assertIsInstance(rows, tuple)
                self.assertEqual([row.data for row in rows], [source[0][:3], source[1]])
                self.assertTrue(all(row.requires_grad for row in rows))
                self.assertEqual(self.torch.cat(rows).data, source[0][:3] + source[1])
                self.assertEqual(tensor.data, source)

    def test_invalid_prefix_metadata_cannot_read_padding_or_change_length(self):
        tensor = Dense([[1, 2, 3], [4, 5, 6]], 'float32', grad=True)
        for starts, lengths in (([1, 0], [2, 3]), ([0, 0], [4, 3]), ([0], [3, 3]), ([0, 0], [-1, 3])):
            with self.subTest(starts=starts, lengths=lengths):
                with self.assertRaises(ValueError):
                    self.adapter._packed_rows(tensor, Dense(starts), Dense(lengths), self.torch)

    def test_exact_private_source_guards_clone_all_methods_without_public_API_mutation(self):
        os.environ[self.adapter.FLAG] = '1'
        originals = {name: [(owner, fn, getattr(getattr(module, owner), fn) if owner else getattr(module, fn))
                            for owner, fn, defaults in self.adapter._SPECS[name]] for name, module in self.modules.items()}
        for module in self.modules.values():
            self.assertTrue(self.adapter.patch_module(module))
            self.assertFalse(self.adapter.patch_module(module))
        for name, entries in originals.items():
            for owner, fn, original in entries:
                replacement = getattr(getattr(self.modules[name], owner), fn) if owner else getattr(self.modules[name], fn)
                self.assertIs(replacement.__wrapped__, original)
                self.assertEqual(replacement.__defaults__, original.__defaults__)
        critic = self.modules[self.adapter.ENGINE].FSDPEngineWithValueHead.prepare_model_outputs
        self.assertIn('_jittor_pack_rows', critic.__code__.co_freevars)
        self.assertNotIn('narrow', critic.__code__.co_names)
        padding = self.modules[self.adapter.PADDING].build_attention_mask_from_nested
        self.assertIs(self.modules[self.adapter.ENGINE].build_attention_mask_from_nested, padding)
        self.assertFalse(hasattr(Nested, 'diff')); self.assertFalse(hasattr(Nested, 'narrow'))
        self.assertFalse(hasattr(Nested, 'to_padded_tensor'))

    def test_bad_source_version_runtime_and_external_owner_fail_closed(self):
        os.environ[self.adapter.FLAG] = '1'; module = self.modules[self.adapter.PADDING]
        filename = Path(module.__file__); original = filename.read_bytes()
        filename.write_bytes(original + b'\n# foreign\n')
        with self.assertRaises(self.Unsupported): self.adapter.patch_module(module)
        filename.write_bytes(original)
        sys.modules['verl'].__version__ = '0.9.2'
        with self.assertRaises(self.Unsupported): self.adapter.patch_module(module)
        sys.modules['verl'].__version__ = '0.9.1'
        fn = module.build_attention_mask_from_nested; defaults = fn.__defaults__
        fn.__defaults__ = (1,)
        with self.assertRaises(self.Unsupported): self.adapter.patch_module(module)
        fn.__defaults__ = defaults; self.assertTrue(self.adapter.patch_module(module))
        module.build_attention_mask_from_nested = lambda *args: None
        with self.assertRaises(self.Unsupported): self.adapter.patch_module(module)

    def test_real_public_rollback_and_owned_code_tampering_do_not_overwrite_external(self):
        os.environ[self.adapter.FLAG] = '1'; module = self.modules[self.adapter.PADDING]
        original = module.build_attention_mask_from_nested
        self.adapter.patch_module(module)
        for handle in reversed(self.handles): self.assertTrue(self.patcher.restore_method(handle))
        self.assertIs(module.build_attention_mask_from_nested, original)
        self.assertIs(self.modules[self.adapter.ENGINE].build_attention_mask_from_nested, original)
        self.assertTrue(self.adapter.patch_module(module))
        replacement = module.build_attention_mask_from_nested
        replacement.__code__ = (lambda *args: None).__code__
        with self.assertRaises(self.Unsupported): self.adapter.patch_module(module)

    def test_original_forward_uses_explicit_device_once_before_preparation(self):
        os.environ[self.adapter.FLAG] = '1'
        module = self.modules[self.adapter.ENGINE]
        self.adapter.patch_module(module)
        events = []
        target = object()
        def device(kind, index):
            events.append(('device', kind, index)); return target
        class Batch:
            def to(self, value):
                events.append(('to', value)); return self
        class Prepared(Exception): pass
        def prepare(**kwargs):
            events.append(('prepare', kwargs['micro_batch'])); raise Prepared()
        module.get_device_name = lambda: 'cuda'
        def getter(): events.append(('get_device_id',)); return 3
        module.get_device_id = getter
        module.torch = types.SimpleNamespace(device=device)
        engine = types.SimpleNamespace(prepare_model_inputs=prepare)
        batch = Batch()
        method = module.FSDPEngineWithLMHead.forward_step
        with self.assertRaises(Prepared): method(engine, batch, None, True)
        self.assertEqual(events, [('get_device_id',), ('device', 'cuda', 3),
                                  ('to', target), ('prepare', batch)])
        self.assertIs(method.__wrapped__.__globals__, vars(module))
        original = ast.parse(Path(module.__file__).read_text())
        owner = next(n for n in original.body if isinstance(n, ast.ClassDef) and n.name == 'FSDPEngineWithLMHead')
        node = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == 'forward_step')
        expected = copy.deepcopy(node)
        self.adapter._rewrite_calls(expected, {'micro_batch.to(get_device_id())':
            "micro_batch.to(torch.device(device_name, get_device_id()))"})
        # The sole source-level change is the original transfer expression.
        old_calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)]
        self.assertEqual(sum(ast.unparse(n) == 'micro_batch.to(get_device_id())' for n in old_calls), 1)

    def test_response_consumers_only_change_public_offset_diff_preserving_left_shift_and_slices(self):
        class Offset(list): pass
        class Field:
            is_nested = True  # HOST metadata for the actual canonical input contract.
            def __init__(self, values, offsets): self._values, self._offsets = values, Offset(offsets)
            def values(self): return self._values
            def offsets(self): return self._offsets
        module = self.modules[self.adapter.PADDING]
        calls = []
        def diff(values):
            calls.append(tuple(values)); return [b-a for a,b in zip(values, values[1:])]
        module.torch = types.SimpleNamespace(diff=diff, jagged='jagged',
            nested=types.SimpleNamespace(as_nested_tensor=lambda rows, layout: tuple(rows)))
        mask = Field(None, [0, 3, 9]); packed = Field(Dense(list(range(24)), 'float16'), [0, 9, 24])
        original_from, original_to = module.response_from_nested, module.response_to_nested
        with self.assertRaises(AttributeError): original_from(packed, mask)
        with self.assertRaises(AttributeError): original_to(Dense([list(range(6)), list(range(6, 12))]), mask)
        os.environ[self.adapter.FLAG] = '1'; self.adapter.patch_module(module)
        rows = module.response_from_nested(packed, mask)
        self.assertEqual([row.data for row in rows], [[5, 6, 7], list(range(17, 23))])
        dense = Dense([list(range(6)), list(range(6, 12))], 'float32')
        rows = module.response_to_nested(dense, mask)
        self.assertEqual([row.data for row in rows], [[0, 1, 2], list(range(6, 12))])
        self.assertEqual(calls, [(0, 3, 9), (0, 3, 9)])
        self.assertEqual(packed.values().data, list(range(24)))
        self.assertEqual(dense.data, [list(range(6)), list(range(6, 12))])
        for name in ('response_from_nested', 'response_to_nested'):
            self.assertIs(getattr(self.modules[self.adapter.TRAINER], name), getattr(module, name))
        self.assertFalse(hasattr(mask.offsets(), 'diff'))

    def test_metrics_two_public_diff_calls_preserve_original_preface_and_global_lengths(self):
        class Offset(list): pass
        class ReachedLengths(Exception): pass
        events = []
        class Vector(list):
            def __add__(self, other): return Vector(a+b for a,b in zip(self, other))
            def tolist(self): events.append(('global_lengths', list(self))); raise ReachedLengths()
        def diff(values):
            events.append(('diff', tuple(values))); return Vector(b-a for a,b in zip(values, values[1:]))
        class Field:
            def __init__(self, offsets): self.value = Offset(offsets)
            def offsets(self): return self.value
        module = self.modules[self.adapter.TRAINER]
        module.np = types.SimpleNamespace(array=lambda values, dtype=None: list(values))
        module.torch = types.SimpleNamespace(diff=diff)
        module.tq = types.SimpleNamespace(kv_batch_get=object())
        module.get_metric_data_with_optional_routed_experts = lambda **kwargs: {
            'num_turns': types.SimpleNamespace(tolist=lambda: [1, 1]),
            'prompts': Field([0, 6, 15]), 'responses': Field([0, 3, 9])}
        self_obj = types.SimpleNamespace(config=types.SimpleNamespace(actor_rollout_ref=types.SimpleNamespace(rollout={})),
                                         _rollout_moe_lb_metrics_accumulator=object())
        batch = types.SimpleNamespace(tags=[{}, {}], keys=['a', 'b'], partition_id='HOST-only')
        original = module.PPOTrainer._compute_metrics
        with self.assertRaises(AttributeError): original(self_obj, batch, {}, {}, 1, 0)
        os.environ[self.adapter.FLAG] = '1'; self.adapter.patch_module(module)
        with self.assertRaises(ReachedLengths): module.PPOTrainer._compute_metrics(self_obj, batch, {}, {}, 1, 0)
        self.assertEqual(events, [('diff', (0, 6, 15)), ('diff', (0, 3, 9)), ('global_lengths', [9, 15])])
        self.assertIs(module.PPOTrainer._compute_metrics.__wrapped__, original)

    def test_loss_module_closure_original_defaults_alias_and_exact_expression_contract(self):
        module = self.modules[self.adapter.LOSSES]
        original = module.ppo_loss
        worker = types.ModuleType('verl.workers.engine_workers')
        worker.ppo_loss = original
        worker.value_loss = module.value_loss
        sys.modules[worker.__name__] = worker
        os.environ[self.adapter.FLAG] = '1'
        self.adapter.patch_module(self.modules[self.adapter.PADDING])
        self.assertIs(module.no_padding_2_padding, self.modules[self.adapter.PADDING].no_padding_2_padding)
        self.assertTrue(self.adapter.patch_module(module))
        replacement = module.ppo_loss
        self.assertIs(worker.ppo_loss, replacement)
        self.assertIs(worker.value_loss, module.value_loss)
        self.assertIn('_jittor_pad_data', module.value_loss.__code__.co_freevars)
        self.assertNotIn('to_padded_tensor', module.value_loss.__code__.co_names)
        self.assertIs(replacement.__wrapped__, original)
        self.assertIs(replacement.__globals__, vars(module))
        self.assertEqual(replacement.__defaults__, (None,))
        captures = dict(zip(replacement.__code__.co_freevars,
                            (c.cell_contents for c in replacement.__closure__ or ())))
        self.assertIs(captures['_jittor_pad_data'], self.adapter._padded_tensordict)
        self.assertNotIn('_jittor_pad_data', vars(module))
        self.assertFalse(self.adapter.patch_module(module))
        before = self.adapter._original_code(LOSS_ORIGINAL_SOURCE, module.__file__, None, 'ppo_loss')
        self.assertEqual(self.adapter._code_contract(original.__code__), self.adapter._code_contract(before))
        replacement.__defaults__ = ()
        with self.assertRaises(self.Unsupported): self.adapter.patch_module(module)

    def test_no_padding_consumer_two_public_diffs_keep_left_shift_and_zero_padding(self):
        class Scalar(int):
            def item(self): return int(self)
        class Vector(list):
            def __add__(self, other): return Vector(a+b for a,b in zip(self, other))
            def cumsum(self, dim):
                total=0; result=Vector()
                for x in self: total+=x; result.append(total)
                return result
            def __getitem__(self, key):
                value=super().__getitem__(key)
                return Scalar(value) if isinstance(value,int) else value
            def any(self): return any(self)
            def max(self): return Scalar(max(self))
        class Field:
            is_nested = True
            def __init__(self, values, offsets): self.v,self.o=values,offsets
            def values(self): return self.v
            def offsets(self): return self.o
        module=self.modules[self.adapter.PADDING]; calls=[]
        def diff(offsets):
            calls.append(list(offsets)); return Vector(b-a for a,b in zip(offsets, offsets[1:]))
        self.torch.eq=lambda values,target:Vector(x==target for x in values)
        self.torch.diff=diff;module.torch=self.torch;module.F=self.torch.nn.functional
        module.tu=types.SimpleNamespace(get_non_tensor_data=lambda data,key,default:data.get(key,default))
        values=Dense(list(range(13)), 'float16', grad=True)
        packed=Field(values, Vector([0,6,13]))
        data={'prompts':Field(None,Vector([0,4,8])), 'responses':Field(None,Vector([0,2,5])), 'max_response_len':3}
        original=module.no_padding_2_padding
        with self.assertRaises(AttributeError): original(packed,data)
        os.environ[self.adapter.FLAG]='1';self.adapter.patch_module(module)
        output=module.no_padding_2_padding(packed,data)
        self.assertEqual(output.data, [[3,4,0],[9,10,11]])
        self.assertEqual((output.dtype,output.device,output.requires_grad), ('float16','cuda:0',True))
        self.assertEqual(values.data,list(range(13)))
        self.assertEqual(calls,[[0,4,8],[0,2,5]])
        self.assertIs(self.modules[self.adapter.LOSSES].no_padding_2_padding,module.no_padding_2_padding)

    def test_flag_default_off_and_only_known_consumers_are_registered(self):
        callbacks = []; self.adapter.register(lambda *args: callbacks.append(args))
        self.assertEqual(callbacks, [])
        os.environ[self.adapter.FLAG] = '1'; self.adapter.register(lambda *args: callbacks.append(args))
        self.assertEqual([name for name, callback in callbacks], [self.adapter.PADDING, self.adapter.ENGINE, self.adapter.TRAINER, self.adapter.LOSSES])
        os.environ[self.adapter.FLAG] = 'yes'
        with self.assertRaises(self.Unsupported): self.adapter.register(lambda *args: None)

    def test_trainer_scalar_padding_uses_actual_rows_all_dtypes_and_preserves_grad_metadata(self):
        for dtype in ('bool', 'int64', 'float16', 'float32'):
            with self.subTest(dtype=dtype):
                values = Dense([1, 2, 3, 4, 5], dtype, grad=dtype.startswith('float'))
                field = Nested(values, [0, 2, 5])
                result = self.adapter._padded_scalar_field(field, self.torch, 2)
                self.assertEqual(result.data, [[1, 2, 0], [3, 4, 5]])
                self.assertEqual((result.dtype, result.device, result.requires_grad),
                                 (dtype, values.device, values.requires_grad))
                self.assertEqual(values.data, [1, 2, 3, 4, 5])
                self.assertEqual(field.offsets().data, [0, 2, 5])

    def test_trainer_scalar_padding_rejects_holes_foreign_rows_and_incomplete_offsets(self):
        for damage in ('end', 'order', 'holes', 'row_dtype', 'row_device', 'row_length', 'batch', 'rank'):
            with self.subTest(damage=damage):
                field = Nested(Dense([1, 2, 3, 4, 5], 'float32'), [0, 2, 5])
                batch = 2
                if damage == 'end': field.offsets().data[-1] = 4
                elif damage == 'order': field.offsets().data[1] = 6
                elif damage == 'holes': field.counts = Dense([1, 3])
                elif damage == 'row_dtype': field.rows[0].dtype = 'float16'
                elif damage == 'row_device': field.rows[0].device = 'cpu'
                elif damage == 'row_length': field.rows[0].data.append(0)
                elif damage == 'batch': batch = 3
                elif damage == 'rank': field.shape = (2, 4, -1)
                with self.assertRaises(ValueError): self.adapter._padded_scalar_field(field, self.torch, batch)

    def test_private_trainer_apply_preserves_dense_non_tensor_identity_and_batch(self):
        class NonTensor: pass
        class TD(dict):
            batch_size = (2,)
            def apply(self, fn): return TD({key: fn(value) for key, value in self.items()})
        td = types.ModuleType('tensordict'); td.__version__ = '0.10.0'
        td.TensorDict, td.NonTensorDataBase = TD, NonTensor
        sys.modules['tensordict'] = td
        dense, marker = Dense([[7], [8]]), NonTensor()
        source = TD(log_probs=Nested(Dense([1, 2, 3, 4, 5], 'float16'), [0, 2, 5]),
                    dense=dense, marker=marker)
        result = self.adapter._padded_tensordict(source, self.torch)
        self.assertEqual(result['log_probs'].data, [[1, 2, 0], [3, 4, 5]])
        self.assertIs(result['dense'], dense); self.assertIs(result['marker'], marker)
        self.assertIsInstance(source['log_probs'], Nested)
        source['unknown'] = object()
        with self.assertRaises(TypeError): self.adapter._padded_tensordict(source, self.torch)
        del source['unknown']; td.__version__ = '0.10.1'
        with self.assertRaises(self.Unsupported): self.adapter._padded_tensordict(source, self.torch)

    def test_trainer_three_padding_consumers_change_only_exact_RHS_and_old_metrics_diff(self):
        module = self.modules[self.adapter.TRAINER]
        source = Path(module.__file__).read_text(); tree = ast.parse(source)
        owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PPOTrainer')
        os.environ[self.adapter.FLAG] = '1'; self.adapter.patch_module(module)
        for name in ('_compute_old_log_prob', '_compute_advantage', '_compute_metrics'):
            with self.subTest(method=name):
                original_node = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name)
                matches = [n for n in ast.walk(original_node) if isinstance(n, ast.Call)
                           and ast.unparse(n) == 'data.to_padded_tensor()']
                self.assertEqual(len(matches), 1)
                actual = getattr(module.PPOTrainer, name)
                closure = dict(zip(actual.__code__.co_freevars, (c.cell_contents for c in actual.__closure__)))
                self.assertIs(closure['_jittor_pad_data'], self.adapter._padded_tensordict)
                self.assertIs(actual.__wrapped__.__globals__, vars(module))
        self.assertFalse(hasattr(Torch, 'nested'))


    def test_report_detach_preserves_original_metadata_and_live_values(self):
        def construct(values, *, offsets, lengths, jagged_dim):
            self.assertEqual(jagged_dim, 1)
            result = Nested(values, offsets.data); result.starts = offsets; result.counts = lengths
            return result
        self.torch.nested = types.SimpleNamespace(nested_tensor_from_jagged=construct)
        original = self.modules[self.adapter.ENGINE].detach_tree
        values = Dense([1, 2, 3, 4, 5], 'float16', grad=True)
        field = Nested(values, [0, 2, 5]); field.offsets().device = 'cpu'
        dense = Dense([7], 'float32', grad=True); marker = object()
        source = {'log_probs': field, 'other': [dense, (marker,)]}
        self.assertIs(original(source)['log_probs'], field)
        result = self.adapter._detached_report(source, original, self.torch)
        self.assertIsNot(result['log_probs'], field)
        self.assertIs(result['log_probs'].offsets(), field.offsets())
        self.assertIs(result['log_probs'].lengths(), field.lengths())
        self.assertFalse(result['log_probs'].values().requires_grad)
        self.assertFalse(result['other'][0].requires_grad)
        self.assertIs(result['other'][1][0], marker)
        self.assertTrue(values.requires_grad); self.assertTrue(dense.requires_grad)
        self.assertEqual(result['log_probs'].values().data, values.data)
        os.environ[self.adapter.FLAG] = '1'
        module = self.modules[self.adapter.ENGINE]
        self.adapter.patch_module(module)
        patched = module.FSDPEngineWithLMHead.forward_step
        captures = dict(zip(patched.__code__.co_freevars,
                            (cell.cell_contents for cell in patched.__closure__)))
        self.assertIs(captures['_jittor_detach_report'], self.adapter._detached_report)
        self.assertNotIn('_jittor_detach_report', vars(module))
        self.assertIs(module.detach_tree, original)

    def test_report_detach_rejects_geometry_and_original_helper_mutation(self):
        original = self.modules[self.adapter.ENGINE].detach_tree
        for damage in ('holes', 'end', 'rank', 'integer'):
            with self.subTest(damage=damage):
                field = Nested(Dense([1, 2, 3, 4, 5], 'float16', grad=True), [0, 2, 5])
                if damage == 'holes': field.counts = Dense([2, 3])
                elif damage == 'end': field.offsets().data[-1] = 4
                elif damage == 'rank': field.shape = (2, 1, -1)
                elif damage == 'integer': field.values().dtype = 'int64'
                with self.assertRaises(ValueError): self.adapter._detached_report(field, original, self.torch)
        os.environ[self.adapter.FLAG] = '1'
        module = self.modules[self.adapter.ENGINE]
        module.detach_tree = lambda value: value
        with self.assertRaises(self.Unsupported): self.adapter.patch_module(module)

    def test_rollout_logger_only_pads_scalar_scores_before_public_sum_and_preserves_sorting(self):
        class NonTensor: pass
        class TD(dict):
            batch_size = (2,)
            def select(self, *names): return TD({name: self[name] for name in names})
            def apply(self, fn): return TD({name: fn(value) for name, value in self.items()})
        td = types.ModuleType('tensordict'); td.TensorDict = TD; td.NonTensorDataBase = NonTensor
        td.__version__ = '0.10.0'; sys.modules['tensordict'] = td
        field = Nested(Dense([1, 2, 3, 4, 5], 'float32', device='cpu'), [0, 2, 5])
        class Prompt:
            def to_padded_tensor(self, padding): return Dense([[7, 8], [9, 0]], device='cpu')
        class UID:
            def tolist(self): return ['B', 'A']
        def data(): return TD(uid=UID(), prompts=Prompt(), responses=Prompt(), rm_scores=field)
        def sum_rows(value, dim):
            self.assertEqual(dim, 1)
            return Dense([sum(row) for row in value.data], value.dtype, value.device, value.requires_grad)
        module = self.modules[self.adapter.TRAINER]
        module.marked_timer = lambda *a, **kw: contextlib.nullcontext()
        module.tq = types.SimpleNamespace(kv_batch_get=lambda **kw: data())
        self.torch.sum = sum_rows; module.torch = self.torch
        dumped = []; harness = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
            pad_token_id=0, decode=lambda value, **kw: str(value.data)),
            _dump_generations=lambda **kw: dumped.append(kw))
        batch = types.SimpleNamespace(keys=['sample_1_0', 'sample_0_0'], partition_id='HOST')
        original = module.PPOTrainer._log_rollout_data
        with self.assertRaises(AttributeError): original(harness, batch, {}, 'HOST-output')
        os.environ[self.adapter.FLAG] = '1'; self.adapter.patch_module(module)
        method = module.PPOTrainer._log_rollout_data
        method(harness, batch, {}, 'HOST-output')
        self.assertEqual(dumped[0]['scores'], [12, 3])
        self.assertEqual(dumped[0]['reward_extra_infos_dict']['uid'], ['sample_0_0', 'sample_1_0'])
        self.assertEqual(field.values().data, [1, 2, 3, 4, 5])
        self.assertEqual(field.offsets().data, [0, 2, 5])
        self.assertIs(method.__wrapped__, original)
        self.assertIs(method.__globals__, vars(module))
        captures = dict(zip(method.__code__.co_freevars,
                            (cell.cell_contents for cell in method.__closure__)))
        self.assertIs(captures['_jittor_pad_data'], self.adapter._padded_tensordict)
        self.assertNotIn('_jittor_pad_data', vars(module))
        self.assertFalse(self.adapter.patch_module(module))

if __name__ == '__main__':
    unittest.main()
