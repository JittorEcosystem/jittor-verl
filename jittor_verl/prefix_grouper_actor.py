"""Opt-in, source-pinned verl PrefixGrouper Actor input/output glue.

The original grouping, positions, attention, output unpacking, logits processing,
loss, synchronization and optimizer remain their real upstream implementations.
This module supplies the missing private engine consumer, not an attention
implementation. Initial scope: verl 0.9.1/1876, Transformers 5.9.0, official
PrefixGrouper 0.0.1.post1, dense Qwen3/SDPA/FSDP2/static complete UID groups.
Normal package build and metadata contracts are not a CUDA/training result.
"""
from dataclasses import is_dataclass, replace as dataclass_replace
from functools import partial, wraps
import hashlib
import inspect
import os
from pathlib import Path
import sys
import types
import weakref

from ._common import require_version, required_patch, replace, UnsupportedAdapterVersion

SUPPORTED_VERSIONS = frozenset(("0.9.1",))
SUPPORTED_TRANSFORMERS = frozenset(("5.9.0",))
SUPPORTED_PREFIX_GROUPER = frozenset(("0.0.1.post1",))
FLAG = "JITTOR_VERL_PREFIX_GROUPER_CONSUMER"
POLICY = "verl_1876_original_prefix_grouper_actor_consumer_v1"
WORKERS = "verl.workers.engine_workers"
ENGINE = "verl.workers.engine.fsdp.transformer_impl"
HELPERS = "verl.trainer.ppo.prefix_grouper_utils"
MONKEY = "verl.models.transformers.monkey_patch"
LOSS = "verl.workers.utils.losses"
SOURCES = {
    WORKERS: "ff9a0ebd003e52a4c6d9c14d853df8d624dd6f5f514b456ca0ccc09510e31265",
    ENGINE: "79d8779fb2a0b8a1ac7b3ec85fba2521ac8cae079925a497c4366fd77f8abfbe",
    HELPERS: "22f66f26c8c918f7ecf5e8522ed434f40e94660733b1f3dadfd31ff8b7699db0",
    MONKEY: "13e502a0a7b1470fe37bc98a24f221719e312b3146c6fc9bac91a738f80d2783",
    LOSS: "c6dfeb10900054e96b432633b975f3e3a535d3358a4ad13eeda9f730c5942d4a",
    "transformers.utils.generic": "de01f256c2022945d3456057e107df93bd97eba71485acccf9abed96093c126e",
}
# Exact function-source hashes are filled from the pinned original source,
# including original decorators/indentation, by the normal source-freeze tool.
FUNCTION_SOURCES = {'verl.workers.engine_workers:TrainingWorker.set_loss_fn': 'e9304c63648d4e83e0be4f818d21cbe182d2f6a69104d27038a2c912be3c3d20', 'verl.workers.engine.fsdp.transformer_impl:FSDPEngineWithLMHead.prepare_model_inputs': 'e7a30a3b61b58c8bdc281fd900bf03e82d07517b38953c03cc15e93da7950858', 'verl.workers.engine.fsdp.transformer_impl:FSDPEngineWithLMHead.prepare_model_outputs': '5239f536e8f617e3538cc0aa2c4aaf7d4d27e59877abb40abe635e6a2d46c7ce'}
_RECORD = "_jittor_verl_prefix_grouper_restore_v1"
_ATTENTION_OWNER = ("jittor_verl", POLICY, "original_attention_registry")
_ENGINE_POLICIES = weakref.WeakKeyDictionary()
_ATTENTION_ACTIVE = False


def enabled():
    value = os.environ.get(FLAG, "0")
    if value not in ("0", "1"):
        raise UnsupportedAdapterVersion(FLAG + " must be absent, 0 or 1")
    return value == "1"


def group_slices(uids, rollout_n):
    """Validate complete contiguous UID groups; do not create model indices."""
    if type(rollout_n) is not int or rollout_n < 2:
        raise ValueError("PrefixGrouper requires real rollout.n >= 2")
    if not isinstance(uids, (list, tuple)) or not uids or any(type(x) is not str for x in uids):
        raise ValueError("PrefixGrouper requires the original nonempty string UID rows")
    result = []
    start = 0
    seen = set()
    for end in range(1, len(uids) + 1):
        if end < len(uids) and uids[end] == uids[start]:
            continue
        uid = uids[start]
        if uid in seen:
            raise ValueError("PrefixGrouper UID rows must remain contiguous")
        if end - start != rollout_n:
            raise ValueError("PrefixGrouper microbatch must preserve each complete rollout.n group")
        seen.add(uid)
        result.append((start, end))
        start = end
    return tuple(result)


def validate_shapes(prompt_shape, response_shape, mask_shape, uids_length):
    """Pure shape validation; no grouping/attention computation is reproduced."""
    if any(len(x) != 2 for x in (prompt_shape, response_shape, mask_shape)):
        raise ValueError("PrefixGrouper initial scope requires rank-two dense prompt/response/mask")
    if (prompt_shape[0] != response_shape[0] or tuple(mask_shape) != tuple(response_shape)
            or prompt_shape[0] != uids_length or min(prompt_shape + response_shape) <= 0):
        raise ValueError("PrefixGrouper prompt/response/mask batch or length differs")


def validate_policy(*, strategy, model_type, attention, dynamic, remove_padding,
                    fused, sp_size, rollout_n, train_micro, infer_micro, pad_token_id):
    """Validate actual private configuration without importing a framework."""
    if strategy != "fsdp2" or model_type != "qwen3" or attention != "sdpa":
        raise NotImplementedError("PrefixGrouper consumer initially supports dense Qwen3/SDPA/FSDP2 only")
    if dynamic is not False or remove_padding is not False or fused is not False or sp_size != 1:
        raise NotImplementedError("PrefixGrouper requires static batch, padded unfused model and SP1")
    if type(rollout_n) is not int or rollout_n < 2:
        raise ValueError("PrefixGrouper requires rollout.n >= 2")
    for size in (train_micro, infer_micro):
        if type(size) is not int or size <= 0 or size % rollout_n:
            raise ValueError("PrefixGrouper training/inference microbatch must contain complete UID groups")
    if type(pad_token_id) is not int or pad_token_id < 0:
        raise ValueError("PrefixGrouper requires the real tokenizer/model pad token ID")
    return {"rollout_n": rollout_n, "pad_token_id": pad_token_id}


def _check_module(module, name):
    if (not isinstance(module, types.ModuleType) or module.__name__ != name
            or sys.modules.get(name) is not module):
        raise UnsupportedAdapterVersion("PrefixGrouper module ownership differs: " + name)
    path = inspect.getsourcefile(module)
    if not path or hashlib.sha256(Path(path).read_bytes()).hexdigest() != SOURCES[name]:
        raise UnsupportedAdapterVersion("PrefixGrouper source SHA256 differs: " + name)


def _check_method(module, cls_name, name):
    cls = vars(module).get(cls_name)
    if not isinstance(cls, type) or cls.__module__ != module.__name__:
        raise UnsupportedAdapterVersion("PrefixGrouper class owner differs: " + cls_name)
    current = vars(cls).get(name)
    if getattr(current, "_jittor_verl_prefix_consumer", None) == POLICY:
        original = current._jittor_verl_original
    else:
        original = current
    unwrapped = inspect.unwrap(original)
    key = module.__name__ + ":" + cls_name + "." + name
    if (not isinstance(unwrapped, types.FunctionType) or unwrapped.__module__ != module.__name__
            or unwrapped.__globals__ is not vars(module)
            or hashlib.sha256(inspect.getsource(unwrapped).encode()).hexdigest() != FUNCTION_SOURCES[key]):
        raise UnsupportedAdapterVersion("PrefixGrouper method source differs: " + key)
    if current is not original:
        if current.__wrapped__ is not original:
            raise UnsupportedAdapterVersion("PrefixGrouper owned wrapper identity differs")
        return cls, original, None
    return cls, original, current


def _dependencies():
    require_version("verl", SUPPORTED_VERSIONS)
    require_version("transformers", SUPPORTED_TRANSFORMERS)
    import prefix_grouper
    from verl.trainer.ppo import prefix_grouper_utils
    from verl.models.transformers import monkey_patch
    from transformers.utils import generic
    require_version("prefix_grouper", SUPPORTED_PREFIX_GROUPER)
    _check_module(prefix_grouper_utils, HELPERS)
    _check_module(monkey_patch, MONKEY)
    _check_module(generic, "transformers.utils.generic")
    return prefix_grouper_utils, monkey_patch


def _sdpa_protocol_factory(original_factory, original_sdpa, prepare_causal_mask):
    """Bridge the original PG two-dimensional padding mask to HF causal SDPA."""
    def factory(original_fn):
        if original_fn is not original_sdpa:
            return original_factory(original_fn)
        @wraps(original_fn)
        def pg_attention(module, query, key, value, mask, *args, **kwargs):
            if mask.ndim != 2 or tuple(mask.shape) != (query.shape[0], key.shape[2]):
                raise ValueError("PG attention requires its actual two-dimensional padding mask")
            past = key.shape[2] - query.shape[2]
            if past < 0:
                raise ValueError("PG attention has more queries than key/value tokens")
            # Reuse the exact HF causal+padding helper, including the real
            # prefix cache offset for suffix queries; no new attention math.
            converted = prepare_causal_mask(mask, (query.shape[0], query.shape[2]),
                                            query, past,
                                            sliding_window=getattr(module, "sliding_window", None))
            if tuple(converted.shape) != (query.shape[0], 1, query.shape[2], key.shape[2]):
                raise ValueError("Original HF causal mask shape differs")
            result, weights = original_fn(module, query, key, value, converted, *args, **kwargs)
            return result, weights
        grouped = original_factory(pg_attention)
        ungrouped = original_factory(original_fn)
        @wraps(original_fn)
        def routed_attention(module, query, key, value, mask, *args, **kwargs):
            pg = kwargs.get("prefix_grouper")
            delegate = ungrouped if pg is None else grouped
            result = delegate(module, query, key, value, mask, *args, **kwargs)
            root = os.environ.get("JITTOR_VERL_PREFIX_GROUPER_EVIDENCE_DIR")
            if root:
                import json, time
                destination = Path(root)
                if not destination.is_absolute():
                    raise ValueError("PrefixGrouper evidence directory must be absolute")
                destination.mkdir(parents=True, exist_ok=True)
                record = dict(event="original_sdpa_route_return", time=time.time(), pid=os.getpid(),
                              route="ordinary_original_sdpa" if pg is None else "original_prefix_grouper_sdpa",
                              actual_query_shape=list(query.shape), actual_query_dtype=str(query.dtype),
                              actual_query_device=str(query.device),
                              original_mask_shape=None if mask is None else list(mask.shape),
                              original_mask_dtype=None if mask is None else str(mask.dtype),
                              original_mask_device=None if mask is None else str(mask.device),
                              actual_output_shape=list(result[0].shape),
                              actual_output_dtype=str(result[0].dtype),
                              actual_output_device=str(result[0].device),
                              original_padding_and_causal_mask_unchanged=pg is None)
                with (destination / ("attention-route-" + str(os.getpid()) + ".jsonl")).open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
            return result
        return routed_attention
    return factory


def _activate_original_attention(monkey):
    """Own only the exact upstream registry writes; no replacement attention."""
    global _ATTENTION_ACTIVE
    if _ATTENTION_ACTIVE:
        return
    from jittor.compat.module_patcher import runtime_hook
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.integrations import sdpa_attention
    from transformers import modeling_attn_mask_utils
    from jittor.compat.module_patcher import patch_method, restore_method
    for module, expected in ((sdpa_attention, "87f933d1a2d8508df572da5c0748c6b24c22ff2b625796949957dcd86cc57564"), (modeling_attn_mask_utils, "79b15556230bc6ef3ebfa50c53e8ddf91c1587202dd965f49c79519a7306d05f")):
        path = inspect.getsourcefile(module)
        if not path or hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise UnsupportedAdapterVersion("PG HF attention protocol source differs: " + module.__name__)
    registry = ALL_ATTENTION_FUNCTIONS
    # This is the pinned TF5.9 private registry storage, not framework state.
    local = vars(registry).get("_local_mapping")
    if not isinstance(local, dict):
        raise UnsupportedAdapterVersion("Transformers attention registry storage differs")
    if vars(monkey).get("_PREFIX_GROUPER_PATCHED") is not False:
        raise UnsupportedAdapterVersion("An external PrefixGrouper attention patch is already active")
    before_local = local.copy()
    before_module = vars(monkey).copy()
    with runtime_hook(_ATTENTION_OWNER) as hook:
        original_factory = monkey._create_prefix_grouper_wrapper
        factory_patch = patch_method(monkey, "_create_prefix_grouper_wrapper",
            _sdpa_protocol_factory(original_factory, sdpa_attention.sdpa_attention_forward,
                                   modeling_attn_mask_utils._prepare_4d_causal_attention_mask),
            expected=original_factory)
        try:
            monkey.apply_prefix_grouper_patch()
        finally:
            if not restore_method(factory_patch):
                raise UnsupportedAdapterVersion("PG attention factory changed during activation")
            # Also register partial original writes if upstream raises.
            hook.record_mapping_diffs(local, before_local)
            hook.record_mapping_diffs(vars(monkey), before_module)
        if vars(monkey).get("_PREFIX_GROUPER_PATCHED") is not True:
            raise UnsupportedAdapterVersion("Original PrefixGrouper patch did not activate")
    _ATTENTION_ACTIVE = True


def _release_owned_attention():
    global _ATTENTION_ACTIVE
    from jittor.compat.module_patcher import release_runtime_hooks
    release_runtime_hooks(_ATTENTION_OWNER)
    _ATTENTION_ACTIVE = False
    _ENGINE_POLICIES.clear()


def _configured_policy(engine, config):
    hf = engine.model_config.hf_config
    policy = validate_policy(
        strategy=engine.engine_config.strategy, model_type=hf.model_type,
        attention=hf._attn_implementation, dynamic=config.use_dynamic_bsz,
        remove_padding=engine.use_remove_padding, fused=engine.model_config.use_fused_kernels,
        sp_size=engine.ulysses_sequence_parallel_size, rollout_n=config.rollout_n,
        train_micro=config.ppo_micro_batch_size_per_gpu,
        infer_micro=engine.engine_config.infer_micro_batch_size_per_gpu,
        pad_token_id=hf.pad_token_id,
    )
    if engine.__class__.__name__ != "FSDPEngineWithLMHead":
        raise NotImplementedError("PrefixGrouper requires the original LM-head FSDP engine")
    return policy


def _wrap_set_loss(original):
    @wraps(original)
    def set_loss_fn(self, loss_fn):
        if not isinstance(loss_fn, partial) or "config" not in (loss_fn.keywords or {}):
            # Other callers are unchanged unless they claim prefix mode via the
            # real original actor configuration. No inference from arbitrary attrs.
            _ENGINE_POLICIES.pop(self.engine, None)
            return original(self, loss_fn)
        config = loss_fn.keywords["config"]
        if getattr(config, "use_prefix_grouper", False) is not True:
            _ENGINE_POLICIES.pop(self.engine, None)
            return original(self, loss_fn)
        from verl.workers.utils import losses
        _check_module(losses, LOSS)
        if loss_fn.func is not losses.ppo_loss:
            raise NotImplementedError("PrefixGrouper initial consumer preserves the original PPO/GRPO loss only")
        policy = _configured_policy(self.engine, config)
        helpers, monkey = _dependencies()
        _activate_original_attention(monkey)
        result = original(self, loss_fn)
        _ENGINE_POLICIES[self.engine] = policy
        return result
    return set_loss_fn


def stable_group_permutation(uids, rollout_n):
    """Stable local representation permutation; never create or replace UID values."""
    if type(rollout_n) is not int or rollout_n < 2:
        raise ValueError("PrefixGrouper requires actual rollout.n >= 2")
    if not isinstance(uids, (list, tuple)) or not uids or any(type(x) is not str for x in uids):
        raise ValueError("PrefixGrouper requires actual nonempty string UID rows")
    members = {}
    for index, uid in enumerate(uids):
        members.setdefault(uid, []).append(index)
    if any(len(indices) != rollout_n for indices in members.values()):
        raise ValueError("PrefixGrouper actual UID group has missing or extra siblings")
    order = tuple(index for indices in members.values() for index in indices)
    inverse = [0] * len(order)
    for grouped, original in enumerate(order):
        inverse[original] = grouped
    grouped_uids = [uids[index] for index in order]
    return order, tuple(inverse), group_slices(grouped_uids, rollout_n)


def _padded_rows(value, padding, device):
    """Use the public real Tensor/NJT conversion; no arbitrary duck-typed values."""
    import torch
    is_tensor = isinstance(value, torch.Tensor)
    is_jagged = is_tensor and value.is_nested and value.layout == torch.jagged
    # Query the already loaded public frontend without importing Jittor in
    # an independent native PyTorch process.
    frontend = sys.modules.get("jittor.compat.torch")
    if frontend is not None and frontend.namespace_owner(torch) is not None:
        is_jagged = is_jagged or isinstance(value, frontend.nested_tensor_type())
    if is_jagged:
        original = value.to(device=device)
        lengths = original.lengths()
        lengths = original.offsets().diff() if lengths is None else lengths
        actual_lengths = tuple(int(x) for x in lengths.tolist())
        return original.to_padded_tensor(padding=padding), actual_lengths
    if not is_tensor or value.is_nested or value.ndim != 2:
        raise ValueError("PrefixGrouper requires real dense rank2 or public jagged Tensor rows")
    return value.to(device=device), None


def _micro_batch(engine, micro_batch, policy, original_model_inputs):
    from verl.utils import tensordict_utils as tu
    import torch
    uids = tu.get(micro_batch, "uid")
    evidence_root = os.environ.get("JITTOR_VERL_PREFIX_GROUPER_EVIDENCE_DIR")
    if evidence_root:
        from pathlib import Path
        import json, time
        destination = Path(evidence_root)
        if not destination.is_absolute():
            raise ValueError("PrefixGrouper evidence directory must be absolute")
        destination.mkdir(parents=True, exist_ok=True)
        actual_uids = list(uids) if isinstance(uids, (tuple, list)) and all(type(x) is str for x in uids) else None
        snapshot = dict(phase="before_sibling_validation", time=time.time(), pid=os.getpid(),
                        original_uid=actual_uids, actual_uid_type=type(uids).__module__+"."+type(uids).__qualname__,
                        original_keys=list(micro_batch.keys()), requested_rollout_n=policy["rollout_n"],
                        original_model_ids_shape=list(original_model_inputs["input_ids"].shape),
                        original_batch_untouched=True)
        with (destination / ("source-uid-" + str(os.getpid()) + ".jsonl")).open("a") as stream:
            stream.write(json.dumps(snapshot) + "\n")
    order, inverse, groups = stable_group_permutation(uids, policy["rollout_n"])
    actual_ids = original_model_inputs["input_ids"]
    full_mask = original_model_inputs["attention_mask"]
    if (not isinstance(actual_ids, torch.Tensor) or actual_ids.is_nested
            or actual_ids.ndim != 2 or actual_ids.device.type != "cuda"
            or not isinstance(full_mask, torch.Tensor) or full_mask.is_nested
            or tuple(full_mask.shape) != tuple(actual_ids.shape)
            or full_mask.device != actual_ids.device):
        raise ValueError("PrefixGrouper requires the original real padded CUDA model input IDs and mask")
    device = actual_ids.device
    total_lengths = tuple(int(x) for x in full_mask.sum(dim=-1).tolist())
    prompts, prompt_lengths = _padded_rows(micro_batch["prompts"], policy["pad_token_id"], device)
    responses, response_lengths = _padded_rows(micro_batch["responses"], policy["pad_token_id"], device)
    response_mask, mask_lengths = _padded_rows(micro_batch["response_mask"], 0, device)
    validate_shapes(tuple(prompts.shape), tuple(responses.shape), tuple(response_mask.shape), len(uids))
    prefix_mask = prompts.ne(policy["pad_token_id"])
    observed_prompt_lengths = tuple(int(x) for x in prefix_mask.sum(dim=-1).tolist())
    if prompt_lengths is None:
        prompt_lengths = observed_prompt_lengths
    if prompt_lengths != observed_prompt_lengths:
        raise ValueError("Original PG pad-token mask differs from actual prompt offsets/lengths")
    if response_lengths is None:
        response_lengths = tuple(total - prompt for total, prompt in zip(total_lengths, prompt_lengths))
    if mask_lengths is not None and mask_lengths != response_lengths:
        raise ValueError("Original response mask and responses have different actual jagged lengths")
    if len(total_lengths) != len(uids) or any(p <= 0 or r <= 0 or p + r != total
            for p, r, total in zip(prompt_lengths, response_lengths, total_lengths)):
        raise ValueError("Original model offsets differ from true prompt plus response spans")
    for row, (plen, rlen) in enumerate(zip(prompt_lengths, response_lengths)):
        if (plen > prompts.shape[1] or rlen > responses.shape[1]
                or not torch.equal(actual_ids[row, :plen], prompts[row, :plen])
                or not torch.equal(actual_ids[row, plen:plen+rlen], responses[row, :rlen])):
            raise ValueError("Real prompt/response tokens differ from original model input spans")
        if not bool(full_mask[row, :plen+rlen].all().item()) or bool(full_mask[row, plen+rlen:].any().item()):
            raise ValueError("Original padded model mask is inconsistent with actual row lengths")
    grouped_uids = [uids[index] for index in order]
    identity = order == tuple(range(len(uids)))
    if not identity:
        indices = torch.tensor(order, dtype=torch.long, device=device)
        prompts = prompts.index_select(0, indices)
        responses = responses.index_select(0, indices)
        response_mask = response_mask.index_select(0, indices)
        prefix_mask = prefix_mask.index_select(0, indices)
    for first, end in groups:
        for row in range(first + 1, end):
            if (not torch.equal(prompts[first], prompts[row])
                    or not torch.equal(prefix_mask[first], prefix_mask[row])):
                raise ValueError("Same actual UID has differing real prompt token IDs/mask")
    root = os.environ.get("JITTOR_VERL_PREFIX_GROUPER_EVIDENCE_DIR")
    if root:
        from pathlib import Path
        import json, time
        destination = Path(root)
        if not destination.is_absolute():
            raise ValueError("PrefixGrouper evidence directory must be absolute")
        destination.mkdir(parents=True, exist_ok=True)
        record = dict(time=time.time(), pid=os.getpid(), original_uid=list(uids),
                      local_grouped_uid=grouped_uids, local_gather=list(order),
                      output_inverse=list(inverse), group_sizes=[b-a for a,b in groups],
                      original_batch_untouched=True, prompt_lengths=list(prompt_lengths),
                      response_lengths=list(response_lengths), actual_device=str(device),
                      prompt_dtype=str(prompts.dtype), response_dtype=str(responses.dtype),
                      source_scope="actual original field IDs; local representation only; original output order restored")
        with (destination / ("layout-" + str(os.getpid()) + ".jsonl")).open("a") as stream:
            stream.write(json.dumps(record) + "\n")
    return {"prompts": prompts, "responses": responses, "response_mask": response_mask,
            "uid": grouped_uids, "pad_token_id": policy["pad_token_id"]}, groups, (None if identity else inverse)


def _wrap_inputs(original):
    @wraps(original)
    def prepare_model_inputs(self, micro_batch):
        policy = _ENGINE_POLICIES.get(self)
        if policy is None:
            return original(self, micro_batch)
        helpers, unused_monkey = _dependencies()
        model_inputs, output_args = original(self, micro_batch)
        original_full_length = model_inputs["input_ids"].shape[1]
        rows, groups, inverse = _micro_batch(self, micro_batch, policy, model_inputs)
        if set(model_inputs) != {"input_ids", "attention_mask", "position_ids"}:
            raise NotImplementedError("PrefixGrouper initial scope excludes additional/multimodal model inputs")
        if _RECORD in output_args:
            raise UnsupportedAdapterVersion("PrefixGrouper per-call restoration key collision")
        pg, ids, mask, positions, unused_responses, unused_response_mask = helpers.build_pg_from_micro_batch(
            rows, pad_token_id=policy["pad_token_id"], padding_mode="right")
        expected_sizes = [end - first for first, end in groups]
        actual_sizes = [len(info.suffix_lens) for info in pg.group_info]
        if actual_sizes != expected_sizes or not all(size > 1 for size in actual_sizes):
            raise ValueError("Original PrefixGrouper did not preserve the actual complete UID groups")
        model_inputs = dict(model_inputs, input_ids=ids, attention_mask=mask, position_ids=positions,
                            prefix_grouper=pg)
        output_args = dict(output_args)
        output_args[_RECORD] = (pg, len(rows["uid"]), original_full_length, inverse)
        return model_inputs, output_args
    return prepare_model_inputs


def _wrap_outputs(original):
    @wraps(original)
    def prepare_model_outputs(self, output, output_args, micro_batch, logits_processor_func):
        record = output_args.get(_RECORD)
        if record is None:
            return original(self, output, output_args, micro_batch, logits_processor_func)
        from transformers.modeling_outputs import CausalLMOutputWithPast
        if type(output) is not CausalLMOutputWithPast or not is_dataclass(output):
            raise NotImplementedError("PrefixGrouper requires the original Qwen3 causal LM output dataclass")
        pg, batch_size, full_max_length, inverse = record
        prefix, prefix_mask, suffix, suffix_mask = pg.split_output(output.logits, include_prefix_last=0)
        joined_logits = pg.batch_repeat_cat(prefix, suffix, cat_dim=1)
        joined_mask = pg.batch_repeat_cat(prefix_mask, suffix_mask, cat_dim=1)
        restored_logits = pg.convert_padding(joined_logits, joined_mask, padding_mode="right")
        if (restored_logits.shape[:2] != (batch_size, full_max_length)
                or restored_logits.shape[-1] != output.logits.shape[-1]
                or restored_logits.dtype != output.logits.dtype
                or restored_logits.device != output.logits.device):
            raise ValueError("PrefixGrouper restoration differs from original full-sequence logits layout")
        if inverse is not None:
            import torch
            restored_logits = restored_logits.index_select(
                0, torch.tensor(inverse, dtype=torch.long, device=restored_logits.device))
        restored_output = dataclass_replace(output, logits=restored_logits)
        # All original fields are retained, including genuine None fields.
        clean_args = {key: value for key, value in output_args.items() if key != _RECORD}
        return original(self, restored_output, clean_args, micro_batch, logits_processor_func)
    return prepare_model_outputs


def _wrap_owned(original, factory):
    result = factory(original)
    result._jittor_verl_prefix_consumer = POLICY
    result._jittor_verl_original = original
    return result


@required_patch
def patch_workers(module):
    if not enabled():
        return False
    require_version("verl", SUPPORTED_VERSIONS)
    _check_module(module, WORKERS)
    cls, original, current = _check_method(module, "TrainingWorker", "set_loss_fn")
    if current is None:
        return False
    from jittor.compat.module_patcher import current_runtime_hook
    hook = current_runtime_hook()
    if hook is None:
        raise RuntimeError("PrefixGrouper consumer must be installed by the public module-patcher lifecycle")
    hook.record_undo(_release_owned_attention)
    replace(cls, "set_loss_fn", _wrap_owned(original, _wrap_set_loss), current)
    return True


@required_patch
def patch_engine(module):
    if not enabled():
        return False
    require_version("verl", SUPPORTED_VERSIONS)
    _check_module(module, ENGINE)
    plans = []
    for name, factory in (("prepare_model_inputs", _wrap_inputs), ("prepare_model_outputs", _wrap_outputs)):
        cls, original, current = _check_method(module, "FSDPEngineWithLMHead", name)
        if current is not None:
            plans.append((cls, name, current, _wrap_owned(original, factory)))
    for cls, name, current, replacement in plans:
        replace(cls, name, replacement, current)
    return bool(plans)


def register(register_module_patch):
    if enabled():
        register_module_patch(WORKERS, patch_workers)
        register_module_patch(ENGINE, patch_engine)
