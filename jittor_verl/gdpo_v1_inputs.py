"""Bridge V1 GDPO inputs and the shared NPU masked mean used by PPO losses."""
import ast
from functools import update_wrapper
import hashlib
import inspect
import os
import sys

from ._common import UnsupportedAdapterVersion, require_version, required_patch, replace


_ESTIMATOR_MODULE = "verl.trainer.ppo.core_algos"
_ESTIMATOR_SHA256 = "2a394e39442e0e2a3d7d5b6728d14fba431975546adc071b94c06f321662bf43"
_HOOK = "_jittor_verl_add_gdpo_inputs"
_UID_TARGET = ast.dump(ast.parse('data.non_tensor_batch["uid"] = None').body[0].targets[0])


def add_inputs(trainer, batch, data, queue, torch, np):
    algorithm = trainer.config.algorithm
    estimator = algorithm.adv_estimator
    if getattr(estimator, "value", estimator) != "gdpo":
        return

    reward_keys = tuple(algorithm.get("gdpo_reward_keys") or ())
    fields = ["prompts", "responses"]
    colocated_reward = trainer.reward_loop_manager.reward_loop_worker_handles is None
    if reward_keys:
        fields.extend(reward_keys if colocated_reward else ("extra_fields",))
    original = queue.kv_batch_get(
        keys=batch.keys, partition_id=batch.partition_id, select_fields=fields
    )

    prompts, responses = original["prompts"], original["responses"]
    prompt_lengths = torch.diff(prompts.offsets())
    response_lengths = torch.diff(responses.offsets())
    prompts = prompts.to_padded_tensor(padding=trainer.tokenizer.pad_token_id)
    response_width = data.batch["response_mask"].size(1)
    prompt_mask = trainer._lengths_to_mask(prompt_lengths, prompts.size(1))
    response_mask = trainer._lengths_to_mask(response_lengths, response_width)
    data.batch["prompts"] = prompts
    data.batch["attention_mask"] = torch.cat((prompt_mask, response_mask), dim=1)

    if reward_keys:
        if colocated_reward:
            for key in reward_keys:
                data.non_tensor_batch[key] = np.asarray(list(original[key]))
        else:
            rows = [entry["reward_extra_info"] for entry in original["extra_fields"]]
            for key in reward_keys:
                data.non_tensor_batch[key] = np.asarray([row[key] for row in rows])


def attach_inputs(method):
    """Called by the sole verified owner of PPOTrainer._compute_advantage."""
    anchors = [
        index for index, statement in enumerate(method.body)
        if isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and ast.dump(statement.targets[0]) == _UID_TARGET
    ]
    if len(anchors) != 1 or method.decorator_list:
        raise UnsupportedAdapterVersion("unexpected verl V1 advantage input boundary")

    index = anchors[0]
    call = ast.parse(f"{_HOOK}(self, batch, data, tq, torch, np)").body[0]
    method.body.insert(index + 1, ast.copy_location(call, method.body[index]))


def _on_npu(original, torch):
    signature = inspect.signature(original)

    def estimate(*args, **kwargs):
        call = signature.bind(*args, **kwargs)
        arguments = call.arguments
        rewards = arguments["token_level_rewards"]
        destination = rewards.device
        if destination.type not in ("cpu", "npu") or not torch.npu.is_available():
            raise RuntimeError("The GDPO NPU adapter requires a visible NPU for advantage calculation")
        npu = destination if destination.type == "npu" else torch.device("npu", torch.npu.current_device())
        arguments["token_level_rewards"] = rewards.to(npu)
        mask = arguments["response_mask"].to(npu)
        # The V1 binary response mask is used for arithmetic in masked_whiten.
        # ACL cannot execute the float64 intermediate of int64.sum() + 1e-8.
        # At most 2**24 binary entries can be counted exactly in FP32. Keep
        # the separate attention mask integral for the last-token index.
        if (mask.dtype in (torch.bool, torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
                and mask.numel() <= 1 << 24):
            mask = mask.to(dtype=torch.float32)
        arguments["response_mask"] = mask
        batch = arguments.get("batch")
        if destination.type == "npu":
            return original(*call.args, **call.kwargs)
        if batch is not None:
            # This pinned estimator reads the prompt length and the response mask.
            arguments["batch"] = {
                "prompts": batch["prompts"],
                "attention_mask": batch["attention_mask"].to(npu),
            }
        advantages, returns = original(*call.args, **call.kwargs)
        if advantages.device != npu or returns.device != npu:
            raise RuntimeError("The GDPO estimator did not produce NPU tensors")
        restored = advantages.to(destination)
        return restored, restored if returns is advantages else returns.to(destination)

    estimate._jittor_verl_gdpo_npu = True
    return update_wrapper(estimate, original)


@required_patch
def patch_estimator_placement(module):
    require_version("verl", frozenset(("0.9.1",)))
    registry = module.ADV_ESTIMATOR_REGISTRY
    original = registry.get("gdpo")
    if getattr(original, "_jittor_verl_gdpo_npu", False):
        return False
    if original is not module.compute_gdpo_outcome_advantage:
        raise UnsupportedAdapterVersion("verl GDPO estimator ownership changed")
    source = inspect.getsource(original)
    if hashlib.sha256(source.encode()).hexdigest() != _ESTIMATOR_SHA256:
        raise UnsupportedAdapterVersion("verl GDPO estimator source changed")
    # verl.protocol imports torch_functional before verl sets __version__.
    # Bind through the verified core_algos owner after package initialization.
    if getattr(getattr(module, "verl_F", None), "__name__", None) != "verl.utils.torch_functional":
        raise UnsupportedAdapterVersion("verl GDPO masked mean owner changed")
    patch_actor_masked_mean(module.verl_F)
    registry["gdpo"] = _on_npu(original, module.torch)
    return True


def _npu_masked_mean(original, masked_sum, torch):
    def masked_mean(values, mask, axis=None):
        # The actor recreates a boolean mask after advantage estimation.
        # Only the count needs conversion. Keep the masked numerator unchanged.
        if mask.device.type != "npu" or mask.dtype != torch.bool or mask.numel() > 1 << 24:
            return original(values, mask, axis)
        numerator = masked_sum(values, mask, axis)
        count = mask.sum(axis=axis).to(dtype=torch.float32)
        return numerator / (count + 1e-8)

    masked_mean._jittor_verl_gdpo_actor_mask = True
    return update_wrapper(masked_mean, original)


@required_patch
def patch_actor_masked_mean(module):
    require_version("verl", frozenset(("0.9.1",)))
    original = module.masked_mean
    if getattr(original, "_jittor_verl_gdpo_actor_mask", False):
        return False
    if hashlib.sha256(inspect.getsource(original).encode()).hexdigest() != (
        "80f56bdaadd4adb1ec7933a668a32ffa7f57a35609ae118dfde6874c0bcdac8f"
    ):
        raise UnsupportedAdapterVersion("verl masked_mean source changed")
    replacement = _npu_masked_mean(original, module.masked_sum, module.torch)
    replace(module, "masked_mean", replacement, original)
    return True


@required_patch
def patch_ppo_masked_mean(module):
    """Cover both core_algos.verl_F and the direct import used by value_loss."""
    owner = getattr(module, "verl_F", None)
    if getattr(owner, "__name__", None) != "verl.utils.torch_functional":
        raise UnsupportedAdapterVersion("verl PPO masked mean owner changed")
    original = owner.masked_mean
    if not patch_actor_masked_mean(owner):
        return False
    losses = sys.modules.get("verl.workers.utils.losses")
    if getattr(losses, "masked_mean", None) is original:
        replace(losses, "masked_mean", owner.masked_mean, original)
    return True


def register(register_module_patch):
    if os.environ.get("JITTOR_VERL_GDPO_V1_INPUTS") == "1":
        if os.environ.get("JITTOR_VERL_JAGGED_ENGINE_FIELDS") != "1":
            raise UnsupportedAdapterVersion("GDPO V1 inputs require jagged engine fields")
        if os.environ.get("JT_BACKEND") == "acl":
            register_module_patch(_ESTIMATOR_MODULE, patch_estimator_placement)
    elif (os.environ.get("JT_BACKEND") == "acl"
          and os.environ.get("JITTOR_VERL_NATIVE_NPU_KERNELS") == "1"
          and os.environ.get("JITTOR_VERL_JAGGED_ENGINE_FIELDS") == "1"):
        register_module_patch(_ESTIMATOR_MODULE, patch_ppo_masked_mean)
