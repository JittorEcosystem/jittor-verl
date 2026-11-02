# Feature and hardware support

[中文](support.md) · [README](../README.en.md)

Host fixture contracts exercise Python control flow without tensor computation. They do not grant CPU, CUDA, ROCm or Ascend support. Current counts and limitations are maintained in [results](../support/results.json).

| Scenario | Host coverage | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|---|
| Private TensorDict helper predicates | Fixture contracts | Unverified | Unverified | Unverified | Unverified |
| Opt-in axis-2 position construction | Fixture contracts | Unverified | Unverified | Unverified | Unverified |
| Owned optimizer offload/load hooks | Fixture contracts | Unverified | Unverified | Unverified | Unverified |
| Strict upstream NPU availability probe | Fixture contracts | Unverified | Unverified | Unverified | Unverified |
| Opt-in original HF Qwen3/Qwen3.5 operator selection | Fixture contracts | Unverified | Unverified | Unverified | Unverified |
| Worker/thread ACL context and serialization controls | Fixture contracts | Unverified | Unverified | Unverified | Unverified |
| TP=PP=1 HF async rollout plugin lifecycle | Fixture contracts | Unverified | Unverified | Unverified | Unverified |
| Explicit eager attention preserved in private loader | Fixture contracts | Unverified | Unverified | Unverified | Unverified |
| Opt-in FSDP2 resident reference ownership | Fixture contracts | Unverified | Unverified | Unverified | Unverified |

Every device claim requires exact upstream/framework/plugin commits, hardware, model/dtype, real executed tests and an independent reference. Missing hardware stays unverified. The optional external oracle bootstrap is not bundled: its checks remain visible skips until explicitly supplied. No complete PPO/GRPO, model training, distributed scaling or speed claim is made.
