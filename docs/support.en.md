# Feature and hardware support

[中文](support.md) · [English](support.en.md)

This is the sole support matrix, generated from scope and evidence. Official capability discovery is not acceptance or a support-rate denominator.

Host contracts: 268 passed, 9 skipped; no tensor/device execution. Missing external oracle bootstrap remains an explicit skip.

| Capability | Host evidence | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|---|
| Private TensorDict helper predicates | fixture_subset_passed | unverified | unverified | unverified | unverified |
| Opt-in axis-2 position construction | fixture_subset_passed | unverified | unverified | unverified | unverified |
| Owned optimizer offload/load hooks | fixture_subset_passed | unverified | unverified | unverified | unverified |
| Strict upstream NPU availability probe | fixture_subset_passed | unverified | unverified | unverified | unverified |
| Opt-in original HF Qwen3/Qwen3.5 operator selection | fixture_subset_passed | unverified | unverified | unverified | unverified |
| Worker/thread ACL context and serialization controls | fixture_subset_passed | unverified | unverified | unverified | unverified |
| TP=PP=1 HF async rollout plugin lifecycle | fixture_subset_passed | unverified | unverified | unverified | unverified |
| Explicit eager attention preserved in private loader | fixture_subset_passed | unverified | unverified | unverified | unverified |
| Opt-in FSDP2 resident reference ownership | fixture_subset_passed | unverified | unverified | unverified | unverified |
| GRPO grouped advantage microbenchmark | tool_negative_controls_only; numerical execution unverified | unverified | unverified | unverified | unverified |
| GAE advantage/return microbenchmark | tool_negative_controls_only; numerical execution unverified | unverified | unverified | unverified | unverified |
| Selected official algorithm tests | tool_negative_controls_only; numerical execution unverified | unverified | unverified | unverified | unverified |

Each accepted cell requires matching framework/integration/upstream identity, physical platform, zero fallback delta, full successful lifecycle of every required node and a separate PyTorch oracle with reviewed numerical assertions. Hardware-specific exceptions remain scoped.

[Testing / 测试](testing.en.md) · [Capability discovery / 能力目录](upstream-guide.en.md) · [Benchmarks / 测速](benchmarks.en.md)

Update scope and actual evidence, then run `python tools/support_matrix.py --update`. Host tests never automatically grant device support. See the support record schema.
