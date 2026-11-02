# Feature and hardware support

[中文](support.md) · [English](support.en.md)

## Unit tests and current acceptance

Host contracts: 298 passed, 9 skipped; no tensor/device execution. Missing external oracle bootstrap remains an explicit skip.

Recorded Jittor official-test runs: 0; fully passed node/hardware combinations: 0. These are recorded executions, not automatic numerical acceptance. Native PyTorch-only smoke and historical runs do not count as current Jittor runs.

[Test scope and reproducible commands](testing.en.md) · `python tools/run_host_tests.py`

### Adapter and tooling contracts

These are the existing local checks, not the full upstream feature list. Fixture success does not accept an end-to-end workflow.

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

## Acceptance criteria

**Unverified** means no matching evidence, or evidence lacks the required depth; it does not mean unsupported. Host tests validate fixtures, adapters and tooling only. A bounded accepted cell covers only its recorded nodes and assertions: it is not automatically L2 or L3.

| Level | Required evidence |
|---|---|
| L1: runs | Real official API completes without errors; import success alone is insufficient. No numerical-equivalence claim. |
| L2: numerical parity | Independent native PyTorch environment; same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare outputs/logits/loss and every relevant input and parameter gradient, including None/zero/NaN/Inf masks. Declare dtype-specific atol/rtol before execution; equality is not necessarily bitwise. |
| L3: training/state parity | Multiple steps: loss, parameters and optimizer-state trajectories; checkpoint save/restore where claimed. |
| L4: performance acceptance | Synchronize execution, use realistic declared sizes, compare speed and peak memory against an independent baseline with a declared acceptance threshold; timing alone does not qualify. |

Every applicable level requires actual per-node tensor placement on the declared physical device and zero fallback. A parent-process probe is not worker/node proof. CPU, CUDA, ROCm and Ascend results are independent; one board/dtype/model does not accept an entire family. Inference or non-differentiable features may mark backward not applicable only with a specific reason.

Status meanings: **supported** is bounded by linked evidence; **partial** has explicit limits; **unsupported** requires a known incompatibility; **blocked** describes a recorded prerequisite or unresolved failure, not a pass (retain unverified/limitations until resolved); **not applicable** requires a reason. L1–L4 are acceptance definitions, not newly awarded badges.

## Official capability inventory

Pinned upstream: [verl 0.9.1 @ 1876b06d0a3e](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/README.md).

145 source-backed entries in 13 groups. Algorithm primitives, full training workflows and optional backends are separate dimensions and can overlap; the count is not a support percentage or a promise that every cross-product works.

Each source link points to the pinned official implementation, configuration, example or guide. Extension guides and experimental paths remain extension/experimental candidates. A pending row means no Jittor acceptance evidence, not that upstream lacks the capability.

This is a review inventory derived from declared entry points, not an exhaustive behavioral specification. Model checkpoints, precision, parallelism, worker processes and hardware combinations need separate execution cases. Configuration/source-module/test-file inventories remain available in the [upstream guide](upstream-guide.en.md).

### Training workflows and task entry points

| Capability / official source | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Standalone model evaluation entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/evaluation.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/main_eval.py) | unverified | unverified | unverified | unverified |
| [CISPO official training example entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/cispo_trainer/README.md) | unverified | unverified | unverified | unverified |
| [DPPO official training example entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/dppo_trainer/README.md) | unverified | unverified | unverified | unverified |
| [GDPO official training example entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gdpo_trainer/README.md) | unverified | unverified | unverified | unverified |
| [GMPO official training example entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gmpo_trainer/README.md) | unverified | unverified | unverified | unverified |
| [GPG official training example entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gpg_trainer/README.md) | unverified | unverified | unverified | unverified |
| [GRPO official training example entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/README.md) | unverified | unverified | unverified | unverified |
| [GSPO official training example entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gspo_trainer/README.md) | unverified | unverified | unverified | unverified |
| [MTP official training example entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/mtp_trainer/README.md) | unverified | unverified | unverified | unverified |
| [On-policy distillation official training example entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer/README.md) | unverified | unverified | unverified | unverified |
| [OTB official training example entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/otb_trainer/README.md) | unverified | unverified | unverified | unverified |
| [PPO official training example entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ppo_trainer/README.md) | unverified | unverified | unverified | unverified |
| [REINFORCE++ official training example entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/reinforce_plus_plus_trainer/README.md) | unverified | unverified | unverified | unverified |
| [REMAX official training example entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/remax_trainer/README.md) | unverified | unverified | unverified | unverified |
| [RLOO official training example entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/rloo_trainer/README.md) | unverified | unverified | unverified | unverified |
| [SAPO official training example entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sapo_trainer/README.md) | unverified | unverified | unverified | unverified |
| [Fully asynchronous training/rollout separation (experimental entry point)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/fully_async_policy/fully_async_main.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/fully_async_policy/fully_async_trainer.py) | unverified | unverified | unverified | unverified |
| [One-step-off asynchronous pipeline (experimental entry point)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/one_step_off_policy/main_ppo.py) | unverified | unverified | unverified | unverified |
| [PPO/GRPO driver and actor/critic/reference orchestration](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/examples/ppo_code_architecture.rst) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/main_ppo.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/ray_trainer.py) | unverified | unverified | unverified | unverified |
| [Supervised fine-tuning, including multi-turn data](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/sft_trainer_engine.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/sft_trainer.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/sft_trainer_ray.py) | unverified | unverified | unverified | unverified |

### Advantage estimation primitives

| Capability / official source | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [GAE advantage estimation](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [GDPO advantage estimation](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [GPG advantage estimation](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [GRPO advantage estimation](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [GRPO_PASSK advantage estimation](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [GRPO_VECTORIZED advantage estimation](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [OPO advantage estimation](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [OPTIMAL_TOKEN_BASELINE advantage estimation](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [REINFORCE_PLUS_PLUS advantage estimation](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [REINFORCE_PLUS_PLUS_BASELINE advantage estimation](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [REMAX advantage estimation](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [RLOO advantage estimation](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [RLOO_VECTORIZED advantage estimation](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [TIR_OPTIMAL_TOKEN_BASELINE advantage estimation](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |

### Policy loss primitives

| Capability / official source | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [BYPASS_MODE policy loss](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [CISPO policy loss](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [CLIP_COV policy loss](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [DPPO_KL policy loss](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [DPPO_TV policy loss](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [DRO policy loss](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [GEO_MEAN policy loss](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [GPG policy loss](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [GSPO policy loss](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [KL_COV policy loss](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [SAPO policy loss](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |
| [VANILLA policy loss](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | unverified | unverified | unverified | unverified |

### Training engines

| Capability / official source | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [AutoModel training engine integration candidate](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/automodel.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/engine/automodel/transformer_impl.py) | unverified | unverified | unverified | unverified |
| [FSDP / FSDP2 training engine integration candidate](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/fsdp.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/engine/fsdp/transformer_impl.py) | unverified | unverified | unverified | unverified |
| [FSDP Turbo training engine integration](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/engine/fsdp/fsdp_turbo_impl.py) | unverified | unverified | unverified | unverified |
| [Megatron training engine integration candidate](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/megatron.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/engine/megatron/transformer_impl.py) | unverified | unverified | unverified | unverified |
| [MindSpeed training engine integration candidate](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/engine/mindspeed/transformer_impl.py) | unverified | unverified | unverified | unverified |
| [TorchTitan training engine integration candidate](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/torchtitan.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/engine/torchtitan/transformer_impl.py) | unverified | unverified | unverified | unverified |
| [VeOmni training engine integration candidate](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/veomni.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/engine/veomni/transformer_impl.py) | unverified | unverified | unverified | unverified |

### Rollout and generation engines

| Capability / official source | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Hugging Face rollout/generation backend](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/rollout/hf_rollout.py) | unverified | unverified | unverified | unverified |
| [Naive rollout/generation backend](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/rollout/naive/naive_rollout.py) | unverified | unverified | unverified | unverified |
| [SGLang rollout/generation backend](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/rollout/sglang_rollout/sglang_rollout.py) | unverified | unverified | unverified | unverified |
| [TensorRT-LLM rollout/generation backend](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/rollout/trtllm_rollout/trtllm_rollout.py) | unverified | unverified | unverified | unverified |
| [vLLM rollout/generation backend](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/rollout/vllm_rollout/vllm_rollout.py) | unverified | unverified | unverified | unverified |
| [SGLang prefill/decode disaggregation entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/rollout/sglang_rollout/sglang_pd_replica.py) | unverified | unverified | unverified | unverified |
| [vLLM prefill/decode disaggregation entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/rollout/vllm_rollout/vllm_pd_replica.py) | unverified | unverified | unverified | unverified |

### Agents and multimodality

| Capability / official source | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Custom tool registration and function tools](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/tools/function_tool.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/tools/tool_registry.py) | unverified | unverified | unverified | unverified |
| [Single-turn agent rollout](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/agent_loop/single_turn_agent_loop.py) | unverified | unverified | unverified | unverified |
| [Multi-turn agent tool calling and parsing](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/agent_loop/tool_agent_loop.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/agent_loop/tool_parser.py) | unverified | unverified | unverified | unverified |
| [Audio input/server contracts discovered from official tests](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_audio_server_contract_on_cpu.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_audio_input_support_on_cpu.py) | unverified | unverified | unverified | unverified |
| [Vision multimodal data and position handling](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_multi_modal.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_multimodal_position_ids_on_cpu.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/dataset/vision_utils.py) | unverified | unverified | unverified | unverified |

### Reward computation and services

| Capability / official source | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Code execution and sandbox rewards](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/reward_score/prime_code/testing_util.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/reward_score/sandbox_fusion/utils.py) | unverified | unverified | unverified | unverified |
| [Custom reward-function interface](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/preparation/reward_function.rst) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/reward.py) | unverified | unverified | unverified | unverified |
| [Rule-based mathematical rewards](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/reward_score/geo3k.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/reward_score/gsm8k.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/reward_score/math_verify.py) | unverified | unverified | unverified | unverified |
| [Discriminative/generative reward model entry points](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/reward_loop/test_reward_model_disrm.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/reward_loop/test_reward_model_genrm.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/reward_loop/reward_model.py) | unverified | unverified | unverified | unverified |
| [Remote reward services and rate limiting](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/reward_loop/reward_manager/limited.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/reward_loop/reward_manager/remote.py) | unverified | unverified | unverified | unverified |

### Parallelism and scheduling

| Capability / official source | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Tensor/pipeline/expert/context parallel configuration](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/megatron.yaml) | unverified | unverified | unverified | unverified |
| [Ray worker groups and distributed scheduling](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/single_controller.rst) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/single_controller/ray/base.py) | unverified | unverified | unverified | unverified |
| [Ulysses sequence parallelism](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/models/test_transformers_ulysses.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/ulysses.py) | unverified | unverified | unverified | unverified |

### Memory optimization and precision

| Capability / official source | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Token-budget dynamic batching](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/actor/actor.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/rollout/rollout.yaml) | unverified | unverified | unverified | unverified |
| [Parameter/optimizer offload configuration](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/fsdp.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/megatron.yaml) | unverified | unverified | unverified | unverified |
| [Gradient checkpointing and padding removal configuration](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/model/hf_model.yaml) | unverified | unverified | unverified | unverified |
| [BF16/FP16 mixed-precision configuration](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/automodel.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/fsdp.yaml) | unverified | unverified | unverified | unverified |

### Checkpoints, weight synchronization and export

| Capability / official source | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Training checkpoint save and restore](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/checkpoint/checkpoint_manager.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/checkpoint/fsdp_checkpoint_manager.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/checkpoint/megatron_checkpoint_manager.py) | unverified | unverified | unverified | unverified |
| [FSDP/Megatron weight merging and export](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/model_merger/__main__.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/model_merger/fsdp_model_merger.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/model_merger/megatron_model_merger.py) | unverified | unverified | unverified | unverified |
| [DELTA training/rollout weight synchronization engine](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/checkpoint_engine/delta_checkpoint_engine.py) | unverified | unverified | unverified | unverified |
| [HCCL training/rollout weight synchronization engine](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/checkpoint_engine/hccl_checkpoint_engine.py) | unverified | unverified | unverified | unverified |
| [KIMI training/rollout weight synchronization engine](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/checkpoint_engine/kimi_checkpoint_engine.py) | unverified | unverified | unverified | unverified |
| [MOONCAKE training/rollout weight synchronization engine](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/checkpoint_engine/mooncake_checkpoint_engine.py) | unverified | unverified | unverified | unverified |
| [NCCL training/rollout weight synchronization engine](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/checkpoint_engine/nccl_checkpoint_engine.py) | unverified | unverified | unverified | unverified |
| [NIXL training/rollout weight synchronization engine](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/checkpoint_engine/nixl_checkpoint_engine.py) | unverified | unverified | unverified | unverified |

### Data and model integration

| Capability / official source | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [DataProto and TensorDict batch interchange](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/test_protocol_on_cpu.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/protocol.py) | unverified | unverified | unverified | unverified |
| [RL/SFT preprocessing and datasets](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/preparation/prepare_data.rst) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/dataset/multiturn_sft_dataset.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/dataset/rl_dataset.py) | unverified | unverified | unverified | unverified |
| [LLM/VLM registration and Hugging Face weight integration](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/models/registry.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/models/weight_loader_registry.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/model/hf_model.yaml) | unverified | unverified | unverified | unverified |

### Deployment and observability

| Capability / official source | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Official optional Ascend deployment/platform guidance](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/ascend_tutorial/zh/feature_support/ascend_backend_features.md) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/ascend_tutorial/zh/get_start/quick_start.rst) | unverified | unverified | unverified | unverified |
| [Official CUDA container deployment examples](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docker/Dockerfile.stable.sglang) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docker/Dockerfile.stable.trtllm) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docker/Dockerfile.stable.vllm) | unverified | unverified | unverified | unverified |
| [Official optional AMD/ROCm deployment guidance](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/amd_tutorial/amd_quick_start.rst) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/amd_tutorial/amd_vllm_page.rst) | unverified | unverified | unverified | unverified |
| [SkyPilot cluster launch examples](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tutorial/skypilot/verl-grpo.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tutorial/skypilot/verl-ppo.yaml) | unverified | unverified | unverified | unverified |
| [Slurm multi-node launch example](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tutorial/slurm/ray_on_slurm.slurm) | unverified | unverified | unverified | unverified |
| [Standalone generation server entry point](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/main_generation_server.py) | unverified | unverified | unverified | unverified |
| [Optional training/rollout profiling guidance](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/perf/nsight_profiling.md) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/perf/torch_profiling.md) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/perf/verl_profiler_system.md) | unverified | unverified | unverified | unverified |

### Optional features and extensions documented upstream

| Capability / official source | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Agent loop extension (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/agent_loop.rst) | unverified | unverified | unverified | unverified |
| [Asynchronous on-policy distillation (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/async-on-policy-distill.md) | unverified | unverified | unverified | unverified |
| [Attention implementation selection (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/attention_implementation.rst) | unverified | unverified | unverified | unverified |
| [Checkpoint usage (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/checkpoint.rst) | unverified | unverified | unverified | unverified |
| [DeepSeek V4 integration (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/deepseek_v4_integration.rst) | unverified | unverified | unverified | unverified |
| [Delta weight synchronization (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/delta_weight_sync.md) | unverified | unverified | unverified | unverified |
| [Determinism and reproducibility (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/determinism.md) | unverified | unverified | unverified | unverified |
| [DPO extension example (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/dpo_extension.rst) | unverified | unverified | unverified | unverified |
| [Dynamic context parallelism (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/dynamic_context_parallel.rst) | unverified | unverified | unverified | unverified |
| [Dynamic asynchronous resource scheduling (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/dynamic_schedule.md) | unverified | unverified | unverified | unverified |
| [FSDP customization (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/fsdp_extension.rst) | unverified | unverified | unverified | unverified |
| [FSDP Turbo configuration (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/fsdp_turbo_backend.rst) | unverified | unverified | unverified | unverified |
| [Fully asynchronous training configuration (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/fully_async.md) | unverified | unverified | unverified | unverified |
| [Grafana/Prometheus monitoring (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/grafana_prometheus.md) | unverified | unverified | unverified | unverified |
| [Megatron customization (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/megatron_extension.rst) | unverified | unverified | unverified | unverified |
| [Megatron Lite configuration (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/megatron_lite_backend.rst) | unverified | unverified | unverified | unverified |
| [Multi-token prediction (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/mtp.md) | unverified | unverified | unverified | unverified |
| [One-step-off configuration (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/one_step_off.md) | unverified | unverified | unverified | unverified |
| [Training/rollout resource placement (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/placement.rst) | unverified | unverified | unverified | unverified |
| [PPO/GRPO LoRA fine-tuning (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/ppo_lora.rst) | unverified | unverified | unverified | unverified |
| [Reward loop extension (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/reward_loop.rst) | unverified | unverified | unverified | unverified |
| [RL metric diagnostics (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/rl_insight.md) | unverified | unverified | unverified | unverified |
| [Rollout tracing (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/rollout_trace.rst) | unverified | unverified | unverified | unverified |
| [RoPE position encoding configuration (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/rope.rst) | unverified | unverified | unverified | unverified |
| [Training-step skip management (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/skip_manager.rst) | unverified | unverified | unverified | unverified |
| [V1 asynchronous trainer (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/v1_async_trainer.md) | unverified | unverified | unverified | unverified |
| [Algorithm baseline comparisons (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/baseline.md) | unverified | unverified | unverified | unverified |
| [DAPO algorithm (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/dapo.md) | unverified | unverified | unverified | unverified |
| [DPPO algorithm (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/dppo.md) | unverified | unverified | unverified | unverified |
| [DRO algorithm (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/dro.md) | unverified | unverified | unverified | unverified |
| [Entropy regularization (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/entropy.md) | unverified | unverified | unverified | unverified |
| [GPG algorithm (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/gpg.md) | unverified | unverified | unverified | unverified |
| [GRPO algorithm (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/grpo.md) | unverified | unverified | unverified | unverified |
| [On-policy distillation (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/opd.md) | unverified | unverified | unverified | unverified |
| [OPO algorithm (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/opo.md) | unverified | unverified | unverified | unverified |
| [Optimal token baseline (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/otb.md) | unverified | unverified | unverified | unverified |
| [PPO algorithm (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/ppo.md) | unverified | unverified | unverified | unverified |
| [Rollout policy correction (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/rollout_corr.md) | unverified | unverified | unverified | unverified |
| [Rollout correction mathematical guide (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/rollout_corr_math.md) | unverified | unverified | unverified | unverified |
| [SPIN extension (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/spin.md) | unverified | unverified | unverified | unverified |
| [SPPO extension (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/sppo.md) | unverified | unverified | unverified | unverified |
| [Training data transfer queue (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/data/transfer_queue.md) | unverified | unverified | unverified | unverified |
| [Vision multimodal training example (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/examples/multi_modal_example.rst) | unverified | unverified | unverified | unverified |
| [FP8 low precision (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/low_precision/fp8.md) | unverified | unverified | unverified | unverified |
| [NVFP4 quantization-aware training (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/low_precision/nvfp4_qat.md) | unverified | unverified | unverified | unverified |
| [Rollout KV cache offload (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/perf/rollout_kv_offload.md) | unverified | unverified | unverified | unverified |
| [SGLang multi-turn interaction (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/sglang_multiturn/multiturn.rst) | unverified | unverified | unverified | unverified |
| [SGLang sandbox tool interaction (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/sglang_multiturn/sandbox_fusion.rst) | unverified | unverified | unverified | unverified |
| [Search-tool example (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/sglang_multiturn/search_tool_example.rst) | unverified | unverified | unverified | unverified |
| [Multi-node training deployment (official optional-feature guidance)](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/start/multinode.rst) | unverified | unverified | unverified | unverified |


Each accepted cell requires matching framework/integration/upstream identity, physical platform, zero fallback delta, full successful lifecycle of every required node and a separate PyTorch oracle with reviewed numerical assertions. Hardware-specific exceptions remain scoped.

[Testing / 测试](testing.en.md) · [Capability discovery / 能力目录](upstream-guide.en.md) · [Benchmarks / 测速](benchmarks.en.md)

Update scope and actual evidence, then run `python tools/support_matrix.py --update`. Host tests never automatically grant device support. See the support record schema.
