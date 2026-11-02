# Feature and hardware support

[中文](support.md) · [English](support.en.md)

## Unit tests and current acceptance

Recorded Jittor official-test runs: 0; fully passed node/hardware combinations: 0. These are recorded executions, not automatic numerical acceptance. Native PyTorch-only smoke and historical runs do not count as current Jittor runs.

[Test scope and reproducible commands](testing.en.md) · `python tools/run_host_tests.py`

Local host contracts: 316 passed, 9 skipped; no tensor/device execution.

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

## Tests and examples

Unit tests are aggregated into one row; example tasks follow in the same table, grouped by their upstream task directory. Source discovery is not runtime acceptance.

| Test / example | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Unit tests](testing.en.md) | unverified | unverified | unverified | unverified |
| [ascend_extras/grpo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/grpo_trainer) | unverified | unverified | unverified | unverified |
| [ascend_extras/gspo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/gspo_trainer) | unverified | unverified | unverified | unverified |
| [ascend_extras/ppo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/ppo_trainer) | unverified | unverified | unverified | unverified |
| [cispo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/cispo_trainer) | unverified | unverified | unverified | unverified |
| [data_preprocess](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess) | unverified | unverified | unverified | unverified |
| [dppo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/dppo_trainer) | unverified | unverified | unverified | unverified |
| [gdpo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gdpo_trainer) | unverified | unverified | unverified | unverified |
| [generation](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/generation) | unverified | unverified | unverified | unverified |
| [gmpo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gmpo_trainer) | unverified | unverified | unverified | unverified |
| [gpg_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gpg_trainer) | unverified | unverified | unverified | unverified |
| [grpo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer) | unverified | unverified | unverified | unverified |
| [gspo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gspo_trainer) | unverified | unverified | unverified | unverified |
| [mtp_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/mtp_trainer) | unverified | unverified | unverified | unverified |
| [on_policy_distillation_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer) | unverified | unverified | unverified | unverified |
| [otb_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/otb_trainer) | unverified | unverified | unverified | unverified |
| [ppo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ppo_trainer) | unverified | unverified | unverified | unverified |
| [prefix_grouper](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/prefix_grouper) | unverified | unverified | unverified | unverified |
| [profile](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/profile) | unverified | unverified | unverified | unverified |
| [reinforce_plus_plus_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/reinforce_plus_plus_trainer) | unverified | unverified | unverified | unverified |
| [remax_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/remax_trainer) | unverified | unverified | unverified | unverified |
| [rloo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/rloo_trainer) | unverified | unverified | unverified | unverified |
| [rollout_correction](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/rollout_correction) | unverified | unverified | unverified | unverified |
| [router_replay](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/router_replay) | unverified | unverified | unverified | unverified |
| [sapo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sapo_trainer) | unverified | unverified | unverified | unverified |
| [sft/gsm8k](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k) | unverified | unverified | unverified | unverified |
| [sft/multiturn](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/multiturn) | unverified | unverified | unverified | unverified |
| [sft/vlm](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/vlm) | unverified | unverified | unverified | unverified |
| [tuning/lora](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/lora) | unverified | unverified | unverified | unverified |
| [tuning/scaling](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/scaling) | unverified | unverified | unverified | unverified |

Example task rows link to pinned upstream directories. Flat tutorials without separate task directories remain individual topics. Script identities, evidence and limitations remain in the [testing records](testing.en.md). A passing variant does not accept every script, model or hardware combination in the task.

For each task, select a runnable representative configuration before testing and record its script, checkpoint/model size, dtype, device, tolerances and target acceptance level. Compare Jittor with an independent native reference under the same configuration. Acceptance does not require every script in the directory. Unselected variants or hardware-unavailable large models remain unverified, not failed; partial describes limited coverage, not failure of an accepted representative configuration.


Unit-test evidence remains bounded by its recorded nodes and hardware. Any accepted subset is partial here, even when every module has some evidence; a full-suite pass requires complete collection and execution evidence. Module/node mappings and limitations are linked from the testing guide. Host tests and native PyTorch runs never promote this row.

Local adapter/tool contracts and evidence schemas belong in the [maintenance record](../support/README.en.md). They do not grant support to official tests or examples.

[Testing / 测试](testing.en.md) · [Official guides / 官方教程](upstream-guide.en.md) · [Benchmarks / 测速](benchmarks.en.md)
