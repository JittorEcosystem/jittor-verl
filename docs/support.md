# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

## 单测与当前验收

已记录 Jittor 官方测试运行：0 份；完整通过的节点/硬件组合：0 个。这是执行记录，不自动等于数值验收；原生 PyTorch 烟测和历史运行不计入当前 Jittor 运行。

[测试范围与复现命令](testing.md) · `python tools/run_host_tests.py`

本仓主机契约测试：316 通过、9 跳过；不代表张量或设备执行。

## 验收标准

**未验证（待验收）**表示没有匹配证据，或已有证据深度不足，不等于不支持。主机测试只验证 fixture、适配逻辑和工具。已有有限验收只覆盖记录中的节点及断言，不自动授予 L2/L3。

| 层次 | 所需证据 |
|---|---|
| L1：能运行 | 真实官方 API 无错误执行；仅导入成功不够，不声明数值一致。 |
| L2：数值对齐 | 独立原生 PyTorch 环境；上游版本、checkpoint、全部参数与 buffers、输入、seed、dtype、device 一致。对比输出/logits/loss，以及所有相关输入梯度和参数梯度，包含 None/零/NaN/Inf 掩码。运行前声明各 dtype 的 atol/rtol，不要求逐位相同。 |
| L3：训练/状态对齐 | 多步 loss、参数和优化器状态轨迹；声明 checkpoint 能力时还需保存与恢复验收。 |
| L4：性能验收 | 同步执行，使用明确的真实规模，与独立基线比较速度及峰值内存，并声明验收阈值；仅输出耗时不算验收。 |

每个适用层次都要求节点实际张量位于声明的真实设备，并且零 fallback；父进程探针不能证明 worker 或测试节点。CPU、CUDA、ROCm、Ascend 分别验收，一张卡、一个 dtype 或模型不能代表整个家族。推理或不可微功能的 backward 可标不适用，但必须说明具体原因。

状态含义：**已验收**受链接证据范围限制；**部分**必须说明限制；**不支持**需有已知不兼容依据；**阻塞**表示记录中的前置条件或未解决失败，不是通过（解决前保留待验收并说明限制）；**不适用**必须说明原因。L1–L4 是验收定义，不是本次新增的通过徽章。

## 测试与示例

单测汇总为一行，示例按上游任务目录聚合，在同一表内列出大项。发现入口不代表运行验收。

| 测试 / 示例 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [单测](testing.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ascend_extras/grpo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/grpo_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ascend_extras/gspo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/gspo_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ascend_extras/ppo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/ppo_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [cispo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/cispo_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [data_preprocess](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess) | 未验证 | 未验证 | 未验证 | 未验证 |
| [dppo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/dppo_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [gdpo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gdpo_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [generation](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/generation) | 未验证 | 未验证 | 未验证 | 未验证 |
| [gmpo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gmpo_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [gpg_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gpg_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [grpo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [gspo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gspo_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [mtp_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/mtp_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [on_policy_distillation_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [otb_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/otb_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ppo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ppo_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [prefix_grouper](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/prefix_grouper) | 未验证 | 未验证 | 未验证 | 未验证 |
| [profile](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/profile) | 未验证 | 未验证 | 未验证 | 未验证 |
| [reinforce_plus_plus_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/reinforce_plus_plus_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [remax_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/remax_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [rloo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/rloo_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [rollout_correction](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/rollout_correction) | 未验证 | 未验证 | 未验证 | 未验证 |
| [router_replay](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/router_replay) | 未验证 | 未验证 | 未验证 | 未验证 |
| [sapo_trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sapo_trainer) | 未验证 | 未验证 | 未验证 | 未验证 |
| [sft/gsm8k](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k) | 未验证 | 未验证 | 未验证 | 未验证 |
| [sft/multiturn](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/multiturn) | 未验证 | 未验证 | 未验证 | 未验证 |
| [sft/vlm](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/vlm) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tuning/lora](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/lora) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tuning/scaling](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/scaling) | 未验证 | 未验证 | 未验证 | 未验证 |

示例任务行链接到固定版本的上游目录。没有独立任务目录的平铺教程保留为各自主题。脚本身份、证据与限制保留在[测试记录](testing.md)中；某个变体通过不代表该任务下全部脚本、模型或硬件组合通过。

每个任务先选择可运行的代表配置，记录脚本、checkpoint/模型规模、dtype、device、容差与目标验收等级，再与同配置的独立原生参考对拍。验收不要求跑完目录内所有脚本；未选变体或硬件无法运行的大模型保持未验证，不算失败。“部分”表示覆盖范围有限，不表示已验收的代表配置失败。


单测证据只覆盖已记录的节点与硬件。已验收子集在此汇总为“部分”，即使每个模块都有少量证据，也不能推导整套单测通过；完整验收需要完整收集与执行证据。模块/节点映射及限制见测试页入口。主机契约与原生 PyTorch 运行不会提升此行状态。

本仓 adapter/工具契约与证据字段保留在[维护记录](../support/README.md)，不据此提升官方测试或示例的支持状态。

[Testing / 测试](testing.md) · [Official guides / 官方教程](upstream-guide.md) · [Benchmarks / 测速](benchmarks.md)
