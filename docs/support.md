# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

## 单测与当前验收

主机契约：298 通过、9 跳过；没有张量/设备执行。缺少外部独立 oracle bootstrap 的项目保持明确跳过。

已记录 Jittor 官方测试运行：0 份；完整通过的节点/硬件组合：0 个。这是执行记录，不自动等于数值验收；原生 PyTorch 烟测和历史运行不计入当前 Jittor 运行。

[测试范围与复现命令](testing.md) · `python tools/run_host_tests.py`

### Adapter 与工具契约

以下保留已有本仓检查，不代表上游功能全集。fixture 通过不能提升完整工作流的支持状态。

| 能力 | 主机证据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|---|
| TensorDict 私有叶节点分派 | 受控 fixture 契约通过 | 待验收 | 待验收 | 待验收 | 待验收 |
| 轴 2 position_ids 构造 | 受控 fixture 契约通过 | 待验收 | 待验收 | 待验收 | 待验收 |
| 优化器状态卸载 | 受控 fixture 契约通过 | 待验收 | 待验收 | 待验收 | 待验收 |
| 设备探针控制流 | 受控 fixture 契约通过 | 待验收 | 待验收 | 待验收 | 待验收 |
| 原生 NPU 初始化 | 受控 fixture 契约通过 | 待验收 | 待验收 | 待验收 | 待验收 |
| NPU worker 上下文 | 受控 fixture 契约通过 | 待验收 | 待验收 | 待验收 | 待验收 |
| HF 异步 rollout | 受控 fixture 契约通过 | 待验收 | 待验收 | 待验收 | 待验收 |
| value head 注意力适配 | 受控 fixture 契约通过 | 待验收 | 待验收 | 待验收 | 待验收 |
| 常驻 reference 模型 | 受控 fixture 契约通过 | 待验收 | 待验收 | 待验收 | 待验收 |
| GRPO 分组优势计算 | 工具负向测试；数值待验收 | 待验收 | 待验收 | 待验收 | 待验收 |
| GAE 优势与回报 | 工具负向测试；数值待验收 | 待验收 | 待验收 | 待验收 | 待验收 |
| 精选官方算法测试 | 工具负向测试；数值待验收 | 待验收 | 待验收 | 待验收 | 待验收 |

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

## 官方能力范围

固定上游：[verl 0.9.1 @ 1876b06d0a3e](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/README.md)。

按固定源码展开 13 类、145 个能力条目。算法算子、完整训练流程与可选后端分开列出，存在交叉；条目数不是支持率，也不表示任意组合均可运行。

每行链接到固定版本的官方实现、配置、示例或指南。扩展指南和 experimental 路径保留其扩展/实验性质。“待验收”表示尚无 Jittor 验收证据，不表示上游没有该能力。

这是从官方入口发现的验收清单，不是所有行为的完整规格。具体模型、精度、并行策略、worker 进程和硬件组合仍需分别验收。配置、源码模块和测试文件的完整发现目录见[上游指南](upstream-guide.md)。

### 训练流程与任务入口

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [独立模型评估入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/evaluation.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/main_eval.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [CISPO 官方训练示例入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/cispo_trainer/README.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DPPO 官方训练示例入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/dppo_trainer/README.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GDPO 官方训练示例入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gdpo_trainer/README.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GMPO 官方训练示例入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gmpo_trainer/README.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GPG 官方训练示例入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gpg_trainer/README.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GRPO 官方训练示例入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/README.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GSPO 官方训练示例入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gspo_trainer/README.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [MTP 官方训练示例入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/mtp_trainer/README.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [On-policy distillation 官方训练示例入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer/README.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [OTB 官方训练示例入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/otb_trainer/README.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [PPO 官方训练示例入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ppo_trainer/README.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [REINFORCE++ 官方训练示例入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/reinforce_plus_plus_trainer/README.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [REMAX 官方训练示例入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/remax_trainer/README.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [RLOO 官方训练示例入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/rloo_trainer/README.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [SAPO 官方训练示例入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sapo_trainer/README.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [完全异步训练与 rollout 分离（实验入口）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/fully_async_policy/fully_async_main.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/fully_async_policy/fully_async_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [One-step-off 异步流水线（实验入口）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/one_step_off_policy/main_ppo.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [PPO/GRPO 训练主流程与 actor/critic/reference 协作](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/examples/ppo_code_architecture.rst) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/main_ppo.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/ray_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [监督微调 SFT（含多轮数据）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/sft_trainer_engine.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/sft_trainer.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/sft_trainer_ray.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### 优势估计算子

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [GAE 优势估计](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GDPO 优势估计](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GPG 优势估计](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GRPO 优势估计](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GRPO_PASSK 优势估计](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GRPO_VECTORIZED 优势估计](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [OPO 优势估计](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [OPTIMAL_TOKEN_BASELINE 优势估计](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [REINFORCE_PLUS_PLUS 优势估计](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [REINFORCE_PLUS_PLUS_BASELINE 优势估计](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [REMAX 优势估计](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [RLOO 优势估计](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [RLOO_VECTORIZED 优势估计](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [TIR_OPTIMAL_TOKEN_BASELINE 优势估计](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### 策略损失算子

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [BYPASS_MODE 策略损失](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [CISPO 策略损失](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [CLIP_COV 策略损失](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DPPO_KL 策略损失](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DPPO_TV 策略损失](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DRO 策略损失](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GEO_MEAN 策略损失](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GPG 策略损失](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GSPO 策略损失](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [KL_COV 策略损失](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [SAPO 策略损失](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [VANILLA 策略损失](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### 训练引擎

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [AutoModel 训练引擎接入候选](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/automodel.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/engine/automodel/transformer_impl.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [FSDP / FSDP2 训练引擎接入候选](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/fsdp.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/engine/fsdp/transformer_impl.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [FSDP Turbo 训练引擎接入](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/engine/fsdp/fsdp_turbo_impl.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Megatron 训练引擎接入候选](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/megatron.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/engine/megatron/transformer_impl.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [MindSpeed 训练引擎接入候选](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/engine/mindspeed/transformer_impl.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [TorchTitan 训练引擎接入候选](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/torchtitan.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/engine/torchtitan/transformer_impl.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [VeOmni 训练引擎接入候选](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/veomni.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/engine/veomni/transformer_impl.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### 采样与生成后端

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Hugging Face 采样/生成后端](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/rollout/hf_rollout.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Naive 采样/生成后端](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/rollout/naive/naive_rollout.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [SGLang 采样/生成后端](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/rollout/sglang_rollout/sglang_rollout.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [TensorRT-LLM 采样/生成后端](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/rollout/trtllm_rollout/trtllm_rollout.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [vLLM 采样/生成后端](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/rollout/vllm_rollout/vllm_rollout.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [SGLang prefill/decode 分离入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/rollout/sglang_rollout/sglang_pd_replica.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [vLLM prefill/decode 分离入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/workers/rollout/vllm_rollout/vllm_pd_replica.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### Agent 与多模态

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [自定义工具注册与函数工具](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/tools/function_tool.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/tools/tool_registry.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [单轮 Agent rollout](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/agent_loop/single_turn_agent_loop.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [多轮 Agent 工具调用与解析](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/agent_loop/tool_agent_loop.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/agent_loop/tool_parser.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [音频输入/服务契约（由官方测试发现）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_audio_server_contract_on_cpu.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_audio_input_support_on_cpu.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [视觉多模态数据与位置编码](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_multi_modal.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_multimodal_position_ids_on_cpu.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/dataset/vision_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### 奖励计算与服务

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [代码执行与沙箱奖励](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/reward_score/prime_code/testing_util.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/reward_score/sandbox_fusion/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [自定义奖励函数接口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/preparation/reward_function.rst) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/reward.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [数学题规则奖励](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/reward_score/geo3k.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/reward_score/gsm8k.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/reward_score/math_verify.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [判别式/生成式奖励模型入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/reward_loop/test_reward_model_disrm.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/reward_loop/test_reward_model_genrm.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/reward_loop/reward_model.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [远程奖励服务与限流](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/reward_loop/reward_manager/limited.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/experimental/reward_loop/reward_manager/remote.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### 并行策略与调度

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [张量/流水线/专家/上下文并行配置](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/megatron.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Ray worker 分组与分布式调度](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/single_controller.rst) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/single_controller/ray/base.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Ulysses 序列并行](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/models/test_transformers_ulysses.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/ulysses.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### 显存优化与精度

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [按 token 预算动态批处理](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/actor/actor.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/rollout/rollout.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [模型参数/优化器状态卸载配置](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/fsdp.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/megatron.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [梯度检查点与去 padding 配置](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/model/hf_model.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [BF16/FP16 混合精度配置](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/automodel.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/engine/fsdp.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |

### 断点、权重同步与导出

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [训练 checkpoint 保存/恢复](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/checkpoint/checkpoint_manager.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/checkpoint/fsdp_checkpoint_manager.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/checkpoint/megatron_checkpoint_manager.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [FSDP/Megatron 权重合并与导出](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/model_merger/__main__.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/model_merger/fsdp_model_merger.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/model_merger/megatron_model_merger.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DELTA 训练/rollout 权重同步引擎](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/checkpoint_engine/delta_checkpoint_engine.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [HCCL 训练/rollout 权重同步引擎](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/checkpoint_engine/hccl_checkpoint_engine.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [KIMI 训练/rollout 权重同步引擎](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/checkpoint_engine/kimi_checkpoint_engine.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [MOONCAKE 训练/rollout 权重同步引擎](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/checkpoint_engine/mooncake_checkpoint_engine.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [NCCL 训练/rollout 权重同步引擎](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/checkpoint_engine/nccl_checkpoint_engine.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [NIXL 训练/rollout 权重同步引擎](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/checkpoint_engine/nixl_checkpoint_engine.py) | 待验收 | 待验收 | 待验收 | 待验收 |

### 数据与模型接入

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [DataProto 与 TensorDict 批次交换](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/test_protocol_on_cpu.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/protocol.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [RL/SFT 数据预处理与数据集](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/preparation/prepare_data.rst) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/dataset/multiturn_sft_dataset.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/utils/dataset/rl_dataset.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [LLM/VLM 模型注册与 HF 权重接入](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/models/registry.py) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/models/weight_loader_registry.py) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config/model/hf_model.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |

### 部署与可观测性

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [官方 Ascend 部署/平台指南（可选）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/ascend_tutorial/zh/feature_support/ascend_backend_features.md) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/ascend_tutorial/zh/get_start/quick_start.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [官方 CUDA 容器部署示例](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docker/Dockerfile.stable.sglang) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docker/Dockerfile.stable.trtllm) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docker/Dockerfile.stable.vllm) | 待验收 | 待验收 | 待验收 | 待验收 |
| [官方 AMD/ROCm 部署指南（可选）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/amd_tutorial/amd_quick_start.rst) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/amd_tutorial/amd_vllm_page.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [SkyPilot 集群启动示例](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tutorial/skypilot/verl-grpo.yaml) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tutorial/skypilot/verl-ppo.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Slurm 多节点启动示例](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tutorial/slurm/ray_on_slurm.slurm) | 待验收 | 待验收 | 待验收 | 待验收 |
| [独立生成服务入口](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/main_generation_server.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [训练/rollout 性能剖析指南（可选）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/perf/nsight_profiling.md) [2](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/perf/torch_profiling.md) / [3](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/perf/verl_profiler_system.md) | 待验收 | 待验收 | 待验收 | 待验收 |

### 官方文档中的可选功能与扩展

| 能力 / 官方依据 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Agent 循环扩展（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/agent_loop.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [异步在线蒸馏（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/async-on-policy-distill.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [注意力实现选择（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/attention_implementation.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [checkpoint 使用指南（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/checkpoint.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DeepSeek V4 接入（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/deepseek_v4_integration.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [增量权重同步（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/delta_weight_sync.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [确定性与复现配置（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/determinism.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DPO 扩展示例（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/dpo_extension.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [动态上下文并行（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/dynamic_context_parallel.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [异步训练动态资源调度（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/dynamic_schedule.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [FSDP 自定义扩展（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/fsdp_extension.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [FSDP Turbo 配置（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/fsdp_turbo_backend.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [完全异步训练配置（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/fully_async.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Grafana/Prometheus 监控（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/grafana_prometheus.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Megatron 自定义扩展（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/megatron_extension.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [Megatron Lite 配置（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/megatron_lite_backend.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [多 token 预测 MTP（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/mtp.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [One-step-off 配置（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/one_step_off.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [训练/rollout 资源放置（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/placement.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [PPO/GRPO LoRA 微调（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/ppo_lora.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [奖励循环扩展（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/reward_loop.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [RL 指标诊断（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/rl_insight.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rollout 轨迹追踪（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/rollout_trace.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [RoPE 位置编码配置（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/rope.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [训练步骤跳过管理（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/skip_manager.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [V1 异步 trainer（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/advance/v1_async_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [算法基线对照（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/baseline.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DAPO 算法（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/dapo.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DPPO 算法（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/dppo.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DRO 算法（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/dro.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [熵正则配置（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/entropy.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GPG 算法（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/gpg.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GRPO 算法（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/grpo.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [在线策略蒸馏（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/opd.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [OPO 算法（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/opo.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [最优 token baseline（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/otb.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [PPO 算法（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/ppo.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rollout 策略偏差修正（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/rollout_corr.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rollout 策略修正数学说明（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/rollout_corr_math.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [SPIN 扩展（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/spin.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [SPPO 扩展（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/sppo.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [训练数据传输队列（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/data/transfer_queue.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [视觉多模态训练示例（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/examples/multi_modal_example.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [FP8 低精度（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/low_precision/fp8.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [NVFP4 量化感知训练（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/low_precision/nvfp4_qat.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rollout KV cache 卸载（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/perf/rollout_kv_offload.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [SGLang 多轮交互（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/sglang_multiturn/multiturn.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [SGLang 沙箱工具交互（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/sglang_multiturn/sandbox_fusion.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [搜索工具调用示例（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/sglang_multiturn/search_tool_example.rst) | 待验收 | 待验收 | 待验收 | 待验收 |
| [多节点训练部署（官方可选功能指南）](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/start/multinode.rst) | 待验收 | 待验收 | 待验收 | 待验收 |


每个已验收单元格都要求框架/集成/上游源码匹配、真实平台、零 fallback 增量、每个要求节点完整通过，以及独立 PyTorch 对照和数值断言审查。单卡结论不能扩展为整个芯片家族。

[Testing / 测试](testing.md) · [Capability discovery / 能力目录](upstream-guide.md) · [Benchmarks / 测速](benchmarks.md)

先更新范围和真实证据，再执行 `python tools/support_matrix.py --update`。主机通过不自动提升设备状态；字段格式见 support 记录说明。
