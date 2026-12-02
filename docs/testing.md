# 测试与验收

[English](testing.en.md) · [README](../README.md)

主机测试位于 `tests/`，官方测试位于 `upstream/snapshot/`。CI 执行主机测试和打包检查；设备验收使用独立运行环境。

```bash
python tools/run_host_tests.py
python tools/upstream_inventory.py
python tools/check_support.py
python tools/run_upstream_tests.py --backend jittor --device cpu --suite algorithms --output "$STATE/official-jittor.json"
# In an independent PyTorch environment:
python tools/run_upstream_tests.py --backend torch --device cpu --suite algorithms --output "$STATE/official-torch.json"
```

`--suite` 的定义在 `support/upstream-suites.json`；也可重复 `--node` 指定官方文件或节点。运行器使用官方 conftest，校验测试路径、backend 身份、设备与 fallback。外部 pytest 插件由维护者显式配置依赖和启用方式。

结果记录收集节点、setup/call/teardown、skip、xfail、错误和版本。验收要求选定节点的三个阶段全部通过，并提供各测试节点与 worker 的设备位置、fallback 记录和独立 PyTorch 数值对照。

当前 9 项仍因独立 oracle bootstrap 缺失而跳过，设置 `JITTOR_VERL_ORACLE_BOOTSTRAP` 指向经过审查的外部 bootstrap 才能补验。TensorDict CUDA 重建测试以 `--runtime` 显式启用。CPU/CUDA 执行器已提供，但未运行；ROCm/Ascend 仅列待验收。

支持页将官方测试汇总为一行 **单测**。完整模块路径、逐设备状态、节点映射与限制保留在 [`scope.json` 的 `upstream_features`（`group=tests`）](../support/scope.json)，执行证据保留在 [`results.json` 的 `runtime_runs`](../support/results.json)。可用 `--node` 选择模块或参数化节点。

示例按任务目录分组：`gdpo_trainer`、`sft/gsm8k`、`sft/multiturn`、`sft/vlm`、`tuning/lora` 分别列项。`sft`、`tuning`、`ascend_extras` 是任务集合，展开一层；任务内模型/后端子目录仍归作变体。完整脚本身份与证据保留在 `scope.json.upstream_features` 的 `group=examples` 项中，链接固定到上游提交。

每个任务选择适配目标硬件的代表脚本/配置，记录脚本、模型/checkpoint 修订与规模、dtype、device、容差和目标等级（L1–L4），与同配置的独立原生 PyTorch 参考对拍。验收范围为选定配置；其余配置记为未验证。纯容器教程记录数据形状、操作范围，并将模型 checkpoint 标为不适用。

## Ascend NPU 适配范围

以下是 Ascend 910B3 上选定配置的阶段性实测。模型为 Qwen3.5-0.8B FP16，训练采样使用 HF Async。发布组合的复现记录通过验收器后登记到支持矩阵。

| 配置 | 已实测 |
| --- | --- |
| GRPO | 单卡、双卡。双卡每个 rank 三步真实参数更新，断点恢复后各更新两次 |
| PPO | 单卡、双卡。双卡 Actor 和 Critic 的基线和恢复训练各三步 |
| GSPO | 单卡三步训练及三步断点续训 |
| GDPO | 单卡双奖励训练，从第 1、2、4 步断点接续并完成五步 |
| DPPO | 单卡和双卡 FSDP2。双卡五步训练，恢复后完成第 2–4 步，学习率 `1e-5` |
| 训练性能分析 | 五步训练，第 2、4 步分别导出训练与采样的 CANN 报告，共四份。整模采集开关的 1,292 项数值比较通过 |

对应 Jittor 改动由 [设备名称](https://github.com/Jittor/jittor/pull/18374)、[CANN 采集](https://github.com/Jittor/jittor/pull/18375)、[显存统计](https://github.com/Jittor/jittor/pull/18376)、[RNG 状态](https://github.com/Jittor/jittor/pull/18377)、[ACL 拼接反向](https://github.com/Jittor/jittor/pull/18378) 和 [Gloo/HCCL 混合进程组](https://github.com/Jittor/jittor/pull/18379) 跟踪。ACL 三角掩码和 embedding 重复索引梯度参见 [现有上游改动](https://github.com/Jittor/jittor/pull/18291)。

## 固定训练协议

`tools/run_training_protocol.py` 调用 `tools/training/`，检查同权重、种子 0/7/19、完整请求梯度和三步参数轨迹。

```bash
# 在干净的本仓 checkout 中，使用 Python 3.11 与 C++ 工具链：
python tools/provision_training.py --state-root "$STATE/training" --run
# 已配置好独立环境时：
python tools/run_training_protocol.py --oracle-python "$ORACLE_PY" \
  --candidate-python "$SHIM_PY" --upstream "$UPSTREAM" --wheel "$WHEEL" \
  --device cpu --output "$STATE/evidence"
```

`support/training-protocol.json` 固定上游和 core/compat 源码。候选必须分别从固定 Git 提交安装 `jittor` 与 `jittor-compat`，不能用无法证明来源的 editable 安装。执行器拒绝相同解释器、旧输出目录、缺失依赖和来源不符；缓存按两侧隔离。CUDA 需另行配置真实工具链和设备；ROCm/Ascend 尚未接入该协议。每日 CPU workflow 执行完整协议，并在失败时保留外部日志。该协议尚待数值验收。

**版本隔离：** 此组件协议固定 VERL `0.10.0.dev`（`e5a627cf…`），只测试 GAE/vanilla PPO loss 与 k3 蒸馏组件；不加载本仓 `0.9.1` adapter，不安装 `jittor-verl` 分发包到该候选环境。普通官方测试、示例和 adapter 的 `upstream/lock.json` 继续使用 `0.9.1`。

离线汇总也会重新读取 candidate 环境中实际安装的 Jittor、jittor-compat 元数据和
RECORD，核对全部记录的文件哈希，并匹配被测集成提交固定的框架版本。请连同证据保留
candidate 环境；环境缺失、空回执或安装内容变化都会被拒绝。

<a id="acceptance-criteria"></a>

## 验收标准

**未验证**表示缺少匹配证据或验收深度不足。按下列等级记录实测配置与结果。

| 层次 | 所需证据 |
|---|---|
| L1：能运行 | 真实官方 API 完成指定操作并返回预期结构。 |
| L2：数值对齐 | 独立原生 PyTorch 环境；上游版本、checkpoint、全部参数与 buffers、输入、seed、dtype、device 一致。对比输出/logits/loss，以及所有相关输入梯度和参数梯度，包含 None/零/NaN/Inf 掩码。运行前声明各 dtype 的 atol/rtol。 |
| L3：训练/状态对齐 | 多步 loss、参数和优化器状态轨迹；声明 checkpoint 能力时还需保存与恢复验收。 |
| L4：性能验收 | 同步执行，使用明确的真实规模，与独立基线比较速度及峰值内存，并声明验收阈值。 |

每个适用层次都记录测试节点及 worker 的实际张量位置和零 fallback。CPU、CUDA、ROCm、Ascend 分别验收，记录各自的型号、dtype 和模型。推理或不可微功能的 backward 可标不适用，但必须说明具体原因。

状态含义：**已验收**受链接证据范围限制；**部分**必须说明限制；**不支持**需有已知不兼容依据；**阻塞**记录待满足的前置条件或待解决的问题；**不适用**必须说明原因。

当前执行摘要见[验证记录](validation.md#execution-results)；[支持表](support.md)只保留任务级状态入口。

支持表仅展示 NVIDIA / CUDA、AMD / ROCm、Ascend。CPU 用于内部回归和数值对拍，已有 CPU 证据保留在验证记录中；每个示例无需先通过 CPU 验收。CUDA 可直接与同一设备上的独立原生 PyTorch 对拍，ROCm、Ascend 同理；前向、相关参数与输入梯度、容差、实际设备放置及零 fallback 要求保持不变。

## 原始 CLI 示例记录

`kind=official-example` 与 `official-tests` 分开：记录未改的原公开入口、固定上游源码 SHA、模型/输入身份、不可变历史运行回执、原流程返回与已核原件摘要，不制造 pytest setup/call/teardown。原单测完整生命周期与独立 oracle 门禁保持不变。

训练代表配置采用功能验收：每 rank 至少三次真实有效参数更新、梯度与参数有限、完整原流程、真实 CUDA 与零回退；声明恢复时链接该历史运行自身的证明。历史三步和 SFT 补充验证/保存尾部是分开的执行。生成保留独立原生 PyTorch CUDA 全部选定输出对照；纯数据预处理保留行/字段/schema/Parquet 对照，不声明 CUDA 数值能力。历史环境不写成最新 checkout 的统一复验，其他模型、设备及脚本变体仍未验证。


## GRPO 有效更新检查

`tools/reproduction/` 提供固定输入预处理和双卡三步检查。模型和原始 GSM8K 文件需已在计算服务器准备；脚本不下载模型。默认选择前六题，每批两题，保留原评分器和 GRPO 公式。

**已验证**：Qwen3.5-0.8B FP16 双卡三步训练，各 rank 三次真实参数更新；两卡逐步变化参数组为 **157/158/157、84/88/86**。每步473组参数与梯度有限，真实累积/裁剪梯度与优化器读取一致，24条新回答、24项有限loss，6份模型分片检查点。原训练程序退出0。完整版本、输入和证据摘要见[GRPO更新验证](../support/grpo-update-validation.json)。

计算环境固定 Jittor 与 compat 为官方 `648e6484ef39eb90f9e5404b34706e0aca9a8818`，未修改 Jittor；还需记录中的 Transformers、TensorDict、TransferQueue、Ray 和对应 adapter。已有 adapter wheel 按记录 SHA 校验后以 `pip install --no-deps` 安装，显式保留上述共同 Jittor/compat 版本；这些 adapter 自身旧依赖 pin 不应覆盖已验证版本。普通 `pip install .` 只安装本包及其直接依赖，不会自动提供完整训练栈。

```bash
python tools/reproduction/prepare_gsm8k.py --raw-dir /path/to/gsm8k --output /tmp/grpo-data --rows 6
python tools/reproduction/run_grpo.py \
  --model /path/to/Qwen3.5-0.8B \
  --train /tmp/grpo-data/train.parquet --validation /tmp/grpo-data/test.parquet \
  --output /tmp/grpo-run --gpus 0,1 \
  --responses-per-prompt 4 --max-response-length 512 \
  --rollout-use-cache 1 --fp32-master-adamw 1 --fsdp-global-clip 1 \
  --vector-fp16-logprobs 1 --gradient-checkpointing 0 --component-preflight inherit
```

模型和梯度保持FP16；FP32主参数和AdamW状态驻留CPU，更新使用有界CUDA FP32块。检查有效回答上的有限优势、完整训练窗口以及每rank三次真实参数变化；允许零优势批次，非零优势数量仍如实报告。缺失rank、空掩码、非有限值或不完整记录均失败。

本次原外层CLI退出1，旧“每轮非零优势”检查结果保留，当前脚本已按允许零优势批次的规则更新。训练通过结论来自原实测的独立核验，没有重写历史退出码。已观察生成/优化器进程的回退计数为0；**全流程生命周期零回退审计仍待补齐**，当前脚本会继续单列此限制，不将它标成已通过。本轮未新增恢复或整模PyTorch精度对拍，不改变其他任务的历史状态。
