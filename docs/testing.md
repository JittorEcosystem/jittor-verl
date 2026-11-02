# 测试与验收

[English](testing.en.md) · [README](../README.md)

分三层维护：`tests/` 是不启动 JIT 的 adapter 契约与工具负向测试；`upstream/snapshot/` 是未修改的官方测试；完整任务和多芯片验收需要独立设备环境。默认 CI 只运行第一层和打包检查。

```bash
python tools/run_host_tests.py
python tools/upstream_inventory.py
python tools/check_support.py
python tools/run_upstream_tests.py --backend jittor --device cpu --suite algorithms --output "$STATE/official-jittor.json"
# In an independent PyTorch environment:
python tools/run_upstream_tests.py --backend torch --device cpu --suite algorithms --output "$STATE/official-torch.json"
```

`--suite` 的定义在 `support/upstream-suites.json`；也可重复 `--node` 指定官方文件或节点。运行器隔离本仓库 pytest 配置，保留官方 conftest，拒绝路径越界、backend 身份错误、设备探针错误及 Jittor CPU 回退。禁用自动加载外部 pytest 插件；需要插件的官方测试必须明确维护 runner 依赖与启用策略。任何依赖缺失和收集失败必须修复或记录，不能作为通过。

结果记录收集节点、setup/call/teardown、skip、xfail、错误和版本。exit 0 但没有真正 call passed 时仍失败。设备探针和主进程 fallback 监控不能证明每个参数化测试或分布式子进程的设备；逐项提升支持时需检查每个要求节点的真实 call 通过、无 setup/teardown 失败、独立 PyTorch 数值对照及相应硬件证据。

当前 9 项仍因独立 oracle bootstrap 缺失而跳过，设置 `JITTOR_VERL_ORACLE_BOOTSTRAP` 指向经过审查的外部 bootstrap 才能补验；不能删除 skip 或算作通过。TensorDict CUDA 重建测试以 `--runtime` 显式启用。CPU/CUDA 执行器已提供，但未运行；ROCm/Ascend 仅列待验收，不提供伪装 CUDA 的执行入口。

支持页将官方测试汇总为一行 **单测**。完整模块路径、逐设备状态、节点映射与限制保留在 [`scope.json` 的 `upstream_features`（`group=tests`）](../support/scope.json)，执行证据保留在 [`results.json` 的 `runtime_runs`](../support/results.json)。可用 `--node` 选择模块或参数化节点；模块内有已验收节点不代表其完整收集范围均通过。

示例按任务目录分组：`gdpo_trainer`、`sft/gsm8k`、`sft/multiturn`、`sft/vlm`、`tuning/lora` 分别列项。`sft`、`tuning`、`ascend_extras` 是任务集合，展开一层；任务内模型/后端子目录仍归作变体。完整脚本身份与证据保留在 `scope.json.upstream_features` 的 `group=examples` 项中，链接固定到上游提交。

验收前为每个任务选择可运行的代表脚本/配置，记录脚本、模型/checkpoint 修订与规模、dtype、真实 device、数值容差和目标等级（L1–L4）；与同配置的独立原生 PyTorch 参考对拍，仅记录实测范围及相关输出/梯度/状态。无需跑完该目录所有脚本或模型变体；未选变体、现有硬件无法运行的模型（如 DeepSeek V4）保持未验证，不算失败。任务单元格标“部分”表示覆盖范围有限，不表示已验收代表配置失败，也不能外推到其它模型、脚本或芯片。纯容器教程无需模型 checkpoint：应明确注明不适用，并记录数据形状与操作范围。

## 固定训练协议（从主仓迁入）

完整数值协议由本仓 `tools/training/` 和 `tools/run_training_protocol.py` 维护；不依赖主仓测试目录，也不复制测速入口。`benchmark.py` 仍负责测速；本协议检查同权重、种子 0/7/19、完整请求梯度和三步参数轨迹。主机契约通过不代表数值或硬件验收。

```bash
# 在干净的本仓 checkout 中，使用 Python 3.11 与 C++ 工具链：
python tools/provision_training.py --state-root "$STATE/training" --run
# 已配置好独立环境时：
python tools/run_training_protocol.py --oracle-python "$ORACLE_PY" \
  --candidate-python "$SHIM_PY" --upstream "$UPSTREAM" --wheel "$WHEEL" \
  --device cpu --output "$STATE/evidence"
```

`support/training-protocol.json` 固定上游和 core/compat 源码。候选必须分别从固定 Git 提交安装 `jittor` 与 `jittor-compat`，不能用无法证明来源的 editable 安装。执行器拒绝相同解释器、旧输出目录、缺失依赖和来源不符；缓存按两侧隔离。CUDA 需另行配置真实工具链和设备；ROCm/Ascend 尚未接入该协议。每日 CPU workflow 执行完整协议，并在失败时保留外部日志；首次迁移尚未重新执行数值验收，状态为 `unverified-after-migration`，不更新支持页为通过。

**版本隔离：** 此组件协议固定 VERL `0.10.0.dev`（`e5a627cf…`），只测试 GAE/vanilla PPO loss 与 k3 蒸馏组件；不加载本仓 `0.9.1` adapter，不安装 `jittor-verl` 分发包到该候选环境。它不证明 `0.9.1` adapter、Ray、rollout 或完整 PPO 训练支持。普通官方测试、示例和 adapter 的 `upstream/lock.json` 继续使用 `0.9.1`。

离线汇总也会重新读取 candidate 环境中实际安装的 Jittor、jittor-compat 元数据和
RECORD，核对全部记录的文件哈希，并匹配本次集成提交固定的框架版本。请连同证据保留
candidate 环境；环境缺失、空回执或安装内容变化都会被拒绝，不能仅凭 JSON 声明验收。

<a id="acceptance-criteria"></a>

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


当前执行摘要见[验证记录](validation.md#execution-results)；[支持表](support.md)只保留任务级状态入口。
