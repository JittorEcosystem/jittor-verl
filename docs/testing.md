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

示例大项按 `examples/` 下第一级任务目录分组，例如 `examples/gdpo_trainer`；更深层的模型/设备变体仍归入该任务。完整脚本清单和逐脚本证据保留在 `scope.json.upstream_features` 的 `group=examples` 项中，公开目录链接固定到上游提交。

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
