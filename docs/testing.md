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
