# 测试与维护

[English](development.en.md) · [首页](../README.md)

运行 host 契约与打包检查：

```bash
python -m pip install -e '.[test]'
python tools/run_host_tests.py
python tools/check_package.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_package.py --artifacts "$ARTIFACT_DIR"
```

测试读取已安装的 `jittor-compat`，不导入 Jittor；也可用 `JITTOR_COMPAT_SOURCE` 显式指定其包目录，不猜测旁边的主仓 checkout。`JITTOR_VERL_ORACLE_BOOTSTRAP` 可显式指定独立参考 bootstrap，运行可选 oracle 契约；跳过不计作通过。

TensorDict CUDA 契约在 host 收集前排除。另行配置真实设备环境后，在 TensorDict 仓库运行 `JITTOR_TEST_DEVICES=cuda python -m pytest --runtime tests/test_jagged_rebuild_cuda.py`，并在 Jittor 与独立原生 PyTorch 上分别执行，核对设备身份与零回退。不同任务使用独立缓存，首次 JIT 串行。

保留版本、源码守卫及 fixture 许可证。通用数学或 Torch 语义修改归核心/compat。上游私有源码、`module_patcher`、事务所有权或公开 nested API 改变时需复验。根据真实执行更新 `support/scope.json` 和 `support/results.json`，原始日志和产物不提交。

## 维护入口

官方测试导入与能力目录见[上游指南](upstream-guide.md)，验收规则见[测试](testing.md)，性能流程见[测速](benchmarks.md)。修改快照须同步锁、目录及许可证；修改支持声明先补真实证据并通过 `python tools/check_support.py`。CI 检查哈希、工具负向用例、host 契约及 wheel/sdist。
