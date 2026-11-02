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

主机测试使用已安装的 `jittor-compat`；也可用 `JITTOR_COMPAT_SOURCE` 指定其包目录。`JITTOR_VERL_ORACLE_BOOTSTRAP` 可显式指定独立参考 bootstrap，启用可选 oracle 契约。

设备执行按[测试指南](testing.md)进行。每个任务使用独立缓存，首次 JIT 编译串行运行。

保留版本、源码守卫及 fixture 许可证。通用数学或 Torch 语义修改归核心/compat。上游私有源码、`module_patcher`、事务所有权或公开 nested API 改变时需复验。根据真实执行更新 `support/scope.json` 和 `support/results.json`，原始日志和产物保存在仓库外。

## 维护入口

官方测试导入与能力目录见[快照维护](../support/README.md)，验收规则见[测试](testing.md)，性能流程见[测速](benchmarks.md)。修改快照须同步锁、目录及许可证；修改支持声明先补真实证据并通过 `python tools/check_support.py`。CI 检查哈希、工具负向用例、host 契约及 wheel/sdist。
