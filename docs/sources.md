# 源码与 fixture 归属

[English](sources.en.md)

运行实现和 adapter 测试来自 [Jittor](https://github.com/Jittor/jittor/tree/0a23c2410cf3571e15200466b4caf4019f90d8cf/adapters/jittor_adapters/verl) 提交 `0a23c2410cf3571e15200466b4caf4019f90d8cf`，根目录保留 Jittor 许可证。`*_fixture.py` 从该基线逐字节保留，包括上游许可证声明；这些是受控源码片段，不是完整官方测试集。运行模块中的上游源码摘要保持不变。

上游来源为 [verl 0.9.1](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b)。TensorDict/verl 共用的 axis-2 契约分别保留在两个仓库。固定主仓基线不包含外部 oracle bootstrap，本仓没有伪造该实现。

新增 `upstream/snapshot/` 保存固定提交的未修改官方测试目录，与 adapter fixture 分开；上游许可证位于快照根目录，逐文件 SHA256 位于 `upstream/lock.json`。导入范围、缺失外部资产和执行规则见[上游指南](upstream-guide.md)。
