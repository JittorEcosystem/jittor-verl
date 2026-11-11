# Jittor verl

[English](README.en.md) · [使用文档](docs/index.md)

为固定版本的 **verl** 提供 **Jittor + jittor.compat** 适配。安装并启用 Jittor 前端后，保持官方 Python API、训练入口和配置方式。

双卡 GRPO 复验中，每个 rank 调用优化器 3 次，**有效参数更新均为 0 次**。查看[分析交接、验收标准和原始证据入口](docs/reproduction.md#run-027)。

## 版本与状态

| 组件 | 配套版本 |
|---|---|
| verl | 0.9.1 |
| Jittor / jittor-compat | 2.0.2 |
| 本 adapter | 2.0.0.dev1（开发版） |

主机契约检查已通过，官方运行与芯片验收待验证。详见[支持范围](docs/support.md)与[验证记录](docs/validation.md)。

## 开始使用

1. 按[安装与运行](docs/quickstart.md)安装配套依赖并启用 Jittor 前端。核心与 compat 随依赖安装。
2. 使用[固定版本的官方教程](docs/upstream-guide.md)，保留官方 API 和使用方式。
3. 按[测试指南](docs/testing.md)核验目标功能，再按[测速指南](docs/benchmarks.md)测量GRPO/GAE 计算。

## 文档

| 我要做什么 | 入口 |
|---|---|
| 安装并尝试运行 | [安装与运行](docs/quickstart.md) |
| 查询某功能、某芯片是否支持 | [功能与芯片支持](docs/support.md) |
| 运行测试、查看当前验收 | [测试与验证](docs/testing.md) |
| 比较延迟与吞吐 | [测速](docs/benchmarks.md) |
| 升级适配或创建其他库的 adapter | [开发与维护](docs/development.md) |

## 仓库结构

```text
jittor_verl/        verl 专属适配代码
upstream/           固定版本的官方测试与来源校验
tests/              adapter 自身测试
examples/           最小接入示例
support/            功能范围、当前证据与场景模板
tools/              测试、测速和维护工具
docs/               面向使用者与维护者的文档
```

每个下游项目独立维护一个仓库；通用计算能力修回 Jittor，Torch 公共语义修回 compat。本仓只维护 verl 专属适配。目录职责与维护方式可作为其他 adapter 的参考。

[许可证](LICENSE.txt) · [官方 verl](https://github.com/verl-project/verl)

已完成代表配置 **13/27**（CUDA 12 项，CPU 纯数据 1 项；该数据流程 CUDA 数值执行不适用）。逐源范围见生成的[支持页](docs/support.md)和[验证记录](docs/validation.md)。
