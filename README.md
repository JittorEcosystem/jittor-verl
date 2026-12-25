# Jittor verl

[English](README.en.md) · [使用文档](docs/index.md)

为固定版本的 **verl** 提供 **Jittor + jittor.compat** 适配。安装并启用 Jittor 前端后，保持官方 Python API、训练入口和配置方式。

## 版本与状态

| 组件 | 配套版本 |
|---|---|
| verl | 0.9.1 |
| Jittor / jittor-compat | 2.0.2 |
| 本 adapter | 2.0.0.dev1（开发版） |

已完成22项代表配置验收（21项CUDA、1项CPU纯数据流程）；逐项模型与设备范围见下方记录。详见[支持范围](docs/support.md)与[验证记录](docs/validation.md)。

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

已完成代表配置 **22/27**（CUDA 21 项，CPU 纯数据 1 项；该数据流程 CUDA 数值执行不适用）。逐源范围见生成的[支持页](docs/support.md)和[验证记录](docs/validation.md)。


## 可选适配

发布记录保留各自实际模型与历史运行环境：LoRA和视觉微调使用Qwen3.5-0.8B；前缀分组使用Qwen3-0.6B、SDPA/FSDP2。已测的本地AMP断点状态侧文件通过`JITTOR_VERL_AMP_CHECKPOINT=1`启用，视觉输入搬运通过`JITTOR_VERL_QWEN35_VLM_INPUTS=1`启用，固定源码的前缀分组消费者通过`JITTOR_VERL_PREFIX_GROUPER_CONSUMER=1`启用。三者默认关闭，启用后校验上游源码身份，训练目标沿用原实现。HF异步rollout复用verl原模型工厂，为稠密因果模型及条件生成模型保持完整权重流。

本次在已发布19项基础上补充在线策略蒸馏（OPD）、OTB与训练性能分析三项；实际有效命令、运行包及输入摘要保存在`support/results.json`。复现需使用对应归档运行环境与观察器/case资产；默认依赖版本不等于全部历史环境。

GRPO修复后的 Qwen3.5-0.8B FP16 双卡三步训练及真实参数更新已验证；运行方式和版本见[GRPO检查](docs/testing.md#grpo-有效更新检查)。

OPD记录为Qwen3.5-0.8B FP16双卡学生与独立单卡冻结Qwen3.5-2B教师；OTB双卡五步。性能分析保留原双卡三步及独立完整模型profiler开关输出/梯度验证；首步参数未变化，第二、三步有更新，不按三次有效训练更新计。

## CUDA 推理权重常驻

对显存充足的 CUDA `hf_async` 训练任务，可设 `actor_rollout_ref.rollout.free_cache_engine=false`。推理权重在更新间保留在显存中，每步仍完整同步 Actor 权重。显存不足时保留默认值 `true`。此选项不改变教师模型和 NPU 的行为。

## 可选的 NPU 双请求生成

在 Ray 作业的 `runtime_env.env_vars` 中同时设置 `JITTOR_VERL_HF_ASYNC_USE_CACHE=1` 和 `JITTOR_VERL_NPU_PAIR_DECODE=1`。仅适用于稠密 Qwen3.5 的 `hf_async` Actor。生成服务最多接收 4 个并发请求，提示长度和输出上限相同的请求可两条合批，等待 150 毫秒后单独执行。每条请求独立采样和停止。批量计算可能改变 FP16 舍入与采样结果，默认关闭。教师打分、性能采集和非默认采样沿用原路径。

单请求生成可单独启用 `JITTOR_VERL_HF_ASYNC_USE_CACHE=1` 与 `JITTOR_VERL_NPU_LAST_LOGIT=1`，只对最后一个位置计算词表输出。需要提示词打分时仍计算完整输出。
