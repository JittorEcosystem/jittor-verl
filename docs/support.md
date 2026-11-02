# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

这是唯一支持范围表，由范围与证据生成。官方能力发现目录不是验收结果，目录数量也不是支持率分母。

主机契约：268 通过、9 跳过；没有张量/设备执行。缺少外部独立 oracle bootstrap 的项目保持明确跳过。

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

每个已验收单元格都要求框架/集成/上游源码匹配、真实平台、零 fallback 增量、每个要求节点完整通过，以及独立 PyTorch 对照和数值断言审查。单卡结论不能扩展为整个芯片家族。

[Testing / 测试](testing.md) · [Capability discovery / 能力目录](upstream-guide.md) · [Benchmarks / 测速](benchmarks.md)

先更新范围和真实证据，再执行 `python tools/support_matrix.py --update`。主机通过不自动提升设备状态；字段格式见 support 记录说明。
