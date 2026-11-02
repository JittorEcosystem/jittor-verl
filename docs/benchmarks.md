# 常见任务测速

[English](benchmarks.en.md) · [README](../README.md)

提供 GRPO 分组优势计算、GAE 优势/回报，任务名见 `python tools/benchmark.py --help`。保留官方调用路径；没有训练或端到端吞吐承诺。

```bash
python tools/benchmark.py --backend jittor --device cpu --task grpo --batch 32 --width 128 --warmup 5 --iterations 20 --output "$STATE/grpo-candidate.json"
# In the separate PyTorch oracle environment, with matching parameters:
python tools/benchmark.py --backend torch --device cpu --task grpo --batch 32 --width 128 --warmup 5 --iterations 20 --output "$STATE/grpo-oracle.json"
```

测速包含 backend 身份、实际设备探针、每轮同步、warmup、种子、输入 shape、固定版本和原始逐轮时间。GRPO 每组固定 4 个 response；batch 必须为 4 的倍数。指标是输入行/秒。初始化和输入生成不在计时内，操作后同步在计时内。输出位置逐轮校验；CUDA 拒绝 ROCm 平台混用。报告只写外部新文件，失败不产生成功测速记录。

比较前固定模型无关的相同 shape、线程/硬件/版本和迭代数，先完成数值验证，再看中位延迟与逐轮分布。当前没有发布真实设备测速成绩；CI 只验证工具参数与防误用行为。

完整梯度和三步训练数值验收使用[固定训练协议](testing.md)，测速结果不替代它。
