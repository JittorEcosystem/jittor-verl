# 常见任务测速

[English](benchmarks.en.md) · [README](../README.md)

提供 GRPO 分组优势计算、GAE 优势/回报，任务名见 `python tools/benchmark.py --help`。使用官方 API 测量这些操作的吞吐。

```bash
python tools/benchmark.py --backend jittor --device cpu --task grpo --batch 32 --width 128 --warmup 5 --iterations 20 --output "$STATE/grpo-candidate.json"
# In the separate PyTorch oracle environment, with matching parameters:
python tools/benchmark.py --backend torch --device cpu --task grpo --batch 32 --width 128 --warmup 5 --iterations 20 --output "$STATE/grpo-oracle.json"
```

测速包含 backend 身份、实际设备探针、每轮同步、warmup、种子、输入 shape、固定版本和原始逐轮时间。GRPO 每组固定 4 个 response；batch 必须为 4 的倍数。指标是输入行/秒。计时区间从操作开始到同步完成。输出位置逐轮校验；CUDA 拒绝 ROCm 平台混用。报告写入仓库外的新文件，记录执行状态。

比较前固定模型无关的相同 shape、线程/硬件/版本和迭代数，先完成数值验证，再看中位延迟与逐轮分布。设备测速结果待补充。

完整梯度和三步训练验收见[固定训练协议](testing.md)。
