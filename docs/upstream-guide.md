# 官方教程与能力目录

[English](upstream-guide.en.md) · [README](../README.md)

教程直接引用固定提交 `1876b06d0a3e4e71e06230be10af14492ca8a75b`：

- [GRPO training examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer)
- [PPO training examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ppo_trainer)
- [Algorithm implementation](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py)
- [Configuration entries](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config)

按示例要求准备模型、数据集和分布式服务。按所选训练配置安装 TensorDict、Transformers、vLLM 集成。

最小接入示例：[examples/minimal.py](../examples/minimal.py)。在已部署 Jittor 前端的环境中执行 `python examples/minimal.py`。

[任务支持](support.md) · [测试验收](testing.md) · [源码记录](sources.md) · [快照维护](../support/README.md)
