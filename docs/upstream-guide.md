# 官方教程与能力目录

[English](upstream-guide.en.md) · [README](../README.md)

教程直接引用固定提交 `1876b06d0a3e4e71e06230be10af14492ca8a75b`，不复制一套易过期的完整教程：

- [GRPO training examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer)
- [PPO training examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ppo_trainer)
- [Algorithm implementation](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py)
- [Configuration entries](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config)

这里只补 Jittor 环境部署、版本指纹和设备证据规则。上游示例可能要求模型、分布式集群或其它 adapter，不能由本仓库的主机测试推导其可用。verl 的训练链还可能依赖 TensorDict、Transformers、vLLM 等独立集成；它们需要分别安装和验收。

`support/upstream-catalog.json` 是从锁定的官方输入再生成的能力发现目录，包含测试文件、API 模块、教程示例、advantage/policy loss 注册及 Hydra 配置。它不是“全部已支持功能”，目录数量也不是支持率分母。正式 pytest 参数化节点只有实际收集后才写入外部结果。

```bash
python tools/upstream_inventory.py
python tools/upstream_inventory.py --write-catalog
```

`upstream/lock.json` 记录固定版本、提交和每个快照文件的 SHA256。快照带完整官方测试目录、原始示例/教程脚本与许可证，但不含完整项目源码；默认运行套件只是精选文件。增删改任一快照文件都会拒绝验证。升级时从新提交重新导入并人工审查差异，不能为消除报错直接刷新旧文件哈希。

最小接入例子：[examples/minimal.py](../examples/minimal.py)。在已部署 frontend 的专用环境中执行 `python examples/minimal.py`；这同样属于待验收的真实执行，不是 host CI。

[支持页](support.md) 在同一表内先列汇总的“单测”一行，再列示例任务目录；平铺教程保留各自主题。YAML 配置、API 声明和普通文档保留为参考资料，不单列为验收目标。脚本发现只检查入口，依赖和实际执行行为仍需验证。
