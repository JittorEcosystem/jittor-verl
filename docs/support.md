# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

部分验证覆盖所列配置；未验证表示证据不足。点击芯片状态查看详情。按建议实施优先级排序，优先完成上方任务。

[验证记录](validation.md) · [验收标准与复现方法](testing.md#acceptance-criteria)

已完成代表配置：13/27（CUDA 12 项；CPU 纯数据 1 项，CUDA 不适用）。其他变体保持逐源状态；L4 速度未严格验证。

| 项目 | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|
| [单测](testing.md) | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) |
| [GRPO 训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer) | [部分验证](validation.md#examples-grpo-trainer) | [未验证](validation.md#examples-grpo-trainer) | [未验证](validation.md#examples-grpo-trainer) |
| [PPO 训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ppo_trainer) | [部分验证](validation.md#examples-ppo-trainer) | [未验证](validation.md#examples-ppo-trainer) | [未验证](validation.md#examples-ppo-trainer) |
| [数学问答监督微调](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k) | [部分验证](validation.md#examples-sft-gsm8k) | [未验证](validation.md#examples-sft-gsm8k) | [未验证](validation.md#examples-sft-gsm8k) |
| [多轮对话监督微调](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/multiturn) | [部分验证](validation.md#examples-sft-multiturn) | [未验证](validation.md#examples-sft-multiturn) | [未验证](validation.md#examples-sft-multiturn) |
| [LoRA 微调](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/lora) | [未验证](validation.md#examples-tuning-lora) | [未验证](validation.md#examples-tuning-lora) | [未验证](validation.md#examples-tuning-lora) |
| [训练数据预处理](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess) | [未验证](validation.md#examples-data-preprocess) | [未验证](validation.md#examples-data-preprocess) | [未验证](validation.md#examples-data-preprocess) |
| [模型文本生成](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/generation) | [部分验证](validation.md#examples-generation) | [未验证](validation.md#examples-generation) | [未验证](validation.md#examples-generation) |
| [视觉语言模型监督微调](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/vlm) | [未验证](validation.md#examples-sft-vlm) | [未验证](validation.md#examples-sft-vlm) | [未验证](validation.md#examples-sft-vlm) |
| [在线策略蒸馏](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer) | [未验证](validation.md#examples-on-policy-distillation-trainer) | [未验证](validation.md#examples-on-policy-distillation-trainer) | [未验证](validation.md#examples-on-policy-distillation-trainer) |
| [REINFORCE++ 训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/reinforce_plus_plus_trainer) | [部分验证](validation.md#examples-reinforce-plus-plus-trainer) | [未验证](validation.md#examples-reinforce-plus-plus-trainer) | [未验证](validation.md#examples-reinforce-plus-plus-trainer) |
| [RLOO 训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/rloo_trainer) | [部分验证](validation.md#examples-rloo-trainer) | [未验证](validation.md#examples-rloo-trainer) | [未验证](validation.md#examples-rloo-trainer) |
| [REMAX 训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/remax_trainer) | [未验证](validation.md#examples-remax-trainer) | [未验证](validation.md#examples-remax-trainer) | [未验证](validation.md#examples-remax-trainer) |
| [GSPO 训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gspo_trainer) | [部分验证](validation.md#examples-gspo-trainer) | [未验证](validation.md#examples-gspo-trainer) | [未验证](validation.md#examples-gspo-trainer) |
| [GDPO 训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gdpo_trainer) | [未验证](validation.md#examples-gdpo-trainer) | [未验证](validation.md#examples-gdpo-trainer) | [未验证](validation.md#examples-gdpo-trainer) |
| [DPPO 训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/dppo_trainer) | [未验证](validation.md#examples-dppo-trainer) | [未验证](validation.md#examples-dppo-trainer) | [未验证](validation.md#examples-dppo-trainer) |
| [CISPO 训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/cispo_trainer) | [部分验证](validation.md#examples-cispo-trainer) | [未验证](validation.md#examples-cispo-trainer) | [未验证](validation.md#examples-cispo-trainer) |
| [GMPO 训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gmpo_trainer) | [部分验证](validation.md#examples-gmpo-trainer) | [未验证](validation.md#examples-gmpo-trainer) | [未验证](validation.md#examples-gmpo-trainer) |
| [GPG 训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gpg_trainer) | [部分验证](validation.md#examples-gpg-trainer) | [未验证](validation.md#examples-gpg-trainer) | [未验证](validation.md#examples-gpg-trainer) |
| [SAPO 训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sapo_trainer) | [未验证](validation.md#examples-sapo-trainer) | [未验证](validation.md#examples-sapo-trainer) | [未验证](validation.md#examples-sapo-trainer) |
| [采样策略偏差修正](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/rollout_correction) | [部分验证](validation.md#examples-rollout-correction) | [未验证](validation.md#examples-rollout-correction) | [未验证](validation.md#examples-rollout-correction) |
| [大规模模型训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/scaling) | [未验证](validation.md#examples-tuning-scaling) | [未验证](validation.md#examples-tuning-scaling) | [未验证](validation.md#examples-tuning-scaling) |
| [专家路由重放](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/router_replay) | [未验证](validation.md#examples-router-replay) | [未验证](validation.md#examples-router-replay) | [未验证](validation.md#examples-router-replay) |
| [MTP 训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/mtp_trainer) | [未验证](validation.md#examples-mtp-trainer) | [未验证](validation.md#examples-mtp-trainer) | [未验证](validation.md#examples-mtp-trainer) |
| [前缀分组训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/prefix_grouper) | [未验证](validation.md#examples-prefix-grouper) | [未验证](validation.md#examples-prefix-grouper) | [未验证](validation.md#examples-prefix-grouper) |
| [OTB 训练](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/otb_trainer) | [未验证](validation.md#examples-otb-trainer) | [未验证](validation.md#examples-otb-trainer) | [未验证](validation.md#examples-otb-trainer) |
| [训练性能分析](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/profile) | [未验证](validation.md#examples-profile) | [未验证](validation.md#examples-profile) | [未验证](validation.md#examples-profile) |
