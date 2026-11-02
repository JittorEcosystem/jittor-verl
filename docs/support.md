# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

## 单测与当前验收

已记录 Jittor 官方测试运行：0 份；完整通过的节点/硬件组合：0 个。这是执行记录，不自动等于数值验收；原生 PyTorch 烟测和历史运行不计入当前 Jittor 运行。

[测试范围与复现命令](testing.md) · `python tools/run_host_tests.py`

本仓主机契约测试：313 通过、9 跳过；不代表张量或设备执行。

## 验收标准

**未验证（待验收）**表示没有匹配证据，或已有证据深度不足，不等于不支持。主机测试只验证 fixture、适配逻辑和工具。已有有限验收只覆盖记录中的节点及断言，不自动授予 L2/L3。

| 层次 | 所需证据 |
|---|---|
| L1：能运行 | 真实官方 API 无错误执行；仅导入成功不够，不声明数值一致。 |
| L2：数值对齐 | 独立原生 PyTorch 环境；上游版本、checkpoint、全部参数与 buffers、输入、seed、dtype、device 一致。对比输出/logits/loss，以及所有相关输入梯度和参数梯度，包含 None/零/NaN/Inf 掩码。运行前声明各 dtype 的 atol/rtol，不要求逐位相同。 |
| L3：训练/状态对齐 | 多步 loss、参数和优化器状态轨迹；声明 checkpoint 能力时还需保存与恢复验收。 |
| L4：性能验收 | 同步执行，使用明确的真实规模，与独立基线比较速度及峰值内存，并声明验收阈值；仅输出耗时不算验收。 |

每个适用层次都要求节点实际张量位于声明的真实设备，并且零 fallback；父进程探针不能证明 worker 或测试节点。CPU、CUDA、ROCm、Ascend 分别验收，一张卡、一个 dtype 或模型不能代表整个家族。推理或不可微功能的 backward 可标不适用，但必须说明具体原因。

状态含义：**已验收**受链接证据范围限制；**部分**必须说明限制；**不支持**需有已知不兼容依据；**阻塞**表示记录中的前置条件或未解决失败，不是通过（解决前保留待验收并说明限制）；**不适用**必须说明原因。L1–L4 是验收定义，不是本次新增的通过徽章。

## 测试与示例

单测汇总为一行，具体可执行示例在同一表内逐项列出。发现入口不代表运行验收。

| 测试 / 示例 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [单测](testing.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ascend_extras/grpo_trainer/run_glm5_2_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/grpo_trainer/run_glm5_2_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ascend_extras/grpo_trainer/run_qwen3_235b_256k_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/grpo_trainer/run_qwen3_235b_256k_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ascend_extras/grpo_trainer/run_qwen3_30b_a3b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/grpo_trainer/run_qwen3_30b_a3b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ascend_extras/grpo_trainer/run_qwen3_32b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/grpo_trainer/run_qwen3_32b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ascend_extras/grpo_trainer/run_qwen3_5_122b_a10b_32k_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/grpo_trainer/run_qwen3_5_122b_a10b_32k_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ascend_extras/grpo_trainer/run_qwen3_next_80b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/grpo_trainer/run_qwen3_next_80b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ascend_extras/ppo_trainer/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/ppo_trainer/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/cispo_trainer/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/cispo_trainer/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/aime2024_multiturn_w_tool.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/aime2024_multiturn_w_tool.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/dapo_multiturn_w_tool.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/dapo_multiturn_w_tool.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/full_hh_rlhf.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/full_hh_rlhf.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/geo3k.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/geo3k.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/geo3k_multiturn_w_tool.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/geo3k_multiturn_w_tool.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/gsm8k.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/gsm8k.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/gsm8k_multiturn_sft.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/gsm8k_multiturn_sft.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/gsm8k_multiturn_w_tool.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/gsm8k_multiturn_w_tool.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/gsm8k_tool_agent_loop.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/gsm8k_tool_agent_loop.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/hellaswag.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/hellaswag.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/math_dataset.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/math_dataset.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/multiturn.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/multiturn.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/openr1mm.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/openr1mm.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/pokemon.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/pokemon.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/preprocess_search_r1_dataset.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/preprocess_search_r1_dataset.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/data_preprocess/tinyllava_video_r1.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/tinyllava_video_r1.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/dppo_trainer/run_qwen3_30b_a3b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/dppo_trainer/run_qwen3_30b_a3b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/gdpo_trainer/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gdpo_trainer/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/generation/run_deepseek_llm_7b.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/generation/run_deepseek_llm_7b.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/gmpo_trainer/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gmpo_trainer/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/gpg_trainer/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gpg_trainer/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/gpg_trainer/run_qwen3_8b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gpg_trainer/run_qwen3_8b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_deepseek_v3_671b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_deepseek_v3_671b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_deepseek_v4_flash_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_deepseek_v4_flash_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_deepseek_v4_veomni.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_deepseek_v4_veomni.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_glm4_1v_9b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_glm4_1v_9b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_gpt_oss_20b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_gpt_oss_20b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_gpt_oss_20b_veomni.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_gpt_oss_20b_veomni.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_hy_v3_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_hy_v3_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_kimi_k2_6_glm5_1_megatron_lite.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_kimi_k2_6_glm5_1_megatron_lite.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_minicpm_o_2_6_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_minicpm_o_2_6_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_mistral_nemo_12b_skyworkrm_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_mistral_nemo_12b_skyworkrm_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_moonlight_16b_a3b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_moonlight_16b_a3b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_nemotron_nano_v3_30b_a3b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_nemotron_nano_v3_30b_a3b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen2-7b_math_megatron_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen2-7b_math_megatron_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen2_5_32b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen2_5_32b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen2_5_vl_7b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen2_5_vl_7b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen2_5_vl_7b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen2_5_vl_7b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_235b_a22b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_235b_a22b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_30b_a3b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_30b_a3b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_30b_a3b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_30b_a3b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_30b_veomni.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_30b_veomni.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_4b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_4b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_5-122b-a10b_veomni.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_5-122b-a10b_veomni.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_5_122b_a10b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_5_122b_a10b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_5_27b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_5_27b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_5_27b_fsdp_turbo.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_5_27b_fsdp_turbo.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_5_2b_openr1_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_5_2b_openr1_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_5_2b_video_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_5_2b_video_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_5_35b_a3b_veomni.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_5_35b_a3b_veomni.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_5_35b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_5_35b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_5_35b_fsdp_turbo.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_5_35b_fsdp_turbo.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_5_35b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_5_35b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_5_35b_megatron_lite.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_5_35b_megatron_lite.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_5_397b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_5_397b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_8b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_8b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_next_80b_a3b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_next_80b_a3b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_vl_235b_a22b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_vl_235b_a22b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_vl_30b_a3b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_vl_30b_a3b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_vl_30b_a3b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_vl_30b_a3b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_vl_30b_moe_veomni.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_vl_30b_moe_veomni.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_vl_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_vl_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_qwen3_vl_8b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_vl_8b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/grpo_trainer/run_seed_oss_36b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_seed_oss_36b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/gspo_trainer/run_qwen3_30b_a3b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gspo_trainer/run_qwen3_30b_a3b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/gspo_trainer/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gspo_trainer/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/mtp_trainer/run_mimo_7b_mtp_fully_async_megatron_multinode.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/mtp_trainer/run_mimo_7b_mtp_fully_async_megatron_multinode.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/mtp_trainer/run_mimo_7b_mtp_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/mtp_trainer/run_mimo_7b_mtp_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/mtp_trainer/run_mimo_7b_mtp_rl_vllm_sgl_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/mtp_trainer/run_mimo_7b_mtp_rl_vllm_sgl_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/on_policy_distillation_trainer/run_qwen3_0.6b_opd_veomni.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer/run_qwen3_0.6b_opd_veomni.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/on_policy_distillation_trainer/run_qwen3_5_2b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer/run_qwen3_5_2b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/on_policy_distillation_trainer/run_qwen3_5_4b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer/run_qwen3_5_4b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/on_policy_distillation_trainer/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/on_policy_distillation_trainer/run_qwen3_8b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer/run_qwen3_8b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/on_policy_distillation_trainer/run_qwen3_8b_mopd_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer/run_qwen3_8b_mopd_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/on_policy_distillation_trainer/run_qwen3_8b_mopd_veomni.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer/run_qwen3_8b_mopd_veomni.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/on_policy_distillation_trainer/run_qwen3_vl_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer/run_qwen3_vl_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/otb_trainer/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/otb_trainer/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ppo_trainer/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ppo_trainer/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ppo_trainer/run_qwen3_8b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ppo_trainer/run_qwen3_8b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/prefix_grouper/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/prefix_grouper/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/profile/run_qwen2_5_7b_torch_profile.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/profile/run_qwen2_5_7b_torch_profile.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/profile/run_qwen2_5_vl_7b_torch_memory.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/profile/run_qwen2_5_vl_7b_torch_memory.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/profile/run_qwen3_8b_npu_profile_discrete.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/profile/run_qwen3_8b_npu_profile_discrete.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/profile/run_qwen3_8b_npu_profile_e2e.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/profile/run_qwen3_8b_npu_profile_e2e.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/reinforce_plus_plus_trainer/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/reinforce_plus_plus_trainer/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/remax_trainer/run_qwen2.5_math_7b_sync_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/remax_trainer/run_qwen2.5_math_7b_sync_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/remax_trainer/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/remax_trainer/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/rloo_trainer/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/rloo_trainer/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/rollout_correction/run_qwen2_5_7b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/rollout_correction/run_qwen2_5_7b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/rollout_correction/run_qwen2_5_7b_fsdp_multi_rs.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/rollout_correction/run_qwen2_5_7b_fsdp_multi_rs.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/router_replay/run_qwen3_30b_a3b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/router_replay/run_qwen3_30b_a3b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/router_replay/run_qwen3_5_35b_a3b_veomni.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/router_replay/run_qwen3_5_35b_a3b_veomni.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sapo_trainer/run_qwen3_30b_a3b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sapo_trainer/run_qwen3_30b_a3b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sapo_trainer/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sapo_trainer/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sft/gsm8k/run_deepseek_coder_6_7b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k/run_deepseek_coder_6_7b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sft/gsm8k/run_deepseek_v4_megatron_lite.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k/run_deepseek_v4_megatron_lite.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sft/gsm8k/run_gemma_2b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k/run_gemma_2b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sft/gsm8k/run_gemma_7b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k/run_gemma_7b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sft/gsm8k/run_nemotron_nano_v3_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k/run_nemotron_nano_v3_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sft/gsm8k/run_qwen2_5_0_5b_automodel.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k/run_qwen2_5_0_5b_automodel.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sft/gsm8k/run_qwen2_5_0_5b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k/run_qwen2_5_0_5b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sft/gsm8k/run_qwen3_30b_automodel.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k/run_qwen3_30b_automodel.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sft/gsm8k/run_qwen3_5_397b_a17b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k/run_qwen3_5_397b_a17b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sft/gsm8k/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sft/gsm8k/run_qwen_megatron_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k/run_qwen_megatron_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sft/gsm8k/run_seed_oss_36b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k/run_seed_oss_36b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sft/multiturn/run_qwen2_5_0_5b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/multiturn/run_qwen2_5_0_5b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/sft/vlm/run_qwen3_vl_2b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/vlm/run_qwen3_vl_2b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/tuning/lora/run_qwen2_5_vl_7b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/lora/run_qwen2_5_vl_7b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/tuning/lora/run_qwen3_30b_a3b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/lora/run_qwen3_30b_a3b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/tuning/lora/run_qwen3_8b_from_adapter_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/lora/run_qwen3_8b_from_adapter_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/tuning/lora/run_qwen3_8b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/lora/run_qwen3_8b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/tuning/lora/run_qwen3_8b_merge_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/lora/run_qwen3_8b_merge_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/tuning/scaling/run_qwen2_5_32b_megatron.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/scaling/run_qwen2_5_32b_megatron.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/tuning/scaling/run_qwen2_5_72b_fsdp.sh](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/scaling/run_qwen2_5_72b_fsdp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |

单测证据只覆盖已记录的节点与硬件。已验收子集在此汇总为“部分”，即使每个模块都有少量证据，也不能推导整套单测通过；完整验收需要完整收集与执行证据。模块/节点映射及限制见测试页入口。主机契约与原生 PyTorch 运行不会提升此行状态。

本仓 adapter/工具契约与证据字段保留在[维护记录](../support/README.md)，不据此提升官方测试或示例的支持状态。

[Testing / 测试](testing.md) · [Official guides / 官方教程](upstream-guide.md) · [Benchmarks / 测速](benchmarks.md)
