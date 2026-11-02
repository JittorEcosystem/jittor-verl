# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

## 单测与当前验收

已记录 Jittor 官方测试运行：0 份；完整通过的节点/硬件组合：0 个。这是执行记录，不自动等于数值验收；原生 PyTorch 烟测和历史运行不计入当前 Jittor 运行。

[测试范围与复现命令](testing.md) · `python tools/run_host_tests.py`

本仓主机契约测试：304 通过、9 跳过；不代表张量或设备执行。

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

## 官方测试

229 个原始测试模块。每行是测试目标，不表示其中所有参数化节点或设备均已通过。

| 测试 / 示例及原始路径 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [tests/checkpoint_engine/test_block_placement.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/checkpoint_engine/test_block_placement.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/checkpoint_engine/test_correctness_on_gpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/checkpoint_engine/test_correctness_on_gpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/checkpoint_engine/test_correctness_on_npu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/checkpoint_engine/test_correctness_on_npu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/checkpoint_engine/test_fsdp_lora_only_checkpoint_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/checkpoint_engine/test_fsdp_lora_only_checkpoint_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/checkpoint_engine/test_global_steps_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/checkpoint_engine/test_global_steps_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/checkpoint_engine/test_sglang_fusion_bucketing_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/checkpoint_engine/test_sglang_fusion_bucketing_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/checkpoint_engine/test_sglang_loader.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/checkpoint_engine/test_sglang_loader.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/checkpoint_engine/test_sharded_delta.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/checkpoint_engine/test_sharded_delta.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/checkpoint_engine/test_special_server_adapter.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/checkpoint_engine/test_special_server_adapter.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/checkpoint_engine/test_utils.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/checkpoint_engine/test_utils.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/agent_loop/test_agent_loop_extra_fields_schema_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_agent_loop_extra_fields_schema_on_cpu.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/agent_loop/test_audio_server_contract_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_audio_server_contract_on_cpu.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/agent_loop/test_basic_agent_loop.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_basic_agent_loop.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/agent_loop/test_call_tool_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_call_tool_on_cpu.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/agent_loop/test_gpt_oss_tool_parser.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_gpt_oss_tool_parser.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/agent_loop/test_multi_modal.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_multi_modal.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/agent_loop/test_multimodal_position_ids_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_multimodal_position_ids_on_cpu.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/agent_loop/test_qwen3_tool_parser_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_qwen3_tool_parser_on_cpu.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/agent_loop/test_standalone_rollout.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_standalone_rollout.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/agent_loop/test_tool_call_id_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/agent_loop/test_tool_call_id_on_cpu.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/fully_async_policy/test_async_genrm_config_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/fully_async_policy/test_async_genrm_config_on_cpu.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/reward_loop/test_agent_reward_loop_colocate.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/reward_loop/test_agent_reward_loop_colocate.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/reward_loop/test_agent_reward_loop_standalone.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/reward_loop/test_agent_reward_loop_standalone.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/reward_loop/test_async_token_bucket_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/reward_loop/test_async_token_bucket_on_cpu.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/reward_loop/test_math_verify.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/reward_loop/test_math_verify.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/reward_loop/test_rate_limited_reward_manager_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/reward_loop/test_rate_limited_reward_manager_on_cpu.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/reward_loop/test_reward_model_disrm.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/reward_loop/test_reward_model_disrm.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/reward_loop/test_reward_model_genrm.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/reward_loop/test_reward_model_genrm.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/experimental/vla/test_sim_envs.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/experimental/vla/test_sim_envs.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/model_merger/test_fsdp_merge_non_dtensor_shards_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/model_merger/test_fsdp_merge_non_dtensor_shards_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/model_merger/test_output_validation_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/model_merger/test_output_validation_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/models/test_engine.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/models/test_engine.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/models/test_fsdp_no_padding_on_gpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/models/test_fsdp_no_padding_on_gpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/models/test_fused_kernels_ulysses_sp_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/models/test_fused_kernels_ulysses_sp_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/models/test_liger_vl_compat.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/models/test_liger_vl_compat.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/models/test_model_forward_fused.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/models/test_model_forward_fused.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/models/test_moe_zloss_per_token_loss.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/models/test_moe_zloss_per_token_loss.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/models/test_tiled_mlp_accuracy.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/models/test_tiled_mlp_accuracy.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/models/test_transformer.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/models/test_transformer.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/models/test_transformers_ulysses.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/models/test_transformers_ulysses.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/plugin/test_platform_abstraction.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/plugin/test_platform_abstraction.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/base/test_decorator.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/base/test_decorator.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_auto_padding_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_auto_padding_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_colocated_workers.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_colocated_workers.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_colocated_workers_fused.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_colocated_workers_fused.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_data_transfer.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_data_transfer.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_decorator_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_decorator_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_device_mesh_register.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_device_mesh_register.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_driverfunc_to_worker.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_driverfunc_to_worker.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_fused_workers_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_fused_workers_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_get_set_dispatch_collect_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_get_set_dispatch_collect_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_high_level_scheduling_api.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_high_level_scheduling_api.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_nested_worker.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_nested_worker.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_ray_collectives.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_ray_collectives.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_ray_local_envs_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_ray_local_envs_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_ray_utils_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_ray_utils_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_rvdz.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_rvdz.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_split_resource_pool.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_split_resource_pool.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_worker_group_basics.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_worker_group_basics.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/single_controller/test_worker_group_torch.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/single_controller/test_worker_group_torch.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_distributed/test_fsdp2_cpu_offload_state_dict.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_distributed/test_fsdp2_cpu_offload_state_dict.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_distributed/test_fsdp2_pinned_model_transfer.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_distributed/test_fsdp2_pinned_model_transfer.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_distributed/test_fsdp_ckpt.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_distributed/test_fsdp_ckpt.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_distributed/test_fused_kernels_ulysses_sp.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_distributed/test_fused_kernels_ulysses_sp.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_distributed/test_mcore_config_converter.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_distributed/test_mcore_config_converter.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_distributed/test_mcore_probe_differential.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_distributed/test_mcore_probe_differential.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_distributed/test_megatron_dynamic_cp_features.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_distributed/test_megatron_dynamic_cp_features.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_distributed/test_qwen35_linear_attention_ulysses_sp.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_distributed/test_qwen35_linear_attention_ulysses_sp.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_distributed/test_router_replay_empty_pp.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_distributed/test_router_replay_empty_pp.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_distributed/test_sglang_delta_loop.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_distributed/test_sglang_delta_loop.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_distributed/test_sharded_delta_gather.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_distributed/test_sharded_delta_gather.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_distributed/test_tensor_dict.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_distributed/test_tensor_dict.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_distributed/test_torch_functional.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_distributed/test_torch_functional.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_sanity/test_check_example_naming.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_sanity/test_check_example_naming.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_sanity/test_config_docs.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_sanity/test_config_docs.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_sanity/test_import.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_sanity/test_import.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/special_standalone/test_memory_buffers.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/special_standalone/test_memory_buffers.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/test_base_config_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/test_base_config_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/test_protocol_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/test_protocol_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/test_protocol_v2_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/test_protocol_v2_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/tools/test_function_tool_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/tools/test_function_tool_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/tools/test_mixed_tools_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/tools/test_mixed_tools_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/test_core_algos_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/test_core_algos_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/test_dynamic_policy_losses_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/test_dynamic_policy_losses_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/test_loss_aggregation_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/test_loss_aggregation_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/test_metric_utils_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/test_metric_utils_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/test_reinforce_pp_multiturn_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/test_reinforce_pp_multiturn_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/test_rollout_corr.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/test_rollout_corr.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/test_rollout_corr_integration.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/test_rollout_corr_integration.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/test_rollout_moe_lb_metrics_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/test_rollout_moe_lb_metrics_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/test_spec_decode_metrics_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/test_spec_decode_metrics_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/test_value_loss_normalization_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/test_value_loss_normalization_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/v1/test_agent_loop_tq_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/v1/test_agent_loop_tq_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/v1/test_checkpoint_callback_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/v1/test_checkpoint_callback_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/v1/test_compute_reward_colocate_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/v1/test_compute_reward_colocate_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/v1/test_metrics_aggregator_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/v1/test_metrics_aggregator_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/v1/test_reissue_inflight_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/v1/test_reissue_inflight_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/v1/test_replay_buffer_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/v1/test_replay_buffer_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/v1/test_rollout_profiling_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/v1/test_rollout_profiling_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/v1/test_separate_async_step_switch_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/v1/test_separate_async_step_switch_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/v1/test_streaming_feed_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/v1/test_streaming_feed_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/v1/test_trainer_base_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/v1/test_trainer_base_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/v1/test_v1_async_alignment_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/v1/test_v1_async_alignment_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/ppo/v1/test_v1_async_warmup_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/ppo/v1/test_v1_async_warmup_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/test_constants_ppo_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/test_constants_ppo_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/trainer/test_multi_trajectories_advantage_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/trainer/test_multi_trajectories_advantage_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/ckpt/test_checkpoint_cleanup_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/ckpt/test_checkpoint_cleanup_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/ckpt/test_esi_save_ckpt_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/ckpt/test_esi_save_ckpt_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/ckpt/test_lora_custom_object_save_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/ckpt/test_lora_custom_object_save_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/ckpt/test_megatron_checkpoint_manager_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/ckpt/test_megatron_checkpoint_manager_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/dataset/test_multiturn_sft_dataset_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/dataset/test_multiturn_sft_dataset_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/dataset/test_rl_collate_fn_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/dataset/test_rl_collate_fn_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/dataset/test_rl_dataset_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/dataset/test_rl_dataset_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/debug/test_metrics.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/debug/test_metrics.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/megatron/test_muon_layerwise_bridge_ddp_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/megatron/test_muon_layerwise_bridge_ddp_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/megatron/test_muon_optim_realcfg_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/megatron/test_muon_optim_realcfg_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/megatron/test_muon_optim_wiring_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/megatron/test_muon_optim_wiring_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/megatron/test_optimizer.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/megatron/test_optimizer.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/megatron/test_optimizer_offload_and_load.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/megatron/test_optimizer_offload_and_load.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/megatron/test_pipeline_parallel.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/megatron/test_pipeline_parallel.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/megatron/test_router_replay_model_walk_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/megatron/test_router_replay_model_walk_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/reward_score/reward_score/test_sandbox_fusion_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/reward_score/reward_score/test_sandbox_fusion_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/reward_score/test_sandbox_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/reward_score/test_sandbox_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_activation_offload.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_activation_offload.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_audio_input_support_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_audio_input_support_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_bucketed_weight_transfer.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_bucketed_weight_transfer.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_check_ipc_version_support_on_npu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_check_ipc_version_support_on_npu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_check_profiler_output.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_check_profiler_output.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_config_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_config_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_config_router_replay_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_config_router_replay_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_continuous_token_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_continuous_token_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_dynamic_cp_scheduler.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_dynamic_cp_scheduler.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_experimental_torch_functional_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_experimental_torch_functional_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_flops_counter.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_flops_counter.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_fs_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_fs_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_fsdp2_model_transfer_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_fsdp2_model_transfer_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_fsdp2_peft_wrapping.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_fsdp2_peft_wrapping.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_fsdp_lora_merge.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_fsdp_lora_merge.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_fsdp_wrap_policy_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_fsdp_wrap_policy_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_groupwise.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_groupwise.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_import_utils_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_import_utils_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_linear_cross_entropy.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_linear_cross_entropy.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_megatron_bshd_preprocess.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_megatron_bshd_preprocess.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_megatron_mtp_dcp.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_megatron_mtp_dcp.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_megatron_router_replay_dcp.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_megatron_router_replay_dcp.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_megatron_utils_nested_config.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_megatron_utils_nested_config.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_mlflow_key_sanitization.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_mlflow_key_sanitization.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_model_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_model_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_normalize_peft_param_name.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_normalize_peft_param_name.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_normalize_peft_param_name_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_normalize_peft_param_name_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_npu_vllm_patch_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_npu_vllm_patch_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_nvtx_profile.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_nvtx_profile.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_padding_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_padding_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_precision_debugger_profile.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_precision_debugger_profile.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_prepare_micro_batches_with_group_size.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_prepare_micro_batches_with_group_size.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_rl_insight_logger_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_rl_insight_logger_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_rollout_trace_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_rollout_trace_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_seqlen_balancing.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_seqlen_balancing.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_server_profiler.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_server_profiler.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_sglang_fp8_utils.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_sglang_fp8_utils.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_shared_memory.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_shared_memory.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_special_adapter_path_integration.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_special_adapter_path_integration.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_special_linear_cross_entropy_tp.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_special_linear_cross_entropy_tp.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_special_megatron_kl_loss_tp.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_special_megatron_kl_loss_tp.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_special_mstx_profile.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_special_mstx_profile.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_temp_env_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_temp_env_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_timeout_decorator_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_timeout_decorator_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_tokenizer_normalize_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_tokenizer_normalize_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_torch_functional.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_torch_functional.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_torch_memory_profile.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_torch_memory_profile.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_torch_profile.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_torch_profile.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_tracking_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_tracking_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_transferqueue_utils_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_transferqueue_utils_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_turn_separator_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_turn_separator_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_utils_skip.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_utils_skip.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_vllm_quant_utils_moe_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_vllm_quant_utils_moe_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/test_vllm_weight_name_normalization_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/test_vllm_weight_name_normalization_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/veomni/test_moe_param_export_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/veomni/test_moe_param_export_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/veomni/test_router_replay_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/veomni/test_router_replay_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/utils/veomni/test_special_export_unfused_experts.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/utils/veomni/test_special_export_unfused_experts.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/config/test_actor_config_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/config/test_actor_config_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/config/test_actor_router_replay_sync_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/config/test_actor_router_replay_sync_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/config/test_critic_config_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/config/test_critic_config_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/config/test_engine_config_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/config/test_engine_config_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/config/test_model_config_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/config/test_model_config_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/config/test_optim_config_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/config/test_optim_config_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/engine/megatron/test_router_replay_utils_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/engine/megatron/test_router_replay_utils_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/reward_manager/test_dapo_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/reward_manager/test_dapo_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/reward_manager/test_naive_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/reward_manager/test_naive_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/reward_manager/test_registry_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/reward_manager/test_registry_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/rollout_sglang/test_http_server_engine.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/rollout_sglang/test_http_server_engine.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/rollout_sglang/test_lora_merge_mode_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/rollout_sglang/test_lora_merge_mode_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/rollout_sglang/test_lora_sleep_level.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/rollout_sglang/test_lora_sleep_level.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/rollout_trtllm/test_adapter.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/rollout_trtllm/test_adapter.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/rollout_trtllm/test_async_server.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/rollout_trtllm/test_async_server.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/rollout_trtllm/test_inter_node_rollout.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/rollout_trtllm/test_inter_node_rollout.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/rollout_trtllm/test_trtllm_abort.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/rollout_trtllm/test_trtllm_abort.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/rollout_trtllm/test_trtllm_rollout_utils.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/rollout_trtllm/test_trtllm_rollout_utils.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/rollout_vllm/test_batch_invariant_ops_on_npu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/rollout_vllm/test_batch_invariant_ops_on_npu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/rollout_vllm/test_mtp_hybrid_sleep_acceptance_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/rollout_vllm/test_mtp_hybrid_sleep_acceptance_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/rollout_vllm/test_submitter_gate_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/rollout_vllm/test_submitter_gate_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/rollout_vllm/test_vllm_abort.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/rollout_vllm/test_vllm_abort.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/rollout_vllm/test_vllm_generation_determinism.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/rollout_vllm/test_vllm_generation_determinism.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/test_hf_rollout.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/test_hf_rollout.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/test_llm_server_response_length_cap_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/test_llm_server_response_length_cap_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/test_llm_server_routed_experts_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/test_llm_server_routed_experts_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/test_pd_disaggregation.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/test_pd_disaggregation.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/test_router_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/test_router_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/test_sglang_async_rollout_multimodal_delta.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/test_sglang_async_rollout_multimodal_delta.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/test_sglang_rollout_sharding_manager.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/test_sglang_rollout_sharding_manager.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/test_vision_placeholder_tokens_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/test_vision_placeholder_tokens_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/test_vllm_cli_args_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/test_vllm_cli_args_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/test_vllm_moe_param_converter_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/test_vllm_moe_param_converter_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/test_vllm_pd_disaggregation_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/test_vllm_pd_disaggregation_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/rollout/test_vllm_weight_update_utils_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/rollout/test_vllm_weight_update_utils_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/test_chunked_topk_log_probs_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/test_chunked_topk_log_probs_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/test_distillation_topk_symmetry_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/test_distillation_topk_symmetry_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/test_engine_detach_tree_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/test_engine_detach_tree_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/test_engine_forward_step_detach_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/test_engine_forward_step_detach_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/test_engine_return_model_output_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/test_engine_return_model_output_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/test_engine_workers_lora_sync.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/test_engine_workers_lora_sync.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/test_engine_workers_mini_batch_trace_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/test_engine_workers_mini_batch_trace_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/test_fsdp_gradient_accumulation_sync_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/test_fsdp_gradient_accumulation_sync_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/test_fsdp_temperature_scaling_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/test_fsdp_temperature_scaling_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/test_megatron_ddp_config_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/test_megatron_ddp_config_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/test_megatron_distillation_only_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/test_megatron_distillation_only_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/test_megatron_value_head_cp_layout_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/test_megatron_value_head_cp_layout_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/test_packed_pad_to_length_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/test_packed_pad_to_length_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tests/workers/test_router_replay_engine_helpers_on_cpu.py](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/tests/workers/test_router_replay_engine_helpers_on_cpu.py) | 未验证 | 未验证 | 未验证 | 未验证 |

## 官方示例

126 个具有执行入口的官方示例/教程脚本。依赖、资源和启动参数以固定原件为准；发现入口不代表已经运行成功。配置、辅助模块与普通文档不单列为验收项。

| 测试 / 示例及原始路径 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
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

本仓 adapter/工具契约与证据字段保留在[维护记录](../support/README.md)，不据此提升官方测试或示例的支持状态。

[Testing / 测试](testing.md) · [Official guides / 官方教程](upstream-guide.md) · [Benchmarks / 测速](benchmarks.md)
