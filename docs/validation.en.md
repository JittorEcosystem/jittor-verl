# Validation records

[中文](validation.md) · [English](validation.en.md)

Selected configurations, execution results and remaining coverage, organized by task. Ordered by recommended implementation priority; complete the tasks above first.

Rules: [testing](testing.en.md#acceptance-criteria). Maintenance: [record contract](../support/README.en.md#validation-template).

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-grpo-trainer"></a>

## GRPO training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer)

<a id="examples-ascend-extras-grpo-trainer"></a>

[Ascend configurations](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/grpo_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/grpo_trainer/run_qwen3_5_27b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Verified | [Jittor — official example task02 job159415](#execution-official-example-task02-job159415) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; historical immutable receipts retained.; L3

Candidate command: `python -m verl.trainer.main_ppo algorithm.adv_estimator=grpo algorithm.norm_adv_by_std_in_grpo=true algorithm.use_kl_in_reward=false critic.enable=false 'data.train_files=${TRAIN_PARQUET}' 'data.val_files=${VALIDATION_PARQUET}' data.train_batch_size=2 data.shuffle=false data.seed=42 data.dataloader_num_workers=0 data.max_prompt_length=512 data.max_response_length=128 data.filter_overlong_prompts=false data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false actor_rollout_ref.model.path=${MODEL} actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.use_kl_loss=true actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.ref.fsdp_config.param_offload=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.offload_policy=false actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.do_sample=true actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive reward.num_workers=1 reward.reward_model.enable=false trainer.device=cuda trainer.use_v1=true trainer.v1.trainer_mode=sync trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.total_epochs=3 trainer.total_training_steps=3 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=1 'trainer.logger=[console]' trainer.resume_mode=disable transfer_queue.enable=true transfer_queue.backend.SimpleStorage.num_data_storage_units=1 +ray_kwargs.ray_init.address=${RAY_ADDRESS} 'ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ASSET}' 'trainer.rollout_data_dir=${CASE_ASSET}'`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=Qwen/Qwen3.5-0.8B; input=fixed original GSM8K rows; see immutable input identity digest; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-ppo-trainer"></a>

## PPO training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ppo_trainer)

<a id="examples-ascend-extras-ppo-trainer"></a>

[Ascend configurations](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/ppo_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/ppo_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Verified | [Jittor — official example task03 job161480](#execution-official-example-task03-job161480) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; historical immutable receipts retained.; L3

Candidate command: `python -m verl.trainer.main_ppo algorithm.adv_estimator=gae algorithm.use_kl_in_reward=false critic.enable=true 'data.train_files=${TRAIN_PARQUET}' 'data.val_files=${VALIDATION_PARQUET}' data.train_batch_size=2 data.shuffle=false data.seed=42 data.dataloader_num_workers=0 data.max_prompt_length=512 data.max_response_length=16 data.filter_overlong_prompts=false data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false actor_rollout_ref.model.path=${MODEL} actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.use_kl_loss=true actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer_impl=ppo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.ref.fsdp_config.param_offload=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.n=1 actor_rollout_ref.rollout.do_sample=false actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive critic.model.path=${MODEL} critic.strategy=fsdp2 critic.model.use_remove_padding=false critic.model.enable_gradient_checkpointing=false +critic.model.override_config.attn_implementation=eager critic.fsdp.strategy=fsdp2 critic.fsdp.model_dtype=fp16 '+critic.fsdp.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' critic.fsdp.use_torch_compile=false critic.fsdp.param_offload=false critic.fsdp.optimizer_offload=false critic.ppo_mini_batch_size=2 critic.ppo_micro_batch_size_per_gpu=1 critic.forward_micro_batch_size_per_gpu=1 critic.use_dynamic_bsz=false critic.optim.lr=1e-5 critic.optim.optimizer_impl=ppo_optimizer_observer critic.optim.optimizer=CriticObservedAdamW ++critic.optim.override_optimizer_config.eps=0.0001 reward.num_workers=1 reward.reward_model.enable=false trainer.device=cuda trainer.use_v1=true trainer.v1.trainer_mode=sync trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.total_epochs=3 trainer.total_training_steps=3 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=1 'trainer.logger=[console]' trainer.resume_mode=disable transfer_queue.enable=true transfer_queue.backend.SimpleStorage.num_data_storage_units=1 +ray_kwargs.ray_init.address=${RAY_ADDRESS} 'ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ASSET}'`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=Qwen/Qwen3.5-0.8B; input=fixed original GSM8K rows; see immutable input identity digest; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-sft-gsm8k"></a>

## Math question-answering fine-tuning

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/gsm8k)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/sft/gsm8k/run_qwen2_5_0_5b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Verified | [Jittor — official example task04 job159152](#execution-official-example-task04-job159152) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; historical immutable receipts retained.; L3

Candidate command: `python -m verl.trainer.sft_trainer data.train_batch_size=2 data.micro_batch_size_per_gpu=1 data.use_dynamic_bsz=false data.max_length=512 data.num_workers=0 data.pad_mode=no_padding data.enable_thinking_default=false +data.apply_chat_template_kwargs.enable_thinking=false model.use_remove_padding=false model.enable_gradient_checkpointing=false +model.override_config.attn_implementation=eager engine.strategy=fsdp2 engine.model_dtype=fp16 engine.dtype=float16 '+engine.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' engine.use_no_sync_for_gradient_accumulation=false engine.use_torch_compile=false engine.param_offload=false engine.optimizer_offload=false optim.optimizer_impl=grpo_optimizer_observer optim.optimizer=ObservedAdamW ++optim.override_optimizer_config.eps=0.0001 trainer.total_training_steps=1 trainer.total_epochs=1 trainer.n_gpus_per_node=1 trainer.nnodes=1 'trainer.logger=[console]' trainer.resume_mode=disable trainer.test_freq=-1 trainer.save_freq=-1 model.path="${MODEL}"`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=Qwen/Qwen3.5-0.8B; input=fixed original SFT dataset; historical steps and tail recorded separately; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-sft-multiturn"></a>

## Multi-turn conversation fine-tuning

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/multiturn)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/sft/multiturn/run_qwen2_5_0_5b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Verified | [Jittor — official example task05 job159153](#execution-official-example-task05-job159153) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; historical immutable receipts retained.; L3

Candidate command: `python -m verl.trainer.sft_trainer data.train_batch_size=1 data.micro_batch_size_per_gpu=1 data.use_dynamic_bsz=false data.max_length=512 data.num_workers=0 data.pad_mode=no_padding data.custom_cls.name=Qwen35TextMultiTurnDataset data.enable_thinking_default=false +data.apply_chat_template_kwargs.enable_thinking=false model.use_remove_padding=false model.enable_gradient_checkpointing=false +model.override_config.attn_implementation=eager engine.strategy=fsdp2 engine.model_dtype=fp16 engine.dtype=float16 '+engine.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' engine.use_torch_compile=false engine.param_offload=false engine.optimizer_offload=false optim.lr=1e-6 optim.optimizer_impl=grpo_optimizer_observer optim.optimizer=ObservedAdamW ++optim.override_optimizer_config.eps=0.0001 trainer.total_training_steps=1 trainer.total_epochs=1 trainer.n_gpus_per_node=1 trainer.nnodes=1 'trainer.logger=[console]' trainer.resume_mode=disable trainer.test_freq=-1 trainer.save_freq=-1 model.path="${MODEL}"`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=Qwen/Qwen3.5-0.8B; input=fixed original SFT dataset; historical steps and tail recorded separately; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-tuning-lora"></a>

## LoRA fine-tuning

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/lora)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/tuning/lora/run_qwen3_8b_merge_fsdp.sh; NVIDIA CUDA; actual device pointers and memory type2 checked (physical identifiers withheld) | Verified | [Jittor — official example task06 job167831](#execution-official-example-task06-job167831) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; source-bound historical CUDA receipts and whole-flow zero fallback reviewed.; L3

Candidate command: `python -m verl.trainer.main_ppo algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False "data.train_files=${TRAIN_PARQUET}" "data.val_files=${VALIDATION_PARQUET}" data.train_batch_size=2 data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=True data.truncation=error "actor_rollout_ref.model.path=${MODEL}" actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True actor_rollout_ref.model.lora.merge=True actor_rollout_ref.model.lora_rank=8 actor_rollout_ref.model.lora_alpha=16 actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 actor_rollout_ref.actor.optim.lr=1.0e-05 actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24576 actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.entropy_coeff=0 actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.gpu_memory_utilization=0.6 actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.load_format=safetensors actor_rollout_ref.rollout.layered_summon=True actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=24576 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=24576 actor_rollout_ref.ref.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 actor_rollout_ref.ref.fsdp_config.param_offload=True trainer.balance_batch=True trainer.val_before_train=True 'trainer.logger=["console","tensorboard","file"]' trainer.project_name=official_grpo_default_v1 trainer.experiment_name=grpo-167831 trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.save_freq=20 trainer.test_freq=5 trainer.total_epochs=1 ray_kwargs.ray_init.runtime_env.py_executable=null algorithm.adv_estimator=grpo algorithm.norm_adv_by_std_in_grpo=true algorithm.use_kl_in_reward=false critic.enable=false "data.train_files=${TRAIN_PARQUET}" "data.val_files=${VALIDATION_PARQUET}" data.train_batch_size=2 data.shuffle=false data.seed=42 data.dataloader_num_workers=0 data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=false data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false "actor_rollout_ref.model.path=${MODEL}" actor_rollout_ref.model.lora_rank=8 actor_rollout_ref.model.lora_alpha=16 actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.use_kl_loss=true actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.ref.fsdp_config.param_offload=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.offload_policy=false actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.response_length=512 actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.do_sample=true actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive reward.num_workers=1 reward.reward_model.enable=false trainer.device=cuda trainer.use_v1=true trainer.v1.trainer_mode=sync trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.total_epochs=3 trainer.total_training_steps=3 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=1 'trainer.logger=[console]' trainer.project_name=official_grpo_cuda_entry trainer.experiment_name=grpo-167831 "trainer.default_local_dir=${CASE_ROOT}/checkpoints" trainer.resume_mode=disable transfer_queue.enable=true transfer_queue.backend.SimpleStorage.num_data_storage_units=1 "+ray_kwargs.ray_init.address=${RAY_ADDRESS}" "ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ROOT}/worker-python" "trainer.rollout_data_dir=${CASE_ROOT}/original-rollouts" "++ray_kwargs.ray_init.runtime_env.env_vars.CCACHE_CONFIGPATH=\"${CASE_ROOT}/ccache.conf\"" "++ray_kwargs.ray_init.runtime_env.env_vars.CCACHE_DIR=\"${CASE_ROOT}/ccache\"" "++ray_kwargs.ray_init.runtime_env.env_vars.CUDA_HOME=\"${CASE_ROOT}/toolchain\"" "++ray_kwargs.ray_init.runtime_env.env_vars.CUDA_PATH=\"${CASE_ROOT}/toolchain\"" '++ray_kwargs.ray_init.runtime_env.env_vars.DISABLE_MULTIPROCESSING="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.GRPO_ALLOCATION_JSON=\"${CASE_ROOT}/allocation.json\"" "++ray_kwargs.ray_init.runtime_env.env_vars.GRPO_OBSERVER_ROOT=\"${CASE_ROOT}/observer\"" '++ray_kwargs.ray_init.runtime_env.env_vars.HF_HUB_OFFLINE="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_DIST_RENDEZVOUS_DIR=\"${CASE_ROOT}/nccl-rendezvous-train\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_FSDP2_FLAT="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_DISTRIBUTED_AUTO_INIT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_KEEP_HOME="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_PROJECT_ROOT=\"${CASE_ROOT}/case-original512-public-raw-cuda2-v1\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_SHIM="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_SKIP_EXT_BUILD="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TRANSFORMERS_MATERIALIZED_INIT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_AMP_CHECKPOINT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_FSDP2_RESIDENT_REFERENCE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_EVIDENCE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_ROLLOUT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_USE_CACHE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_AUTO_FLUSH_OPS="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BACKEND="cuda"' "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_CC_PATH=\"${CASE_ROOT}/g++\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_GDB_PATH=""' "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_NCCL_INCLUDE_PATH=\"${CASE_ROOT}/include\"" "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_NCCL_LIB_PATH=\"${CASE_ROOT}/lib\"" "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_NVCC_PATH=\"${CASE_ROOT}/nvcc\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_CUTT="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_MKL="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_MPI="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_NCCL="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_CUDA_KERNEL_MATH="strict"' "++ray_kwargs.ray_init.runtime_env.env_vars.JT_GLOO_ROOT=\"${CASE_ROOT}/install-gloo-8d8f8645\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_MPI="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_RENDEZVOUS_TIMEOUT_S="1800"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_USE_CUDA="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_USE_CUDA_MANAGED_ALLOCATOR="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_USE_NFEF_ALLOCATOR="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_USE_PARALLEL_OP_COMPILER="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_USE_SFRL_ALLOCATOR="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_USE_TEMP_ALLOCATOR="0"' "++ray_kwargs.ray_init.runtime_env.env_vars.LD_LIBRARY_PATH=\"${CASE_ROOT}/lib:\"" '++ray_kwargs.ray_init.runtime_env.env_vars.LORA_PHASE="train"' '++ray_kwargs.ray_init.runtime_env.env_vars.MKL_NUM_THREADS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_DEBUG="INFO"' '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_P2P_DISABLE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SHM_DISABLE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.OPENBLAS_NUM_THREADS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.RLHF_OBSERVER_ROOT=\"${CASE_ROOT}/observer\"" '++ray_kwargs.ray_init.runtime_env.env_vars.RLHF_PUBLIC_GRAD_NORM_DTYPE="float32"' '++ray_kwargs.ray_init.runtime_env.env_vars.RLHF_PUBLIC_INITIAL_SCALE="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.RL_COMPLETION_EVIDENCE=\"${CASE_ROOT}/process-evidence\"" '++ray_kwargs.ray_init.runtime_env.env_vars.TRANSFORMERS_OFFLINE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_CORRECT_JAGGED_POSITIONS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_DEVICE="cuda"' '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_PLATFORM="nvidia"' '++ray_kwargs.ray_init.runtime_env.env_vars.backend_fallback="error"'`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701; input=model_manifest: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701; data_files: {'train': {'sha256': '3deb2266e59bae3c5453af1725268f9283d07ce3640b7061f29106c90bfa215f', 'bytes': 7580}, 'test': {'sha256': '7eeb14f21f34e0290aef3c8d161c3c204eb8c04285e735ea3e3f366bdf2b305c', 'bytes': 8335}}; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-data-preprocess"></a>

## Training data preparation

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | examples/data_preprocess/gsm8k.py; CPU pure-data processing; no accelerator numerical claim | Verified | [Jittor — official example task07 job155011](#execution-official-example-task07-job155011) | Pure-data processing: CUDA numerical execution is not applicable. Other datasets and variants remain unverified. |
| NVIDIA / CUDA | examples/data_preprocess/gsm8k.py | Not applicable | — | Pure-data processing: CUDA numerical execution is not applicable. Other datasets and variants remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; historical immutable receipts retained.; Host

Candidate command: `python examples/data_preprocess/gsm8k.py --local_dataset_path "${FIXED_GSM8K_2X2_PARQUET}" --local_save_dir "${DATA_OUTPUT}"`

Reference command: `Independent native PyTorch executes the same selected original public workflow with the fixed inputs.`

Model / input / dtype / tolerance: model=not applicable; input=fixed original GSM8K rows; see immutable input identity digest; dtype=pure data; atol=Not recorded; rtol=Not recorded


<a id="examples-generation"></a>

## Model text generation

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/generation)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/generation/run_deepseek_llm_7b.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Verified | [Jittor — official example task08 job161902](#execution-official-example-task08-job161902) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; historical immutable receipts retained.; L2

Candidate command: `MODEL_PATH="${MODEL}" NNODES=1 NGPUS_PER_NODE=1 ROLLOUT_TP=1 PROMPT_LENGTH=256 RESPONSE_LENGTH=16 N_SAMPLES=1 DATA_PATH="${INPUT_PARQUET}" OUTPUT_PATH="${OUTPUT_PARQUET}" bash upstream/snapshot/examples/generation/run_deepseek_llm_7b.sh actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.temperature=0.0 actor_rollout_ref.rollout.top_p=1.0`

Reference command: `Independent native PyTorch executes the same selected original public workflow with the fixed inputs.`

Model / input / dtype / tolerance: model=Qwen/Qwen3.5-0.8B; input=fixed original GSM8K rows; see immutable input identity digest; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-sft-vlm"></a>

## Vision-language model fine-tuning

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sft/vlm)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/sft/vlm/run_qwen3_vl_2b_fsdp.sh; NVIDIA CUDA; actual device pointers and memory type2 checked (physical identifiers withheld) | Verified | [Jittor — official example task09 job167823](#execution-official-example-task09-job167823) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; source-bound historical CUDA receipts and whole-flow zero fallback reviewed.; L3

Candidate command: `python -m verl.trainer.sft_trainer "data.train_files=${TRAIN_PARQUET}" data.train_batch_size=96 data.max_length=2048 data.pad_mode=no_padding data.truncation=error data.use_dynamic_bsz=True data.max_token_len_per_gpu=65536 "model.path=${MODEL}" model.use_remove_padding=False engine=fsdp optim=fsdp optim.lr=2e-5 optim.lr_warmup_steps_ratio=0.01 optim.weight_decay=0.1 'optim.betas=[0.9,0.95]' optim.clip_grad=1.0 optim.min_lr_ratio=0.1 optim.warmup_style=cosine engine.ulysses_sequence_parallel_size=1 engine.strategy=fsdp2 engine.fsdp_size=-1 trainer.test_freq=-1 trainer.save_freq=4000 'trainer.logger=[console,wandb]' trainer.project_name=verl_sft_test trainer.experiment_name=pokemon-qwen3-2b-fsdp-fsdp2-sp1-fsdp-1202a1 trainer.total_epochs=10 "trainer.default_local_dir=${CASE_ROOT}/checkpoints-candidate" trainer.resume_mode=auto trainer.max_ckpt_to_keep=5 'checkpoint.save_contents=[model,optimizer,extra]' "data.train_files=${TRAIN_PARQUET}" "data.val_files=${VALIDATION_PARQUET}" data.train_batch_size=1 data.micro_batch_size_per_gpu=1 data.use_dynamic_bsz=false data.max_length=1024 data.num_workers=0 data.train_max_samples=1 data.val_max_samples=1 data.pad_mode=no_padding data.enable_thinking_default=false +data.apply_chat_template_kwargs.enable_thinking=false "model.path=${MODEL}" model.use_remove_padding=false model.enable_gradient_checkpointing=false +model.override_config.attn_implementation=eager engine.strategy=fsdp2 engine.model_dtype=fp16 engine.dtype=float16 '+engine.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' engine.use_torch_compile=false engine.param_offload=false engine.optimizer_offload=false optim.lr=1e-6 optim.optimizer_impl=grpo_optimizer_observer optim.optimizer=ObservedAdamW ++optim.override_optimizer_config.eps=0.0001 trainer.total_training_steps=3 trainer.total_epochs=3 trainer.n_gpus_per_node=1 trainer.nnodes=1 'trainer.logger=[console]' trainer.resume_mode=disable trainer.test_freq=-1 trainer.save_freq=-1`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 81b36f03127af6045d391380c5743f628b3653ae4048e7877dc5d9b1ae87c4f3; input=model_manifest: 81b36f03127af6045d391380c5743f628b3653ae4048e7877dc5d9b1ae87c4f3; data_files: {'train': {'sha256': '5153cb42a24056f7cf41ff1e775854f5ceab719b5b0e186c4ca8482c86551537', 'bytes': 167600}, 'test': {'sha256': '661b00505e1fa498df0ab689c6c84c59892963cfb0b91e3094a0189d1d079ca1', 'bytes': 20437}}; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-on-policy-distillation-trainer"></a>

## On-policy distillation

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/on_policy_distillation_trainer/run_qwen3_5_2b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Verified | [Jittor — official example task10 job173706](#execution-official-example-task10-job173706) | Other configurations and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Original on-policy distillation entry; Qwen3.5-0.8B FP16 student2CUDA+differentQwen3.5-2B frozen teacher1CUDA; 2prompts x2responses,512tokens,3globalsteps,originalK1/usePG=True/useTaskRewards=False; L4

Candidate command: `DEVICE=gpu VERL_USE_UV=0 INFER_BACKEND=hf_async STUDENT_MODEL='${MODEL}' TEACHER_MODEL='${TEACHER_MODEL}' TRAIN_FILE='${TRAIN_PARQUET}' VAL_FILE='${VALIDATION_PARQUET}' NGPUS_PER_NODE=2 NNODES=1 TEACHER_WORLD_SIZE=1 ROLLOUT_TP=1 TEACHER_TP=1 TEACHER_EP=1 TRAIN_BATCH_SIZE=2 PPO_MINI_BATCH_SIZE=2 MAX_PROMPT_LENGTH=512 MAX_RESPONSE_LENGTH=512 PPO_MAX_TOKEN_LEN_PER_GPU=1024 TOTAL_EPOCHS=3 SAVE_FREQ=-1 TEST_FREQ=-1 bash "${VERL_SOURCE}/examples/on_policy_distillation_trainer/run_qwen3_5_2b_fsdp.sh" trainer.use_v1=true trainer.v1.trainer_mode=sync algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false 'data.train_files=['"'"'${TRAIN_PARQUET}'"'"']' 'data.val_files=['"'"'${VALIDATION_PARQUET}'"'"']' data.train_batch_size=2 data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=true data.truncation=error 'actor_rollout_ref.model.path=${MODEL}' actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.actor.fsdp_config.dtype=float16 actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.use_torch_compile=false actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.ppo_max_token_len_per_gpu=1024 actor_rollout_ref.actor.optim.lr=1e-6 ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_k=0 actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.max_model_len=1025 actor_rollout_ref.rollout.enforce_eager=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false reward.reward_model.rollout.name=hf distillation.enabled=true distillation.nnodes=1 distillation.n_gpus_per_node=1 'distillation.teacher_models.teacher_model.model_path=${TEACHER_MODEL}' distillation.teacher_models.teacher_model.num_replicas=1 distillation.teacher_models.teacher_model.inference.name=hf_async distillation.teacher_models.teacher_model.inference.dtype=float16 +distillation.teacher_models.teacher_model.inference.mode=async distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=1 distillation.teacher_models.teacher_model.inference.data_parallel_size=1 distillation.teacher_models.teacher_model.inference.expert_parallel_size=1 +distillation.teacher_models.teacher_model.inference.pipeline_model_parallel_size=1 distillation.teacher_models.teacher_model.inference.temperature=1.0 distillation.teacher_models.teacher_model.inference.max_model_len=1025 distillation.teacher_models.teacher_model.inference.max_num_batched_tokens=1025 distillation.teacher_models.teacher_model.inference.max_num_seqs=4 distillation.teacher_models.teacher_model.inference.enforce_eager=true distillation.distillation_loss.loss_mode=k1 distillation.distillation_loss.topk=64 distillation.distillation_loss.use_task_rewards=false distillation.distillation_loss.use_policy_gradient=true distillation.distillation_loss.policy_loss_mode=vanilla distillation.distillation_loss.loss_max_clamp=10.0 distillation.distillation_loss.log_prob_min_clamp=-10.0 trainer.nnodes=1 trainer.n_gpus_per_node=2 trainer.total_epochs=3 trainer.total_training_steps=3 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=-1 transfer_queue.enable=true transfer_queue.backend.SimpleStorage.num_data_storage_units=1 trainer.resume_mode=disable 'trainer.logger=['"'"'console'"'"']' trainer.project_name=jittor_verl_opd trainer.experiment_name=qwen35_08b_teacher2b_fp16_3steps 'trainer.default_local_dir=${ALLOCATION_ROOT}/checkpoints' trainer.default_hdfs_dir=null 'ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ASSET}/worker-python' actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW data.shuffle=false data.seed=42 data.dataloader_num_workers=0 +data.apply_chat_template_kwargs.enable_thinking=false trainer.device=cuda critic.enable=false reward.num_workers=1 reward.reward_model.enable=false actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.checkpoint_engine.backend=naive actor_rollout_ref.rollout.seed=42 '+ray_kwargs.ray_init.address=${RAY_ADDRESS}' 'trainer.rollout_data_dir=${CASE_ASSET}/runs/original-rollouts'`

Reference command: `Not selected: functional training acceptance`

Model / input / dtype / tolerance: model=Qwen/Qwen3.5-0.8B; input=Not recorded; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-reinforce-plus-plus-trainer"></a>

## REINFORCE++ training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/reinforce_plus_plus_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/reinforce_plus_plus_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Verified | [Jittor — official example task11 job161478](#execution-official-example-task11-job161478) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; historical immutable receipts retained.; L3

Candidate command: `python -m verl.trainer.main_ppo actor_rollout_ref.actor.policy_loss.loss_mode=vanilla algorithm.adv_estimator=reinforce_plus_plus algorithm.use_kl_in_reward=true actor_rollout_ref.actor.entropy_coeff=0 critic.enable=false 'data.train_files=${TRAIN_PARQUET}' 'data.val_files=${VALIDATION_PARQUET}' data.train_batch_size=2 data.shuffle=false data.seed=42 data.dataloader_num_workers=0 data.max_prompt_length=512 data.max_response_length=128 data.filter_overlong_prompts=false data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false actor_rollout_ref.model.path=${MODEL} actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.ref.fsdp_config.param_offload=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.offload_policy=false actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.do_sample=true actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive reward.num_workers=1 reward.reward_model.enable=false trainer.device=cuda trainer.use_v1=true trainer.v1.trainer_mode=sync trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.total_epochs=3 trainer.total_training_steps=3 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=1 'trainer.logger=[console]' trainer.resume_mode=disable transfer_queue.enable=true transfer_queue.backend.SimpleStorage.num_data_storage_units=1 +ray_kwargs.ray_init.address=${RAY_ADDRESS} 'ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ASSET}' 'trainer.rollout_data_dir=${CASE_ASSET}'`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=Qwen/Qwen3.5-0.8B; input=fixed original GSM8K rows; see immutable input identity digest; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-rloo-trainer"></a>

## RLOO training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/rloo_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/rloo_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Verified | [Jittor — official example task12 job159458](#execution-official-example-task12-job159458) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; historical immutable receipts retained.; L3

Candidate command: `python -m verl.trainer.main_ppo actor_rollout_ref.actor.policy_loss.loss_mode=vanilla algorithm.adv_estimator=rloo algorithm.use_kl_in_reward=true actor_rollout_ref.actor.entropy_coeff=0 critic.enable=false 'data.train_files=${TRAIN_PARQUET}' 'data.val_files=${VALIDATION_PARQUET}' data.train_batch_size=2 data.shuffle=false data.seed=42 data.dataloader_num_workers=0 data.max_prompt_length=512 data.max_response_length=128 data.filter_overlong_prompts=false data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false actor_rollout_ref.model.path=${MODEL} actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.ref.fsdp_config.param_offload=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.offload_policy=false actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.do_sample=true actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive reward.num_workers=1 reward.reward_model.enable=false trainer.device=cuda trainer.use_v1=true trainer.v1.trainer_mode=sync trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.total_epochs=3 trainer.total_training_steps=3 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=1 'trainer.logger=[console]' trainer.resume_mode=disable transfer_queue.enable=true transfer_queue.backend.SimpleStorage.num_data_storage_units=1 +ray_kwargs.ray_init.address=${RAY_ADDRESS} 'ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ASSET}' 'trainer.rollout_data_dir=${CASE_ASSET}'`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=Qwen/Qwen3.5-0.8B; input=fixed original GSM8K rows; see immutable input identity digest; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-remax-trainer"></a>

## REMAX training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/remax_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/remax_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; actual device pointers and memory type2 checked (physical identifiers withheld) | Verified | [Jittor — official example task13 job168047](#execution-official-example-task13-job168047) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; source-bound historical CUDA receipts and whole-flow zero fallback reviewed.; L3

Candidate command: `python -m verl.trainer.main_ppo algorithm.adv_estimator=remax algorithm.use_kl_in_reward=True algorithm.kl_penalty=kl algorithm.kl_ctrl.kl_coef=0.001 "data.train_files=${TRAIN_PARQUET}" "data.val_files=${VALIDATION_PARQUET}" data.train_batch_size=2 data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=True data.truncation=error "actor_rollout_ref.model.path=${MODEL}" actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24576 actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0 actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.gpu_memory_utilization=0.6 actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=24576 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=24576 actor_rollout_ref.ref.fsdp_config.param_offload=True trainer.balance_batch=True trainer.critic_warmup=0 'trainer.logger=["console","wandb"]' trainer.project_name=official_remax_greedy_baseline trainer.experiment_name=qwen35-08b-remax-168047 trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.save_freq=20 trainer.test_freq=5 trainer.total_epochs=10 ray_kwargs.ray_init.runtime_env.py_executable=null model_engine=dp actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.2 actor_rollout_ref.actor.clip_ratio_c=3.0 actor_rollout_ref.actor.loss_agg_mode=token-mean reward.reward_manager.name=naive reward.reward_model.rollout.name=hf_async actor_rollout_ref.actor.policy_loss.loss_mode=vanilla algorithm.adv_estimator=remax algorithm.use_kl_in_reward=true actor_rollout_ref.actor.entropy_coeff=0 algorithm.kl_penalty=kl algorithm.kl_ctrl.kl_coef=0.001 critic.enable=false "data.train_files=${TRAIN_PARQUET}" "data.val_files=${VALIDATION_PARQUET}" data.train_batch_size=2 data.shuffle=false data.seed=42 data.dataloader_num_workers=0 data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=false data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false "actor_rollout_ref.model.path=${MODEL}" actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.ref.fsdp_config.param_offload=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.offload_policy=false actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.do_sample=true actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive reward.num_workers=1 reward.reward_model.enable=false trainer.device=cuda trainer.use_v1=false trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.total_epochs=3 trainer.total_training_steps=3 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=1 'trainer.logger=[console]' trainer.project_name=official_remax_cuda_entry trainer.experiment_name=qwen35-08b-remax-168047 "trainer.default_local_dir=${CASE_ROOT}/checkpoints" trainer.resume_mode=disable transfer_queue.enable=false transfer_queue.backend.SimpleStorage.num_data_storage_units=1 "+ray_kwargs.ray_init.address=${RAY_ADDRESS}" "ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ROOT}/worker-python" "trainer.rollout_data_dir=${CASE_ROOT}/original-rollouts" "++ray_kwargs.ray_init.runtime_env.env_vars.CCACHE_CONFIGPATH=\"${CASE_ROOT}/ccache.conf\"" "++ray_kwargs.ray_init.runtime_env.env_vars.CCACHE_DIR=\"${CASE_ROOT}/ccache\"" "++ray_kwargs.ray_init.runtime_env.env_vars.CUDA_HOME=\"${CASE_ROOT}/toolchain\"" "++ray_kwargs.ray_init.runtime_env.env_vars.CUDA_PATH=\"${CASE_ROOT}/toolchain\"" '++ray_kwargs.ray_init.runtime_env.env_vars.DISABLE_MULTIPROCESSING="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.GRPO_ALLOCATION_JSON=\"${CASE_ROOT}/allocation.json\"" "++ray_kwargs.ray_init.runtime_env.env_vars.GRPO_OBSERVER_ROOT=\"${CASE_ROOT}/observer\"" '++ray_kwargs.ray_init.runtime_env.env_vars.HF_HUB_OFFLINE="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_DIST_RENDEZVOUS_DIR=\"${CASE_ROOT}/nccl-rendezvous\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_FSDP2_FLAT="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_DISTRIBUTED_AUTO_INIT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_KEEP_HOME="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_PROJECT_ROOT=\"${CASE_ROOT}/case-remax-tensor-flip-cuda2-v7\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_SHIM="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_SKIP_EXT_BUILD="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TRANSFORMERS_MATERIALIZED_INIT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_FSDP2_RESIDENT_REFERENCE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_EVIDENCE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_ROLLOUT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_USE_CACHE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_AUTO_FLUSH_OPS="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BACKEND="cuda"' "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_CC_PATH=\"${CASE_ROOT}/g++\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_GDB_PATH=""' "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_NCCL_INCLUDE_PATH=\"${CASE_ROOT}/include\"" "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_NCCL_LIB_PATH=\"${CASE_ROOT}/lib\"" "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_NVCC_PATH=\"${CASE_ROOT}/nvcc\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_CUTT="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_MKL="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_MPI="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_NCCL="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_CUDA_KERNEL_MATH="strict"' "++ray_kwargs.ray_init.runtime_env.env_vars.JT_GLOO_ROOT=\"${CASE_ROOT}/install-gloo-8d8f8645\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_MPI="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_RENDEZVOUS_TIMEOUT_S="1800"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_USE_CUDA="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_USE_PARALLEL_OP_COMPILER="0"' "++ray_kwargs.ray_init.runtime_env.env_vars.LD_LIBRARY_PATH=\"${CASE_ROOT}/lib:\"" '++ray_kwargs.ray_init.runtime_env.env_vars.MKL_NUM_THREADS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_DEBUG="INFO"' '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_P2P_DISABLE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SHM_DISABLE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.OPENBLAS_NUM_THREADS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.RLHF_OBSERVER_ROOT=\"${CASE_ROOT}/observer\"" '++ray_kwargs.ray_init.runtime_env.env_vars.RLHF_PUBLIC_GRAD_NORM_DTYPE="float32"' '++ray_kwargs.ray_init.runtime_env.env_vars.RLHF_PUBLIC_INITIAL_SCALE="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.RL_COMPLETION_EVIDENCE=\"${CASE_ROOT}/process-evidence\"" '++ray_kwargs.ray_init.runtime_env.env_vars.TRANSFORMERS_OFFLINE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_CORRECT_JAGGED_POSITIONS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_DEVICE="cuda"' '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_PLATFORM="nvidia"' '++ray_kwargs.ray_init.runtime_env.env_vars.backend_fallback="error"'`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701; input=model_manifest: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701; data_files: {'train': {'sha256': '3deb2266e59bae3c5453af1725268f9283d07ce3640b7061f29106c90bfa215f', 'bytes': 7580}, 'test': {'sha256': '7eeb14f21f34e0290aef3c8d161c3c204eb8c04285e735ea3e3f366bdf2b305c', 'bytes': 8335}}; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-gspo-trainer"></a>

## GSPO training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gspo_trainer)

<a id="examples-ascend-extras-gspo-trainer"></a>

[Ascend configurations](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/gspo_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/gspo_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Verified | [Jittor — official example task14 job163799](#execution-official-example-task14-job163799) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; historical immutable receipts retained.; L3

Candidate command: `python -m verl.trainer.main_ppo actor_rollout_ref.actor.policy_loss.loss_mode=gspo actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean actor_rollout_ref.actor.clip_ratio_low=0.0003 actor_rollout_ref.actor.clip_ratio_high=0.0004 actor_rollout_ref.actor.clip_ratio_c=10.0 algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false actor_rollout_ref.actor.entropy_coeff=0 critic.enable=false 'data.train_files=${TRAIN_PARQUET}' 'data.val_files=${VALIDATION_PARQUET}' data.train_batch_size=2 data.shuffle=false data.seed=42 data.dataloader_num_workers=0 data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=false data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false actor_rollout_ref.model.path=${MODEL} actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.ref.fsdp_config.param_offload=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.offload_policy=false actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.do_sample=true actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive reward.num_workers=1 reward.reward_model.enable=false trainer.device=cuda trainer.use_v1=true trainer.v1.trainer_mode=sync trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.total_epochs=5 trainer.total_training_steps=5 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=1 'trainer.logger=[console]' trainer.resume_mode=disable transfer_queue.enable=true transfer_queue.backend.SimpleStorage.num_data_storage_units=1 +ray_kwargs.ray_init.address=${RAY_ADDRESS} 'ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ASSET}' 'trainer.rollout_data_dir=${CASE_ASSET}'`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=Qwen/Qwen3.5-0.8B; input=fixed original GSM8K rows; see immutable input identity digest; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-gdpo-trainer"></a>

## GDPO training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gdpo_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-dppo-trainer"></a>

## DPPO training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/dppo_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/dppo_trainer/run_qwen3_30b_a3b_megatron.sh; NVIDIA CUDA; actual device pointers and memory type2 checked (physical identifiers withheld) | Verified | [Jittor — official example task16 job168814](#execution-official-example-task16-job168814) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; source-bound historical CUDA receipts and whole-flow zero fallback reviewed.; L3

Candidate command: `python -m verl.trainer.main_ppo model_engine=dp algorithm.norm_adv_by_std_in_grpo=false actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm actor_rollout_ref.actor.clip_ratio_c=10000.0 actor_rollout_ref.actor.policy_loss.loss_mode=dppo_tv algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false actor_rollout_ref.actor.entropy_coeff=0 actor_rollout_ref.actor.clip_ratio_low=0.15 actor_rollout_ref.actor.clip_ratio_high=0.15 actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.kl_loss_type=low_var_kl critic.enable=false "data.train_files=${TRAIN_PARQUET}" "data.val_files=${VALIDATION_PARQUET}" data.train_batch_size=2 data.shuffle=false data.seed=42 data.dataloader_num_workers=0 data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=false data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false "actor_rollout_ref.model.path=${MODEL}" actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.ref.fsdp_config.param_offload=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.offload_policy=false actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.do_sample=true actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive reward.num_workers=1 reward.reward_model.enable=false reward.reward_model.rollout.name=hf_async trainer.device=cuda trainer.use_v1=true trainer.v1.trainer_mode=sync trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.total_epochs=5 trainer.total_training_steps=5 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=1 'trainer.logger=[console]' trainer.project_name=official_dppo_tv_cuda_entry trainer.experiment_name=dppo-tv-168814 "trainer.default_local_dir=${CASE_ROOT}/checkpoints" trainer.resume_mode=disable transfer_queue.enable=true transfer_queue.backend.SimpleStorage.num_data_storage_units=1 "+ray_kwargs.ray_init.address=${RAY_ADDRESS}" "ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ROOT}/worker-python" "trainer.rollout_data_dir=${CASE_ROOT}/original-rollouts" "++ray_kwargs.ray_init.runtime_env.env_vars.CCACHE_CONFIGPATH=\"${CASE_ROOT}/ccache.conf\"" "++ray_kwargs.ray_init.runtime_env.env_vars.CCACHE_DIR=\"${CASE_ROOT}/ccache\"" "++ray_kwargs.ray_init.runtime_env.env_vars.CUDA_HOME=\"${CASE_ROOT}/toolchain\"" "++ray_kwargs.ray_init.runtime_env.env_vars.CUDA_PATH=\"${CASE_ROOT}/toolchain\"" '++ray_kwargs.ray_init.runtime_env.env_vars.DISABLE_MULTIPROCESSING="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.GRPO_ALLOCATION_JSON=\"${CASE_ROOT}/allocation.json\"" "++ray_kwargs.ray_init.runtime_env.env_vars.GRPO_OBSERVER_ROOT=\"${CASE_ROOT}/observer\"" '++ray_kwargs.ray_init.runtime_env.env_vars.HF_HUB_OFFLINE="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_DIST_RENDEZVOUS_DIR=\"${CASE_ROOT}/nccl-rendezvous\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_FSDP2_FLAT="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_DISTRIBUTED_AUTO_INIT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_KEEP_HOME="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_PROJECT_ROOT=\"${CASE_ROOT}/case-dppo-tv-five-public-epochs-cuda2-v4\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_SHIM="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_SKIP_EXT_BUILD="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TRANSFORMERS_MATERIALIZED_INIT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_FSDP2_RESIDENT_REFERENCE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_EVIDENCE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_ROLLOUT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_USE_CACHE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_AUTO_FLUSH_OPS="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BACKEND="cuda"' "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_CC_PATH=\"${CASE_ROOT}/g++\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_GDB_PATH=""' "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_NCCL_INCLUDE_PATH=\"${CASE_ROOT}/include\"" "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_NCCL_LIB_PATH=\"${CASE_ROOT}/lib\"" "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_NVCC_PATH=\"${CASE_ROOT}/nvcc\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_CUTT="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_MKL="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_MPI="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_NCCL="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_CUDA_KERNEL_MATH="strict"' "++ray_kwargs.ray_init.runtime_env.env_vars.JT_GLOO_ROOT=\"${CASE_ROOT}/install-gloo-8d8f8645\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_MPI="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_RENDEZVOUS_TIMEOUT_S="1800"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_USE_CUDA="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_USE_PARALLEL_OP_COMPILER="0"' "++ray_kwargs.ray_init.runtime_env.env_vars.LD_LIBRARY_PATH=\"${CASE_ROOT}/lib:\"" '++ray_kwargs.ray_init.runtime_env.env_vars.MKL_NUM_THREADS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_DEBUG="INFO"' '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_P2P_DISABLE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SHM_DISABLE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.OPENBLAS_NUM_THREADS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.RLHF_OBSERVER_ROOT=\"${CASE_ROOT}/observer\"" '++ray_kwargs.ray_init.runtime_env.env_vars.RLHF_PUBLIC_GRAD_NORM_DTYPE="float32"' '++ray_kwargs.ray_init.runtime_env.env_vars.RLHF_PUBLIC_INITIAL_SCALE="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.RL_COMPLETION_EVIDENCE=\"${CASE_ROOT}/process-evidence\"" '++ray_kwargs.ray_init.runtime_env.env_vars.TRANSFORMERS_OFFLINE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_CORRECT_JAGGED_POSITIONS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_DEVICE="cuda"' '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_PLATFORM="nvidia"' '++ray_kwargs.ray_init.runtime_env.env_vars.backend_fallback="error"'`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701; input=model_manifest: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701; data_files: {'train': {'sha256': '3deb2266e59bae3c5453af1725268f9283d07ce3640b7061f29106c90bfa215f', 'bytes': 7580}, 'test': {'sha256': '7eeb14f21f34e0290aef3c8d161c3c204eb8c04285e735ea3e3f366bdf2b305c', 'bytes': 8335}}; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-cispo-trainer"></a>

## CISPO training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/cispo_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/cispo_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Verified | [Jittor — official example task17 job161840](#execution-official-example-task17-job161840) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; historical immutable receipts retained.; L3

Candidate command: `python -m verl.trainer.main_ppo actor_rollout_ref.actor.policy_loss.loss_mode=cispo actor_rollout_ref.actor.clip_ratio_low=10.0 actor_rollout_ref.actor.clip_ratio_high=0.2 actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.kl_loss_coef=0.001 algorithm.adv_estimator=grpo algorithm.norm_adv_by_std_in_grpo=true algorithm.use_kl_in_reward=false critic.enable=false 'data.train_files=${TRAIN_PARQUET}' 'data.val_files=${VALIDATION_PARQUET}' data.train_batch_size=2 data.shuffle=false data.seed=42 data.dataloader_num_workers=0 data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=false data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false actor_rollout_ref.model.path=${MODEL} actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.use_kl_loss=true actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.ref.fsdp_config.param_offload=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.offload_policy=false actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.do_sample=true actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive reward.num_workers=1 reward.reward_model.enable=false trainer.device=cuda trainer.use_v1=true trainer.v1.trainer_mode=sync trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.total_epochs=3 trainer.total_training_steps=3 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=1 'trainer.logger=[console]' trainer.resume_mode=disable transfer_queue.enable=true transfer_queue.backend.SimpleStorage.num_data_storage_units=1 +ray_kwargs.ray_init.address=${RAY_ADDRESS} 'ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ASSET}' 'trainer.rollout_data_dir=${CASE_ASSET}'`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=Qwen/Qwen3.5-0.8B; input=fixed original GSM8K rows; see immutable input identity digest; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-gmpo-trainer"></a>

## GMPO training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gmpo_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/gmpo_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Verified | [Jittor — official example task18 job163020](#execution-official-example-task18-job163020) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; historical immutable receipts retained.; L3

Candidate command: `python -m verl.trainer.main_ppo actor_rollout_ref.actor.policy_loss.loss_mode=geo_mean algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false actor_rollout_ref.actor.entropy_coeff=0 actor_rollout_ref.actor.clip_ratio_low=0.4 actor_rollout_ref.actor.clip_ratio_high=0.4 actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.kl_loss_type=low_var_kl critic.enable=false 'data.train_files=${TRAIN_PARQUET}' 'data.val_files=${VALIDATION_PARQUET}' data.train_batch_size=2 data.shuffle=false data.seed=42 data.dataloader_num_workers=0 data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=false data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false actor_rollout_ref.model.path=${MODEL} actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.use_kl_loss=true actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.ref.fsdp_config.param_offload=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.offload_policy=false actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.do_sample=true actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive reward.num_workers=1 reward.reward_model.enable=false trainer.device=cuda trainer.use_v1=true trainer.v1.trainer_mode=sync trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.total_epochs=4 trainer.total_training_steps=4 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=1 'trainer.logger=[console]' trainer.resume_mode=disable transfer_queue.enable=true transfer_queue.backend.SimpleStorage.num_data_storage_units=1 +ray_kwargs.ray_init.address=${RAY_ADDRESS} 'ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ASSET}' 'trainer.rollout_data_dir=${CASE_ASSET}'`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=Qwen/Qwen3.5-0.8B; input=fixed original GSM8K rows; see immutable input identity digest; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-gpg-trainer"></a>

## GPG training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gpg_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/gpg_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Verified | [Jittor — official example task19 job164520](#execution-official-example-task19-job164520) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; historical immutable receipts retained.; L3

Candidate command: `python -m verl.trainer.main_ppo actor_rollout_ref.actor.policy_loss.loss_mode=gpg algorithm.adv_estimator=gpg algorithm.use_kl_in_reward=false actor_rollout_ref.actor.entropy_coeff=0 critic.enable=false 'data.train_files=${TRAIN_PARQUET}' 'data.val_files=${VALIDATION_PARQUET}' data.train_batch_size=2 data.shuffle=false data.seed=42 data.dataloader_num_workers=0 data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=false data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false actor_rollout_ref.model.path=${MODEL} actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.ref.fsdp_config.param_offload=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.offload_policy=false actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.do_sample=true actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive reward.num_workers=1 reward.reward_model.enable=false trainer.device=cuda trainer.use_v1=true trainer.v1.trainer_mode=sync trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.total_epochs=5 trainer.total_training_steps=5 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=1 'trainer.logger=[console]' trainer.resume_mode=disable transfer_queue.enable=true transfer_queue.backend.SimpleStorage.num_data_storage_units=1 +ray_kwargs.ray_init.address=${RAY_ADDRESS} 'ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ASSET}' 'trainer.rollout_data_dir=${CASE_ASSET}'`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=Qwen/Qwen3.5-0.8B; input=fixed original GSM8K rows; see immutable input identity digest; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-sapo-trainer"></a>

## SAPO training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/sapo_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/sapo_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; actual device pointers and memory type2 checked (physical identifiers withheld) | Verified | [Jittor — official example task20 job164988](#execution-official-example-task20-job164988) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; source-bound historical CUDA receipts and whole-flow zero fallback reviewed.; L3

Candidate command: `python -m verl.trainer.main_ppo algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False "data.train_files=${TRAIN_PARQUET}" "data.val_files=${VALIDATION_PARQUET}" data.train_batch_size=256 data.max_prompt_length=2048 data.max_response_length=8192 data.filter_overlong_prompts=True data.truncation=error "actor_rollout_ref.model.path=${MODEL}" actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True actor_rollout_ref.actor.policy_loss.loss_mode=sapo +actor_rollout_ref.actor.policy_loss.tau_pos=1.0 +actor_rollout_ref.actor.policy_loss.tau_neg=1.05 actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.ppo_mini_batch_size=64 actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=20480 actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0 actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=2 actor_rollout_ref.rollout.gpu_memory_utilization=0.7 actor_rollout_ref.rollout.n=16 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=20480 actor_rollout_ref.ref.strategy=fsdp2 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=20480 actor_rollout_ref.ref.fsdp_config.param_offload=True trainer.balance_batch=True trainer.critic_warmup=0 'trainer.logger=["console","wandb"]' trainer.project_name=official_sapo_default_v1 trainer.experiment_name=sapo-164988 trainer.n_gpus_per_node=8 trainer.nnodes=1 trainer.val_before_train=False trainer.save_freq=100 trainer.test_freq=-1 trainer.total_epochs=10 ray_kwargs.ray_init.runtime_env.py_executable=null '~actor_rollout_ref.actor.policy_loss.tau_pos' '~actor_rollout_ref.actor.policy_loss.tau_neg' actor_rollout_ref.actor.tau_pos=1.0 actor_rollout_ref.actor.tau_neg=1.05 actor_rollout_ref.actor.policy_loss.loss_mode=sapo algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false actor_rollout_ref.actor.entropy_coeff=0 critic.enable=false "data.train_files=${TRAIN_PARQUET}" "data.val_files=${VALIDATION_PARQUET}" data.train_batch_size=2 data.shuffle=false data.seed=42 data.dataloader_num_workers=0 data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=false data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false "actor_rollout_ref.model.path=${MODEL}" actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.ref.fsdp_config.param_offload=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.offload_policy=false actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.do_sample=true actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive reward.num_workers=1 reward.reward_model.enable=false trainer.device=cuda trainer.use_v1=true trainer.v1.trainer_mode=sync trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.total_epochs=5 trainer.total_training_steps=5 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=1 'trainer.logger=[console]' trainer.project_name=official_sapo_cuda_entry trainer.experiment_name=sapo-164988 "trainer.default_local_dir=${CASE_ROOT}/checkpoints" trainer.resume_mode=disable transfer_queue.enable=true transfer_queue.backend.SimpleStorage.num_data_storage_units=1 "+ray_kwargs.ray_init.address=${RAY_ADDRESS}" "ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ROOT}/worker-python" "trainer.rollout_data_dir=${CASE_ROOT}/original-rollouts" "++ray_kwargs.ray_init.runtime_env.env_vars.CCACHE_CONFIGPATH=\"${CASE_ROOT}/ccache.conf\"" "++ray_kwargs.ray_init.runtime_env.env_vars.CCACHE_DIR=\"${CASE_ROOT}/ccache\"" "++ray_kwargs.ray_init.runtime_env.env_vars.CUDA_HOME=\"${CASE_ROOT}/toolchain\"" "++ray_kwargs.ray_init.runtime_env.env_vars.CUDA_PATH=\"${CASE_ROOT}/toolchain\"" '++ray_kwargs.ray_init.runtime_env.env_vars.DISABLE_MULTIPROCESSING="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.GRPO_ALLOCATION_JSON=\"${CASE_ROOT}/allocation.json\"" "++ray_kwargs.ray_init.runtime_env.env_vars.GRPO_OBSERVER_ROOT=\"${CASE_ROOT}/observer\"" '++ray_kwargs.ray_init.runtime_env.env_vars.HF_HUB_OFFLINE="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_DIST_RENDEZVOUS_DIR=\"${CASE_ROOT}/nccl-rendezvous\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_FSDP2_FLAT="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_DISTRIBUTED_AUTO_INIT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_KEEP_HOME="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_PROJECT_ROOT=\"${CASE_ROOT}/case-sapo-public-tau-literal-cuda2-v7\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_SHIM="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_SKIP_EXT_BUILD="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TRANSFORMERS_MATERIALIZED_INIT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_FSDP2_RESIDENT_REFERENCE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_EVIDENCE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_ROLLOUT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_USE_CACHE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_AUTO_FLUSH_OPS="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BACKEND="cuda"' "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_CC_PATH=\"${CASE_ROOT}/g++\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_GDB_PATH=""' "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_NCCL_INCLUDE_PATH=\"${CASE_ROOT}/include\"" "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_NCCL_LIB_PATH=\"${CASE_ROOT}/lib\"" "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_NVCC_PATH=\"${CASE_ROOT}/nvcc\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_CUTT="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_MKL="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_MPI="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_NCCL="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_CUDA_KERNEL_MATH="strict"' "++ray_kwargs.ray_init.runtime_env.env_vars.JT_GLOO_ROOT=\"${CASE_ROOT}/install-gloo-8d8f8645\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_MPI="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_RENDEZVOUS_TIMEOUT_S="1800"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_USE_CUDA="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_USE_PARALLEL_OP_COMPILER="0"' "++ray_kwargs.ray_init.runtime_env.env_vars.LD_LIBRARY_PATH=\"${CASE_ROOT}/lib:\"" '++ray_kwargs.ray_init.runtime_env.env_vars.MKL_NUM_THREADS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_DEBUG="INFO"' '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_P2P_DISABLE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SHM_DISABLE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.OPENBLAS_NUM_THREADS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.RLHF_OBSERVER_ROOT=\"${CASE_ROOT}/observer\"" '++ray_kwargs.ray_init.runtime_env.env_vars.RLHF_PUBLIC_GRAD_NORM_DTYPE="float32"' '++ray_kwargs.ray_init.runtime_env.env_vars.RLHF_PUBLIC_INITIAL_SCALE="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.RL_COMPLETION_EVIDENCE=\"${CASE_ROOT}/process-evidence\"" '++ray_kwargs.ray_init.runtime_env.env_vars.TRANSFORMERS_OFFLINE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_CORRECT_JAGGED_POSITIONS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_DEVICE="cuda"' '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_PLATFORM="nvidia"' '++ray_kwargs.ray_init.runtime_env.env_vars.backend_fallback="error"'`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701; input=model_manifest: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701; data_files: {'train': {'sha256': '3deb2266e59bae3c5453af1725268f9283d07ce3640b7061f29106c90bfa215f', 'bytes': 7580}, 'test': {'sha256': '7eeb14f21f34e0290aef3c8d161c3c204eb8c04285e735ea3e3f366bdf2b305c', 'bytes': 8335}}; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-rollout-correction"></a>

## Rollout policy correction

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/rollout_correction)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/rollout_correction/run_qwen2_5_7b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Verified | [Jittor — official example task21 job163015](#execution-official-example-task21-job163015) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; historical immutable receipts retained.; L3

Candidate command: `python -m verl.trainer.main_ppo actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode algorithm.adv_estimator=rloo algorithm.use_kl_in_reward=true actor_rollout_ref.actor.entropy_coeff=0 critic.enable=false 'data.train_files=${TRAIN_PARQUET}' 'data.val_files=${VALIDATION_PARQUET}' data.train_batch_size=2 data.shuffle=false data.seed=42 data.dataloader_num_workers=0 data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=false data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false actor_rollout_ref.model.path=${MODEL} actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.ref.fsdp_config.param_offload=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.offload_policy=false actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.do_sample=true actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive reward.num_workers=1 reward.reward_model.enable=false trainer.device=cuda trainer.use_v1=true trainer.v1.trainer_mode=sync trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.total_epochs=3 trainer.total_training_steps=3 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=1 'trainer.logger=[console]' trainer.resume_mode=disable transfer_queue.enable=true transfer_queue.backend.SimpleStorage.num_data_storage_units=1 +ray_kwargs.ray_init.address=${RAY_ADDRESS} 'ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ASSET}' ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is=sequence ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold=2.0 ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_batch_normalize=true ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs=null ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs_threshold=null ++actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=true ++actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type=reinforce algorithm.rollout_correction.rollout_is=sequence algorithm.rollout_correction.rollout_is_threshold=2.0 algorithm.rollout_correction.rollout_is_batch_normalize=true algorithm.rollout_correction.rollout_rs=null algorithm.rollout_correction.rollout_rs_threshold=null algorithm.rollout_correction.bypass_mode=true algorithm.rollout_correction.loss_type=reinforce 'trainer.rollout_data_dir=${CASE_ASSET}'`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=Qwen/Qwen3.5-0.8B; input=fixed original GSM8K rows; see immutable input identity digest; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-tuning-scaling"></a>

## Large-model training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/scaling)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-router-replay"></a>

## Expert router replay

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/router_replay)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-mtp-trainer"></a>

## MTP training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/mtp_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-prefix-grouper"></a>

## Prefix-grouped training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/prefix_grouper)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/prefix_grouper/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; actual device pointers and memory type2 checked (physical identifiers withheld) | Verified | [Jittor — official example task25 job168463](#execution-official-example-task25-job168463) | Representative configuration only; other source variants and hardware remain unverified. |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Completed selected original public workflow; source-bound historical CUDA receipts and whole-flow zero fallback reviewed.; L3

Candidate command: `python -m verl.trainer.main_ppo algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False "data.train_files=${TRAIN_PARQUET}" "data.val_files=${VALIDATION_PARQUET}" data.train_batch_size=1024 data.max_prompt_length=512 data.max_response_length=1024 data.filter_overlong_prompts=True data.truncation=error "actor_rollout_ref.model.path=${MODEL}" actor_rollout_ref.model.use_remove_padding=False actor_rollout_ref.model.enable_gradient_checkpointing=True actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.ppo_mini_batch_size=256 actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=12288 actor_rollout_ref.actor.use_prefix_grouper=True actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.entropy_coeff=0 actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=2 actor_rollout_ref.rollout.gpu_memory_utilization=0.6 actor_rollout_ref.rollout.n=5 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=12288 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=12288 actor_rollout_ref.ref.fsdp_config.param_offload=True trainer.balance_batch=True trainer.critic_warmup=0 'trainer.logger=["console","wandb"]' trainer.project_name=official_prefix_grouper_default_v1 trainer.experiment_name=prefix-168463 trainer.n_gpus_per_node=1 trainer.nnodes=1 trainer.save_freq=20 trainer.test_freq=5 trainer.total_epochs=15 ray_kwargs.ray_init.runtime_env.py_executable=null algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false actor_rollout_ref.actor.policy_loss.loss_mode=vanilla "data.train_files=${TRAIN_PARQUET}" "data.val_files=${VALIDATION_PARQUET}" data.train_batch_size=2 data.shuffle=false data.seed=42 data.dataloader_num_workers=0 data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=false data.truncation=error +data.apply_chat_template_kwargs.enable_thinking=false "actor_rollout_ref.model.path=${MODEL}" actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=sdpa actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.use_prefix_grouper=true actor_rollout_ref.actor.use_kl_loss=true actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.entropy_coeff=0.01 actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.param_offload=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.offload_policy=false actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.do_sample=true actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive reward.num_workers=1 reward.reward_model.enable=false critic.enable=false trainer.device=cuda trainer.use_v1=true trainer.v1.trainer_mode=sync trainer.balance_batch=true trainer.n_gpus_per_node=1 trainer.nnodes=1 trainer.total_epochs=3 trainer.total_training_steps=3 trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=-1 'trainer.logger=[console]' trainer.project_name=original_prefix_grouper_gsm8k trainer.experiment_name=prefix-grouper-168463 "trainer.default_local_dir=${CASE_ROOT}/checkpoints" trainer.resume_mode=disable transfer_queue.enable=true transfer_queue.backend.SimpleStorage.num_data_storage_units=1 "+ray_kwargs.ray_init.address=${RAY_ADDRESS}" "ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ROOT}/worker-python" "trainer.rollout_data_dir=${CASE_ROOT}/original-rollouts" "++ray_kwargs.ray_init.runtime_env.env_vars.CCACHE_CONFIGPATH=\"${CASE_ROOT}/ccache.conf\"" "++ray_kwargs.ray_init.runtime_env.env_vars.CCACHE_DIR=\"${CASE_ROOT}/ccache\"" "++ray_kwargs.ray_init.runtime_env.env_vars.CUDA_HOME=\"${CASE_ROOT}/toolchain\"" "++ray_kwargs.ray_init.runtime_env.env_vars.CUDA_PATH=\"${CASE_ROOT}/toolchain\"" '++ray_kwargs.ray_init.runtime_env.env_vars.DISABLE_MULTIPROCESSING="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.GRPO_ALLOCATION_JSON=\"${CASE_ROOT}/allocation.json\"" "++ray_kwargs.ray_init.runtime_env.env_vars.GRPO_OBSERVER_ROOT=\"${CASE_ROOT}/observer\"" '++ray_kwargs.ray_init.runtime_env.env_vars.HF_HUB_OFFLINE="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_DIST_RENDEZVOUS_DIR=\"${CASE_ROOT}/nccl-rendezvous\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_FSDP2_FLAT="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_DISTRIBUTED_AUTO_INIT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_KEEP_HOME="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_PROJECT_ROOT=\"${CASE_ROOT}/case-qwen3-06b-prefix-original-cuda1-v11\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_SHIM="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TORCH_SKIP_EXT_BUILD="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_TRANSFORMERS_MATERIALIZED_INIT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_FSDP2_RESIDENT_REFERENCE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_EVIDENCE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_ROLLOUT="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_HF_ASYNC_USE_CACHE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_PREFIX_GROUPER_CONSUMER="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.JITTOR_VERL_PREFIX_GROUPER_EVIDENCE_DIR=\"${CASE_ROOT}/prefix-layout-evidence\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_AUTO_FLUSH_OPS="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BACKEND="cuda"' "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_CC_PATH=\"${CASE_ROOT}/g++\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_GDB_PATH=""' "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_NCCL_INCLUDE_PATH=\"${CASE_ROOT}/include\"" "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_NCCL_LIB_PATH=\"${CASE_ROOT}/lib\"" "++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_NVCC_PATH=\"${CASE_ROOT}/nvcc\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_CUTT="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_MKL="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_MPI="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_BUILD_USE_NCCL="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_CUDA_KERNEL_MATH="strict"' "++ray_kwargs.ray_init.runtime_env.env_vars.JT_GLOO_ROOT=\"${CASE_ROOT}/install-gloo-8d8f8645\"" '++ray_kwargs.ray_init.runtime_env.env_vars.JT_MPI="0"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_RENDEZVOUS_TIMEOUT_S="1800"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_USE_CUDA="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.JT_USE_PARALLEL_OP_COMPILER="0"' "++ray_kwargs.ray_init.runtime_env.env_vars.LD_LIBRARY_PATH=\"${CASE_ROOT}/lib:\"" "++ray_kwargs.ray_init.runtime_env.env_vars.LD_PRELOAD=\"${CASE_ROOT}/libnvrtc.so.12\"" '++ray_kwargs.ray_init.runtime_env.env_vars.MKL_NUM_THREADS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_DEBUG="INFO"' '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_P2P_DISABLE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SHM_DISABLE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.OPENBLAS_NUM_THREADS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.RLHF_OBSERVER_ROOT=\"${CASE_ROOT}/observer\"" '++ray_kwargs.ray_init.runtime_env.env_vars.RLHF_PUBLIC_GRAD_NORM_DTYPE="float32"' '++ray_kwargs.ray_init.runtime_env.env_vars.RLHF_PUBLIC_INITIAL_SCALE="1"' "++ray_kwargs.ray_init.runtime_env.env_vars.RL_COMPLETION_EVIDENCE=\"${CASE_ROOT}/process-evidence\"" '++ray_kwargs.ray_init.runtime_env.env_vars.TRANSFORMERS_OFFLINE="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_CORRECT_JAGGED_POSITIONS="1"' '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_DEVICE="cuda"' '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_PLATFORM="nvidia"' '++ray_kwargs.ray_init.runtime_env.env_vars.backend_fallback="error"'`

Reference command: `Not a functional-training precision gate`

Model / input / dtype / tolerance: model=repo: Qwen/Qwen3-0.6B; revision: c1899de289a04d12100db370d81485cdf75e47ca; dtype: float16; manifest_sha256: be7ce16f6329cb4b6d109e3857b4e560de10e0fb5dd6456e44fee930ea6608ee; input=model_manifest: be7ce16f6329cb4b6d109e3857b4e560de10e0fb5dd6456e44fee930ea6608ee; data_files: {'train': {'sha256': '3deb2266e59bae3c5453af1725268f9283d07ce3640b7061f29106c90bfa215f', 'bytes': 7580}, 'test': {'sha256': '7eeb14f21f34e0290aef3c8d161c3c204eb8c04285e735ea3e3f366bdf2b305c', 'bytes': 8335}}; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-otb-trainer"></a>

## OTB training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/otb_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/otb_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Verified | [Jittor — official example task26 job173434](#execution-official-example-task26-job173434) | Other configurations and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Original optimal_token_baseline / V0 sum_pi_squared, Qwen3.5-0.8B FP16 FSDP2 two realCUDA ranks, two original prompts x four responses,512 tokens, original five-step entry; L4

Candidate command: `python -m verl.trainer.main_ppo algorithm.adv_estimator=optimal_token_baseline algorithm.use_kl_in_reward=false 'data.train_files=${TRAIN_PARQUET}' 'data.val_files=${VALIDATION_PARQUET}' data.train_batch_size=2 data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=false data.truncation=error 'actor_rollout_ref.model.path=${MODEL}' actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24576 actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.entropy_coeff=0 actor_rollout_ref.actor.calculate_sum_pi_squared=true actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.gpu_memory_utilization=0.75 actor_rollout_ref.rollout.n=4 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=24576 actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=24576 actor_rollout_ref.ref.fsdp_config.param_offload=false trainer.balance_batch=True trainer.critic_warmup=0 'trainer.logger=[console]' trainer.project_name=official_otb_cuda_entry trainer.experiment_name=qwen35-08b-otb-173434 trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.save_freq=1 trainer.test_freq=-1 trainer.total_epochs=5 'ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ASSET}' model_engine=dp actor_rollout_ref.actor.loss_agg_mode=token-mean actor_rollout_ref.actor.clip_ratio_c=3.0 reward.reward_manager.name=naive reward.reward_model.rollout.name=hf_async actor_rollout_ref.actor.policy_loss.loss_mode=vanilla actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.2 critic.enable=false data.shuffle=false data.seed=42 data.dataloader_num_workers=0 +data.apply_chat_template_kwargs.enable_thinking=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.offload_policy=false actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.do_sample=true actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive reward.num_workers=1 reward.reward_model.enable=false trainer.device=cuda trainer.use_v1=false trainer.total_training_steps=5 trainer.val_before_train=false 'trainer.default_local_dir=${CASE_ASSET}' trainer.resume_mode=disable transfer_queue.enable=false transfer_queue.backend.SimpleStorage.num_data_storage_units=1 '+ray_kwargs.ray_init.address=${RAY_ADDRESS}' 'trainer.rollout_data_dir=${CASE_ASSET}'`

Reference command: `Not selected: functional training acceptance`

Model / input / dtype / tolerance: model=Qwen/Qwen3.5-0.8B; input=Not recorded; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="examples-profile"></a>

## Training profiling

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/profile)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/profile/run_qwen2_5_7b_torch_profile.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Verified | [Jittor — official example task27 job168670](#execution-official-example-task27-job168670) | Other configurations and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configuration: Formal original dual-GPU512-token three-step workflow and its prior accepted A/B/E/G are retained; full Qwen3.5-0.8B FP16 floating1x8x1024 profiler-on/off five-phase case supplies C/D only, not PyTorch precision or a rerun of the formal training. No untested model/device scopes added.; L4

Candidate command: `python -m verl.trainer.main_ppo algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false 'data.train_files=${TRAIN_PARQUET}' 'data.val_files=${VALIDATION_PARQUET}' data.train_batch_size=2 data.max_prompt_length=512 data.max_response_length=512 data.filter_overlong_prompts=false data.truncation=error 'actor_rollout_ref.model.path=${MODEL}' actor_rollout_ref.model.use_remove_padding=false actor_rollout_ref.model.enable_gradient_checkpointing=false actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.use_dynamic_bsz=false actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192 actor_rollout_ref.actor.use_kl_loss=true actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.entropy_coeff=0 actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false actor_rollout_ref.actor.profiler.enable=true 'actor_rollout_ref.actor.profiler.ranks=[0]' actor_rollout_ref.actor.profiler.all_ranks=false actor_rollout_ref.actor.profiler.tool_config.torch.discrete=false 'actor_rollout_ref.actor.profiler.tool_config.torch.contents=[cpu,cuda,memory]' actor_rollout_ref.actor.profiler.tool_config.torch.schedule.active=0 actor_rollout_ref.actor.profiler.tool_config.torch.schedule.skip_first=0 actor_rollout_ref.actor.profiler.tool_config.torch.schedule.wait=0 actor_rollout_ref.actor.profiler.tool_config.torch.schedule.warmup=0 actor_rollout_ref.actor.profiler.tool_config.torch.schedule.repeat=0 actor_rollout_ref.rollout.name=hf_async actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.gpu_memory_utilization=0.6 actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192 actor_rollout_ref.rollout.max_model_len=2048 actor_rollout_ref.rollout.profiler.enable=true 'actor_rollout_ref.rollout.profiler.ranks=[0]' actor_rollout_ref.rollout.profiler.all_ranks=false actor_rollout_ref.rollout.profiler.tool_config.torch.discrete=true 'actor_rollout_ref.rollout.profiler.tool_config.torch.contents=[cpu,cuda,memory]' actor_rollout_ref.rollout.profiler.tool_config.torch.profile_token_start=null actor_rollout_ref.rollout.profiler.tool_config.torch.profile_token_end=null actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=8192 actor_rollout_ref.ref.fsdp_config.param_offload=false trainer.balance_batch=True 'trainer.logger=[console]' trainer.project_name=official_profile_cuda_entry trainer.experiment_name=profile-168670 trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.save_freq=-1 trainer.test_freq=-1 trainer.total_epochs=3 global_profiler.tool=torch 'global_profiler.steps=[1,2,3]' 'global_profiler.save_path=${CASE_ASSET}' global_profiler.relocate_results=true global_profiler.finish_hook_cmd=null actor_rollout_ref.actor.policy_loss.loss_mode=vanilla critic.enable=false data.shuffle=false data.seed=42 data.dataloader_num_workers=0 +data.apply_chat_template_kwargs.enable_thinking=false actor_rollout_ref.model.use_fused_kernels=false +actor_rollout_ref.model.override_config.attn_implementation=eager actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.actor.fsdp_config.use_torch_compile=false actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.optim.optimizer_impl=grpo_optimizer_observer actor_rollout_ref.actor.optim.optimizer=ActorObservedAdamW ++actor_rollout_ref.actor.optim.override_optimizer_config.eps=0.0001 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=false actor_rollout_ref.ref.fsdp_config.optimizer_offload=false actor_rollout_ref.ref.fsdp_config.offload_policy=false actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:fp16,reduce_dtype:fp16,buffer_dtype:fp16}' actor_rollout_ref.ref.fsdp_config.use_torch_compile=false actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.dtype=float16 actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.data_parallel_size=1 actor_rollout_ref.rollout.pipeline_model_parallel_size=1 actor_rollout_ref.rollout.free_cache_engine=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.do_sample=true actor_rollout_ref.rollout.temperature=1 actor_rollout_ref.rollout.top_p=1 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.max_num_seqs=2 actor_rollout_ref.rollout.agent.num_workers=1 actor_rollout_ref.rollout.checkpoint_engine.backend=naive reward.num_workers=1 reward.reward_model.enable=false trainer.device=cuda trainer.use_v1=true trainer.v1.trainer_mode=sync trainer.total_training_steps=3 trainer.val_before_train=false 'trainer.default_local_dir=${CASE_ASSET}' trainer.resume_mode=disable transfer_queue.enable=true transfer_queue.backend.SimpleStorage.num_data_storage_units=1 '+ray_kwargs.ray_init.address=${RAY_ADDRESS}' 'ray_kwargs.ray_init.runtime_env.py_executable=${CASE_ASSET}' 'trainer.rollout_data_dir=${CASE_ASSET}'`

Reference command: `Archived same-Jittor profiler-off/on full-model noninterference case`

Model / input / dtype / tolerance: model=Qwen/Qwen3.5-0.8B; input=Not recorded; dtype=float16; atol=Not recorded; rtol=Not recorded


<a id="execution-results"></a>

## Execution summaries

Recorded Jittor official-test runs: 0; fully passed node/hardware combinations: 0.

[Test scope and reproducible commands](testing.en.md) · `python tools/run_host_tests.py`

Local host contracts: 826 passed, 10 skipped.

<a id="execution-official-example-task02-job159415"></a>

### Jittor — official example task02 job159415

Original CLI/example; no pytest lifecycle claim.

Source: `examples/grpo_trainer/run_qwen3_5_27b_fsdp.sh`; SHA256 `171e7ecf6e758f195bd927045c6bb7ef2aad1b36ca438e70eea10407a6e101b3`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld)

Historical runtime receipt: `9b725ff7410a2a0f3ff23a08fab10df4d53587099d926136643ae7da67c26108`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 3; 1: 3; finite gradients/parameters; Qwen3.5-0.8B FP16 two CUDA ranks, original verl three-step algorithm and full-flow zero fallback

Restore: Historical new-process functional restore, recorded separately from the current full-flow runtime. No common-runtime precision rerun claimed. SHA256 `1bb0595f6b24a5c54031b837f0b4fb184ea81bbde982edb6b3ed318cdd876eaa`

Immutable external proofs: `rl-completion/job159415-complete/proof.json` SHA256 `1e781151c4e6a16a1aab8586852d128edabcb356730d50ae3f3b28209158033f`; `historical-rl-reconciliation/grpo-two-card-functional-history.json` SHA256 `1bb0595f6b24a5c54031b837f0b4fb184ea81bbde982edb6b3ed318cdd876eaa`

<a id="execution-official-example-task03-job161480"></a>

### Jittor — official example task03 job161480

Original CLI/example; no pytest lifecycle claim.

Source: `examples/ppo_trainer/run_qwen3_8b_fsdp.sh`; SHA256 `47016542487a267f65b6670df9982b11b54446d8f6c4466b1da771b63eb980af`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld)

Historical runtime receipt: `93d884833250073d8fc1d4ebe3b667de85c9d25ccccd36a9d5cea8717d4cf048`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 3; 1: 3; finite gradients/parameters; Qwen3.5-0.8B FP16 two CUDA ranks, original PPO Actor/Critic three-step workflow and full-flow zero implicit fallback

Restore: Historical new-process functional restore, recorded separately from the current full-flow runtime. No common-runtime precision rerun claimed. SHA256 `7c3e9402e53f912c4c2688ef3d1be1293f95c3d51dd969e5b275d1a7acbecb05`

Immutable external proofs: `rl-completion/job161480-complete/proof.json` SHA256 `cd337689b997afafeb43d326f0bd53c951c251d513008a89793d9c46cb426a07`; `historical-rl-reconciliation/ppo-functional-resume-new-policy.json` SHA256 `7c3e9402e53f912c4c2688ef3d1be1293f95c3d51dd969e5b275d1a7acbecb05`

<a id="execution-official-example-task04-job159152"></a>

### Jittor — official example task04 job159152

Original CLI/example; no pytest lifecycle claim.

Source: `examples/sft/gsm8k/run_qwen2_5_0_5b_fsdp.sh`; SHA256 `e15c852539bfcfb6fc14cc0e07ccb8686ef6b05e5a1f61601d7f55537e2fb4b7`

Entry / return: `verl.trainer.sft_trainer`; 0

Device: cuda; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld)

Historical runtime receipt: `0cddfd04fc4be42f838e5af319d1d4449e4fc9bd49445c554103fe1fa77dd2fe`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 3; finite gradients/parameters; Historical three steps retained; supplementary one original training step plus original final validation and save, actual CUDA and terminal fallback only; no precision comparison

Retained historical three-step run plus one separate validation/save tail; not one unified rerun.

Immutable external proofs: `sft-autograd/job159152-G-tail-validation.json` SHA256 `75259f1e0f28b4a86a40c4e1bc34278faa0f63a4e1368a1d1a7f27ba024b2e35`

<a id="execution-official-example-task05-job159153"></a>

### Jittor — official example task05 job159153

Original CLI/example; no pytest lifecycle claim.

Source: `examples/sft/multiturn/run_qwen2_5_0_5b_fsdp.sh`; SHA256 `6eda5e2a1a1fcd21e7df0b42912ed4441f40f447a67cba29047a5e0a4bb03657`

Entry / return: `verl.trainer.sft_trainer`; 0

Device: cuda; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld)

Historical runtime receipt: `0cddfd04fc4be42f838e5af319d1d4449e4fc9bd49445c554103fe1fa77dd2fe`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 3; finite gradients/parameters; Historical three steps retained; supplementary one original training step plus original final validation and save, actual CUDA and terminal fallback only; no precision comparison

Retained historical three-step run plus one separate validation/save tail; not one unified rerun.

Immutable external proofs: `sft-autograd/job159153-G-tail-validation.json` SHA256 `581291d1d787f10f2737bda6ca4cb6f059a844604808fe5c7a57161f197d9a05`

<a id="execution-official-example-task07-job155011"></a>

### Jittor — official example task07 job155011

Original CLI/example; no pytest lifecycle claim.

Source: `examples/data_preprocess/gsm8k.py`; SHA256 `b67a4b58eb97a1a8c5f4157072296798668af13d2db0958b921cfff1f4938975`

Entry / return: `examples/data_preprocess/gsm8k.py`; 0

Device: cpu; CPU pure-data processing; no accelerator numerical claim

Historical runtime receipt: `23fadd30e31f4e112bfc8a23e653f49810349d3dc39f0bc25a3f9dd39244ecfb`

Selected model: pure data

Comparison: kind: independent-native-pytorch-pure-data; all_rows_fields_schema_equal: True; parquet_hash_equal: True; rows: 4; split_rows: [2, 2]; versions: {'datasets': '5.1.0', 'pyarrow': '26.0.0', 'numpy': '2.2.6', 'pandas': '3.0.6'}

Immutable external proofs: `gsm8k-pair155011-proof.json` SHA256 `65ad890989c94561357120a4ee88b4ba599e22c04c2cf8f427112fabe10ede86`; `gsm8k-pair155011-raw.json` SHA256 `26e995517b1a9f6988e0bde30ddb7149bee0dcdc91f708f53c8b3b7e14520680`

<a id="execution-official-example-task08-job161902"></a>

### Jittor — official example task08 job161902

Original CLI/example; no pytest lifecycle claim.

Source: `examples/generation/run_deepseek_llm_7b.sh`; SHA256 `45d460c609117d23dc9f36f8cceb12ddf5df270456afeff1f4bec7bc30975f23`

Entry / return: `verl.trainer.main_generation_server`; 0

Device: cuda; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld)

Historical runtime receipt: `fff9cceb84b614e476b36566a38a293b406052841641140f055ff298076ccfdf`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Comparison: kind: independent-native-pytorch-cuda; same_weights_inputs: True; all_tokens_equal: True; all_logits_equal: True; failed_elements: 0; nonfinite_elements: 0; max_absolute_error: 0; full_vocabulary_logit_elements: 7946240; tokens: 32; prompts: 2; tokens_each: 16; atol: 0.0001; rtol: 0.0001; proof_sha256: bfa46781ad936e9cb2a5e43fa052c17ed86927239bc07aee4d4ca4689b990540

Immutable external proofs: `generation-current-fp16-mean-flatdeps-job161902-v1/task8-completion-root-audit.json` SHA256 `55f31eae92228cb677f10643a6baaf5f4c2e847fe3c41c195054c9b6721c2882`; `generation-current-fp16-mean-flatdeps-job161902-v1/original-CUDA-FP16-generation-C-pass-proof-v1.json` SHA256 `bfa46781ad936e9cb2a5e43fa052c17ed86927239bc07aee4d4ca4689b990540`

<a id="execution-official-example-task11-job161478"></a>

### Jittor — official example task11 job161478

Original CLI/example; no pytest lifecycle claim.

Source: `examples/reinforce_plus_plus_trainer/run_qwen3_8b_fsdp.sh`; SHA256 `48755491970ef7235abb4e9f49316ed1c249e391bca20c507c30a791bb5c52c5`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld)

Historical runtime receipt: `9b725ff7410a2a0f3ff23a08fab10df4d53587099d926136643ae7da67c26108`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 3; 1: 3; finite gradients/parameters; Qwen3.5-0.8B FP16 two CUDA ranks, original REINFORCE++ three-step workflow and full-flow zero implicit fallback

Immutable external proofs: `rl-completion/job161478-complete/proof.json` SHA256 `ca271c0951568abfaf9543da37df660fccfb1a6adc91d987d972d568e30ab72a`

<a id="execution-official-example-task12-job159458"></a>

### Jittor — official example task12 job159458

Original CLI/example; no pytest lifecycle claim.

Source: `examples/rloo_trainer/run_qwen3_8b_fsdp.sh`; SHA256 `d38d7f72086d0dd0cca254f277e5767dd5b2e7a59d6d7c54a01c7abb18a5eab3`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld)

Historical runtime receipt: `9b725ff7410a2a0f3ff23a08fab10df4d53587099d926136643ae7da67c26108`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 3; 1: 3; finite gradients/parameters; Qwen3.5-0.8B FP16 two CUDA ranks, original verl three-step algorithm and full-flow zero fallback

Immutable external proofs: `rl-completion/job159458-complete/proof.json` SHA256 `b096070b394a8688e4b50903a33ff0264921fd6dc781ef9f1f676534c1d8544a`

<a id="execution-official-example-task14-job163799"></a>

### Jittor — official example task14 job163799

Original CLI/example; no pytest lifecycle claim.

Source: `examples/gspo_trainer/run_qwen3_8b_fsdp.sh`; SHA256 `2676611d024b458835a2bf906d89a5b4750190e6f8761cfd61d8e3a8fb70a2a5`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld)

Historical runtime receipt: `64e5c374df36183af8ec0155cd5cfe109beaa79f01bcd002c2a232e4600d6b1a`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 4; 1: 4; finite gradients/parameters; Qwen3.5-0.8B FP16 two CUDA ranks; unchanged original GSPO sequence objective/GRPO advantage/noKL; five public iterations and four consecutive actual parameter updates per rank (2-5), required minimum3

Immutable external proofs: `rl-completion/job163799-complete/proof.json` SHA256 `95a9f60e2634f3a129d8df8ac258ea4a936a8b13a1802da47ef0e94766dc6d52`

<a id="execution-official-example-task17-job161840"></a>

### Jittor — official example task17 job161840

Original CLI/example; no pytest lifecycle claim.

Source: `examples/cispo_trainer/run_qwen3_8b_fsdp.sh`; SHA256 `aa2c7d4f69bbe4ed47401fe52786c915a38a1fed0697761723be799ada1e7504`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld)

Historical runtime receipt: `51d93e1f4f199e64dcf288b9ce0d9cda8178e068bc02770c3aa15843c1e37cab`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 3; 1: 3; finite gradients/parameters; Selected representative original workflow

Immutable external proofs: `rl-completion/job161840-audit-snapshot-2109/checkpoint-proof.json` SHA256 `7c9d52c8105bf0f744e856b27c095f5d67954951b05f0f15acebcb50e82959ad`

<a id="execution-official-example-task18-job163020"></a>

### Jittor — official example task18 job163020

Original CLI/example; no pytest lifecycle claim.

Source: `examples/gmpo_trainer/run_qwen3_8b_fsdp.sh`; SHA256 `75a0b7f4806c8440ee6116c019306ec14ec8fff68681355861e137e4824afc71`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld)

Historical runtime receipt: `cc8ea8ad8340d7af7c4e99057816536fef86e8562bbc36a44c0af9086b8a814a`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 4; 1: 4; finite gradients/parameters; Qwen3.5-0.8B FP16 two CUDA ranks; original geo_mean/GRPO/selected KL; four public iterations, four effective updates per rank, required minimum three

Immutable external proofs: `rl-completion/job163020-complete/proof.json` SHA256 `cff2d3fbccfbcb6729bb8815ad1b4785011a52744645c1aa73df0a3efbfe244c`

<a id="execution-official-example-task19-job164520"></a>

### Jittor — official example task19 job164520

Original CLI/example; no pytest lifecycle claim.

Source: `examples/gpg_trainer/run_qwen3_8b_fsdp.sh`; SHA256 `a68d7af320735732b7c5220704aa88b0735b43245fac12dc7c24c8ecb00096bc`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld)

Historical runtime receipt: `64e5c374df36183af8ec0155cd5cfe109beaa79f01bcd002c2a232e4600d6b1a`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 5; 1: 5; finite gradients/parameters; Qwen3.5-0.8B FP16 two CUDA ranks; unchanged original GPG objective/GPG advantage/noKL; five public iterations, at least three consecutive actual parameter updates per rank

Immutable external proofs: `rl-completion/job164520-complete/proof.json` SHA256 `b827b34d7a255d6a9074451d4b9f1274346b59fca1f1bb10394e2a2429f759f0`

<a id="execution-official-example-task21-job163015"></a>

### Jittor — official example task21 job163015

Original CLI/example; no pytest lifecycle claim.

Source: `examples/rollout_correction/run_qwen2_5_7b_fsdp.sh`; SHA256 `e4dc870c57982aae26cc684f97eb71375e17cc679dd58873f1a0195da41cf348`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld)

Historical runtime receipt: `cc8ea8ad8340d7af7c4e99057816536fef86e8562bbc36a44c0af9086b8a814a`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 3; 1: 3; finite gradients/parameters; Qwen3.5-0.8B FP16 two CUDA ranks, original sequence-IS cap2/self-normalized bypass REINFORCE/RLOO, three effective updates per rank; RS disabled as in selected basic example

Immutable external proofs: `rl-completion/job163015-complete/proof.json` SHA256 `57d0862710e19e0eae9076f000f681591a769cedbdf1ef7e02505da329c0631c`

<a id="execution-official-example-task06-job167831"></a>

### Jittor — official example task06 job167831

Original CLI/example; no pytest lifecycle claim.

Source: `examples/tuning/lora/run_qwen3_8b_merge_fsdp.sh`; SHA256 `ffd10fdcfcd4cf7534653a62f71b8bd88954cc04b5444722ddb136fd40544d84`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; actual device pointers and memory type2 checked (physical identifiers withheld)

Historical runtime receipt: `0cf7e361fed54a62c16a1ce28176abf78382c553cd6b843d01ac64afe765f314`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 3; 1: 3; finite gradients/parameters; Qwen3.5-0.8B FP16 LoRA, two CUDA ranks; 472 trainable adapter gradients per rank and 473 frozen base parameters; three actual updates plus fresh restore3-&gt;4.

Restore: Same historical LoRA run, fresh process checkpoint3-&gt;4; base, adapter, optimizer, scheduler, scaler and RNG restored; all472 adapter parameters checkpoint-matched. SHA256 `5c68bdaae57dd100e71c23b283bf66216b04be6faf757d7e5026879923662938`

Immutable external proofs: `rl-completion/lora167831-whole-task-complete-v1/root-admitted.json` SHA256 `5c68bdaae57dd100e71c23b283bf66216b04be6faf757d7e5026879923662938`; `rl-completion/lora167831-three-step-E-pass-v1/source-template.json` SHA256 `c3c0aca5610591db0d65566653dceeb442988e8db5808086fa93d25546f17ed2`; `external-runtime/lora/receipt.json` SHA256 `0cf7e361fed54a62c16a1ce28176abf78382c553cd6b843d01ac64afe765f314`

<a id="execution-official-example-task09-job167823"></a>

### Jittor — official example task09 job167823

Original CLI/example; no pytest lifecycle claim.

Source: `examples/sft/vlm/run_qwen3_vl_2b_fsdp.sh`; SHA256 `f3544aef55927a1b841962647df6700c67dc18aaaadfd1e473c8b3e9ede2f0ac`

Entry / return: `verl.trainer.sft_trainer`; 0

Device: cuda; NVIDIA CUDA; actual device pointers and memory type2 checked (physical identifiers withheld)

Historical runtime receipt: `63ca87862bdfd3890ca1aeaf503ac7c130786676cbb74884a1cf2b3f4c48e08d`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 81b36f03127af6045d391380c5743f628b3653ae4048e7877dc5d9b1ae87c4f3

Effective updates by rank: 0: 3; finite gradients/parameters; Qwen3.5-0.8B conditional-generation visual SFT; all473 parameters/gradients finite each of three updates, including153 vision gradients; original validation and final save returned.

Immutable external proofs: `rl-completion/job167823-vlm-complete/root-completion-audit.json` SHA256 `08e80fad9632d77562317213ae5d1eccd18c8e990f00446c23c2850b222f5e3b`; `rl-completion/job167823-vlm-complete/case/source-template.json` SHA256 `3a8f57b384d86918840181ab46f1674af961ce969dc292a6200ccf3a937026b2`; `external-runtime/vlm/receipt.json` SHA256 `63ca87862bdfd3890ca1aeaf503ac7c130786676cbb74884a1cf2b3f4c48e08d`

<a id="execution-official-example-task13-job168047"></a>

### Jittor — official example task13 job168047

Original CLI/example; no pytest lifecycle claim.

Source: `examples/remax_trainer/run_qwen3_8b_fsdp.sh`; SHA256 `27ab5a41486f7c773f6ce5a430550eff1e4296b1e648bffcf0f2624c0e6c5e53`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; actual device pointers and memory type2 checked (physical identifiers withheld)

Historical runtime receipt: `5e3db425572c910630c7d6b842913816314a1ef4bdf6d91704d82d7406f66b65`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 3; 1: 3; finite gradients/parameters; Qwen3.5-0.8B FP16 REMAX, two CUDA ranks; unchanged sampled/greedy advantage paths, three effective updates per rank.

Immutable external proofs: `remax-20261109/job168047-root-complete-v1/proof.json` SHA256 `4efc8fa1ef43af15a5034cdef53f8d1f8e84b7a520380f31c01f8dfda8d9168f`; `remax-20261109/job168047-raw-evidence-v1/case/source-template.json` SHA256 `9b34170614e90a6e72a63a7ddede7aca61a435b96971b06a1d1845c3cb6d39ec`; `external-runtime/remax/receipt.json` SHA256 `5e3db425572c910630c7d6b842913816314a1ef4bdf6d91704d82d7406f66b65`

<a id="execution-official-example-task16-job168814"></a>

### Jittor — official example task16 job168814

Original CLI/example; no pytest lifecycle claim.

Source: `examples/dppo_trainer/run_qwen3_30b_a3b_megatron.sh`; SHA256 `42a82250d6d664006f394cfb22ba000ca2e922bb539135846095b2271737a0e5`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; actual device pointers and memory type2 checked (physical identifiers withheld)

Historical runtime receipt: `64e5c374df36183af8ec0155cd5cfe109beaa79f01bcd002c2a232e4600d6b1a`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 3; 1: 3; finite gradients/parameters; Qwen3.5-0.8B FP16 Binary-TV DPPO FSDP2, two CUDA ranks; five original rounds, effective consecutive updates2/3/4; initial zero update retained.

Immutable external proofs: `rl-completion/job168814-complete/root-admitted.json` SHA256 `85d8574f24a12233053a9af61089ffe1c7de1c9e2a3db4d4789bda4e5da8ec01`; `rl-completion/job168814-complete/case/source-template.json` SHA256 `0304f7f93d117785f05e690d366eeaff3f8fef88b1484ad6293824cc7316fc2d`; `rl-completion/job168814-complete/runtime/receipt.json` SHA256 `64e5c374df36183af8ec0155cd5cfe109beaa79f01bcd002c2a232e4600d6b1a`

<a id="execution-official-example-task20-job164988"></a>

### Jittor — official example task20 job164988

Original CLI/example; no pytest lifecycle claim.

Source: `examples/sapo_trainer/run_qwen3_8b_fsdp.sh`; SHA256 `5baf003cceca9b8fd9c5046b56bf5c97b6adf9906e1259888e8160778bf94d67`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; actual device pointers and memory type2 checked (physical identifiers withheld)

Historical runtime receipt: `64e5c374df36183af8ec0155cd5cfe109beaa79f01bcd002c2a232e4600d6b1a`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 5; 1: 5; finite gradients/parameters; Qwen3.5-0.8B FP16 SAPO, two CUDA ranks; five original effective updates per rank and final save/sync/fit returned.

Immutable external proofs: `rl-completion/job164988-complete/root-admitted.json` SHA256 `eac5338b6c162db86aaa7a0416c8b6e6391e11c6ec7ba0a2ba71203156e0a31d`; `rl-completion/job164988-complete/case/source-template.json` SHA256 `36f3a87f12481faba9a8f5c913189f56376d94c863f50b653c2298b2415e2eb5`; `rl-completion/job164988-complete/runtime/receipt.json` SHA256 `64e5c374df36183af8ec0155cd5cfe109beaa79f01bcd002c2a232e4600d6b1a`

<a id="execution-official-example-task25-job168463"></a>

### Jittor — official example task25 job168463

Original CLI/example; no pytest lifecycle claim.

Source: `examples/prefix_grouper/run_qwen3_8b_fsdp.sh`; SHA256 `dbc878402fcc2bf2de4a01fc7bbfcdc4a348c379680cd74c9110e0d5171da0c1`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; actual device pointers and memory type2 checked (physical identifiers withheld)

Historical runtime receipt: `c7735e63d75270f40536288b91894072d0559fa30de75f0d1bcff5bd034f124f`

Selected model: repo: Qwen/Qwen3-0.6B; revision: c1899de289a04d12100db370d81485cdf75e47ca; dtype: float16; manifest_sha256: be7ce16f6329cb4b6d109e3857b4e560de10e0fb5dd6456e44fee930ea6608ee

Effective updates by rank: 0: 3; finite gradients/parameters; Qwen3-0.6B FP16 SDPA/FSDP2 original PrefixGrouper, one CUDA rank; three effective updates and all310 parameters/gradients finite. Complete UID groups and original output order preserved.

Immutable external proofs: `prefix-grouper-20261108/job168463-formal-three-effective-updates-complete-v1/root-admitted.json` SHA256 `6138a1168f73f81c48b3c6b02dd3788369ecf5fb51c5b4c0e5a8a012f93edd05`; `prefix-grouper-20261108/job168463-formal-three-effective-updates-complete-v1/source/source-template.json` SHA256 `4b7f1270220051d813feedc4b6e0c3a3c3e5da91e81f2738add0eb8f29df26ab`; `external-runtime/prefix/receipt.json` SHA256 `c7735e63d75270f40536288b91894072d0559fa30de75f0d1bcff5bd034f124f`

<a id="execution-official-example-task10-job173706"></a>

### Jittor — official example task10 job173706

Original CLI/example; no pytest lifecycle claim.

Source: `examples/on_policy_distillation_trainer/run_qwen3_5_2b_fsdp.sh`; SHA256 `3d08ecf130f5bcc55f5beb37ac8cbc3fcfc0f181fafaf08a4c8e8626282b1c72`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld)

Historical runtime receipt: `f279b8254c00343b6f20805c72baf7d918bcd89dfddb570e59e225c71df8e8e0`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 3; 1: 3; finite gradients/parameters; Original on-policy distillation entry; Qwen3.5-0.8B FP16 student2CUDA+differentQwen3.5-2B frozen teacher1CUDA; 2prompts x2responses,512tokens,3globalsteps,originalK1/usePG=True/useTaskRewards=False

Frozen teacher: repo: Qwen/Qwen3.5-2B; revision: 15852e8c16360a2fea060d615a32b45270f8a8fc; GPU_count: 1; parameter_slots: 617; score_executions: 12; real CUDA scoring; no actor weight updates.

Immutable external proofs: `rl-completion/job173706-OPD-complete/root-admitted.json` SHA256 `9e1ac32657f68fa5c172628ee3515abe071a53be1de05568041bb7095bf57f47`; `rl-completion/job173706-OPD-complete/case/source-template.json` SHA256 `fad6c7f5a64ed53320d935408cff1d624a41be914564869e7095afe9e2259ddb`; `rl-completion/job173706-OPD-complete/runtime/payload-proof.json` SHA256 `e00b6430bad4595d67ad25770edb58b9c0b47a3c822add8535e2d88801710d57`; `external-case/OPD/train_driver.py` SHA256 `1ad0b7da9099c8bbc0142845bb7df7c5b0487f00f2c2744e764164432d203b92`; `external-case/OPD/opd-overrides.json` SHA256 `7a0351edfb7f2d3e5fe31f19f0ed8306c4ac7a8ac0e190d47829e7766af38ba0`

<a id="execution-official-example-task26-job173434"></a>

### Jittor — official example task26 job173434

Original CLI/example; no pytest lifecycle claim.

Source: `examples/otb_trainer/run_qwen3_8b_fsdp.sh`; SHA256 `034b8421179d80c11cd1470360d206095149d4c3381abd944d5ebd7884aea90a`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld)

Historical runtime receipt: `ef83bff60f362112f3152a918d2a17ff4bcc0bc32b2765da2e5bfb779fb82d9a`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Effective updates by rank: 0: 5; 1: 5; finite gradients/parameters; Original optimal_token_baseline / V0 sum_pi_squared, Qwen3.5-0.8B FP16 FSDP2 two realCUDA ranks, two original prompts x four responses,512 tokens, original five-step entry

Immutable external proofs: `rl-completion/job173434-OTB-complete/root-admitted.json` SHA256 `e3477a21bdccc9a39d3166b73fdbda8f0343e79f3e3f35fd0e6103f13027d7f0`; `rl-completion/job173434-OTB-complete/case/source-template.json` SHA256 `932d2a7673473705421a6a53f29ea413bd7a11bf267c1815402954d14e77c822`; `rl-completion/job173434-OTB-complete/runtime/payload-proof.json` SHA256 `bab34f85d07ed46cb00b234b9e8901e6fa6287fb8b0f5b4010970272fabe399c`

<a id="execution-official-example-task27-job168670"></a>

### Jittor — official example task27 job168670

Original CLI/example; no pytest lifecycle claim.

Source: `examples/profile/run_qwen2_5_7b_torch_profile.sh`; SHA256 `e555b361f8816e14cf0055e9fb08f76d3c7a2e9494b7518e249d5c34081e7724`

Entry / return: `verl.trainer.main_ppo`; 0

Device: cuda; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld)

Historical runtime receipt: `518192b4c8b3e77d8b8f0422e0ff8312220143ea31fe0195eac0941aba7f5e22`

Selected model: repo: Qwen/Qwen3.5-0.8B; revision: 2fc06364715b967f1860aea9cf38778875588b17; dtype: float16; manifest_sha256: 6a0555157f3baa6cc7f28ac967e21d05072c7c1845a076dd3d797ce1d327a701

Profiling steps by rank: 0: [1, 2, 3]; 1: [1, 2, 3]; changed parameter groups: 0: [0, 212, 212]; 1: [0, 206, 205]

The first step changed zero groups; this is not three effective training updates.

Profiler-off/on comparison: 12/12 output checks, 1284/1284 gradient checks; input gradients and all 473 parameter slots checked, including 153 unused None slots; same Jittor, not PyTorch precision comparison.

Recorded tolerances: atol: 0.0001; rtol_float16: 0.001; rtol_float32: 1.3e-06; maximum absolute difference: 0.0001220703125

Actor/rollout traces: 3/6; complete gzip streams, positive-duration GPU kernels and memory events; zero fallback.

Immutable external proofs: `task27-formal168670-20261109-v1/root-admitted.json` SHA256 `a5a491f9bf7dc2deb2ef6aa41a6d39ceaa8079ce85b9fb8e997f13585db4ec28`; `task27-formal168670-20261109-v1/case/source-template.json` SHA256 `83ed9ea47446aaf5f400d715dabe9db0e80d6012ed0d9cbecd7f259713a4a3d5`; `task27-complete-job174934-20261111-v1/root-admitted-complete.json` SHA256 `390549e5aa4fe6bfe513854099cd504c7d74dc1eead4b6009ba22e087900914f`; `task27-complete-job174934-20261111-v1/retained-formal-B-E-G.json` SHA256 `a5a491f9bf7dc2deb2ef6aa41a6d39ceaa8079ce85b9fb8e997f13585db4ec28`
