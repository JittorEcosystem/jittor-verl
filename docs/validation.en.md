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
| NVIDIA / CUDA | examples/grpo_trainer/run_qwen3_5_27b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Partially verified | [Jittor — official example task02 job159415](#execution-official-example-task02-job159415) | Representative configuration only; other source variants and hardware remain unverified. L4 speed was not strictly validated. |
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
| NVIDIA / CUDA | examples/ppo_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Partially verified | [Jittor — official example task03 job161480](#execution-official-example-task03-job161480) | Representative configuration only; other source variants and hardware remain unverified. L4 speed was not strictly validated. |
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
| NVIDIA / CUDA | examples/sft/gsm8k/run_qwen2_5_0_5b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Partially verified | [Jittor — official example task04 job159152](#execution-official-example-task04-job159152) | Representative configuration only; other source variants and hardware remain unverified. L4 speed was not strictly validated. |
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
| NVIDIA / CUDA | examples/sft/multiturn/run_qwen2_5_0_5b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Partially verified | [Jittor — official example task05 job159153](#execution-official-example-task05-job159153) | Representative configuration only; other source variants and hardware remain unverified. L4 speed was not strictly validated. |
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
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-data-preprocess"></a>

## Training data preparation

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | examples/data_preprocess/gsm8k.py; CPU pure-data processing; no accelerator numerical claim | Partially verified | [Jittor — official example task07 job155011](#execution-official-example-task07-job155011) | Pure-data processing: CUDA numerical execution is not applicable. Other datasets and variants remain unverified. |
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
| NVIDIA / CUDA | examples/generation/run_deepseek_llm_7b.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Partially verified | [Jittor — official example task08 job161902](#execution-official-example-task08-job161902) | Representative configuration only; other source variants and hardware remain unverified. L4 speed was not strictly validated. |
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
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-on-policy-distillation-trainer"></a>

## On-policy distillation

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-reinforce-plus-plus-trainer"></a>

## REINFORCE++ training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/reinforce_plus_plus_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/reinforce_plus_plus_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Partially verified | [Jittor — official example task11 job161478](#execution-official-example-task11-job161478) | Representative configuration only; other source variants and hardware remain unverified. L4 speed was not strictly validated. |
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
| NVIDIA / CUDA | examples/rloo_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Partially verified | [Jittor — official example task12 job159458](#execution-official-example-task12-job159458) | Representative configuration only; other source variants and hardware remain unverified. L4 speed was not strictly validated. |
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
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-gspo-trainer"></a>

## GSPO training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/gspo_trainer)

<a id="examples-ascend-extras-gspo-trainer"></a>

[Ascend configurations](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ascend_extras/gspo_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/gspo_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Partially verified | [Jittor — official example task14 job163799](#execution-official-example-task14-job163799) | Representative configuration only; other source variants and hardware remain unverified. L4 speed was not strictly validated. |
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
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-cispo-trainer"></a>

## CISPO training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/cispo_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/cispo_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Partially verified | [Jittor — official example task17 job161840](#execution-official-example-task17-job161840) | Representative configuration only; other source variants and hardware remain unverified. L4 speed was not strictly validated. |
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
| NVIDIA / CUDA | examples/gmpo_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Partially verified | [Jittor — official example task18 job163020](#execution-official-example-task18-job163020) | Representative configuration only; other source variants and hardware remain unverified. L4 speed was not strictly validated. |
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
| NVIDIA / CUDA | examples/gpg_trainer/run_qwen3_8b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Partially verified | [Jittor — official example task19 job164520](#execution-official-example-task19-job164520) | Representative configuration only; other source variants and hardware remain unverified. L4 speed was not strictly validated. |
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
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-rollout-correction"></a>

## Rollout policy correction

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/rollout_correction)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | examples/rollout_correction/run_qwen2_5_7b_fsdp.sh; NVIDIA CUDA; physical pointer, ordinal, memory type2 and UUID checked (identifiers withheld) | Partially verified | [Jittor — official example task21 job163015](#execution-official-example-task21-job163015) | Representative configuration only; other source variants and hardware remain unverified. L4 speed was not strictly validated. |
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
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-otb-trainer"></a>

## OTB training

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/otb_trainer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-profile"></a>

## Training profiling

[Official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/profile)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="execution-results"></a>

## Execution summaries

Recorded Jittor official-test runs: 0; fully passed node/hardware combinations: 0.

[Test scope and reproducible commands](testing.en.md) · `python tools/run_host_tests.py`

Local host contracts: 449 passed, 9 skipped.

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

L4 speed was not strictly validated.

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

L4 speed was not strictly validated.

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

L4 speed was not strictly validated.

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

L4 speed was not strictly validated.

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

L4 speed was not strictly validated.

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

L4 speed was not strictly validated.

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

L4 speed was not strictly validated.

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

L4 speed was not strictly validated.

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

L4 speed was not strictly validated.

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

L4 speed was not strictly validated.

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

L4 speed was not strictly validated.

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

L4 speed was not strictly validated.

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

L4 speed was not strictly validated.
