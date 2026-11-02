"""Discover user-facing capabilities from pinned upstream inputs, never support claims.

``discover(catalog, paths)`` is pure: it reads no environment, imports no tensor
library and assigns no acceptance status. Sources are exact upstream file paths.
Algorithm primitives, complete workflow entry points and optional documented
features are intentionally different groups. A source entry is not proof that
its dependencies, numerical behavior or hardware combinations work with Jittor.
"""
import ast
import re


GROUP_TITLES = {
    'training-workflows': {'zh': '训练流程与任务入口', 'en': 'Training workflows and task entry points'},
    'advantage-estimators': {'zh': '优势估计算子', 'en': 'Advantage estimation primitives'},
    'policy-losses': {'zh': '策略损失算子', 'en': 'Policy loss primitives'},
    'training-engines': {'zh': '训练引擎', 'en': 'Training engines'},
    'rollout-engines': {'zh': '采样与生成后端', 'en': 'Rollout and generation engines'},
    'agentic-and-multimodal': {'zh': 'Agent 与多模态', 'en': 'Agents and multimodality'},
    'rewards': {'zh': '奖励计算与服务', 'en': 'Reward computation and services'},
    'parallelism-and-scheduling': {'zh': '并行策略与调度', 'en': 'Parallelism and scheduling'},
    'memory-and-precision': {'zh': '显存优化与精度', 'en': 'Memory optimization and precision'},
    'checkpoint-and-export': {'zh': '断点、权重同步与导出', 'en': 'Checkpoints, weight synchronization and export'},
    'data-and-models': {'zh': '数据与模型接入', 'en': 'Data and model integration'},
    'deployment-and-observability': {'zh': '部署与可观测性', 'en': 'Deployment and observability'},
    'optional-documented-features': {'zh': '官方文档中的可选功能与扩展', 'en': 'Optional features and extensions documented upstream'},
}


def _slug(value):
    return re.sub(r'[^a-z0-9]+', '-', value.lower()).strip('-')


def discover(catalog, paths):
    """Return stable id/group/bilingual-description/source records.

    Registrations, training engines, rollout engines and example trainer
    directories are enumerated, so newly discovered entries cannot silently
    disappear behind a fixed hand-maintained list. Documented optional features
    use explicit title mappings with a readable fallback for future documents.
    """
    paths = set(paths)
    records = {}

    def add(identifier, group, zh, en, *sources):
        available = sorted({source for source in sources if source in paths})
        if not available:
            return
        if identifier in records:
            raise ValueError('Duplicate capability id: ' + identifier)
        category = ('algorithm_registration' if group in ('advantage-estimators', 'policy-losses')
                    else 'optional_guidance' if group == 'optional-documented-features' or all(source.startswith('docs/') for source in available)
                    else 'official_example' if identifier.startswith('workflow-example-')
                    else 'test_contract' if all(source.startswith('tests/') for source in available)
                    else 'source_entry')
        records[identifier] = dict(id=identifier, group=group, category=category,
                                   description_zh=zh, description_en=en,
                                   sources=available)

    # Registry entries represent algorithm calculations, not complete training.
    for entry in catalog.get('algorithm_registrations', []):
        call = ast.parse(entry['registration'], mode='eval').body
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or len(call.args) != 1:
            raise ValueError('Unrecognized algorithm registration: ' + entry['registration'])
        argument = call.args[0]
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
            name = argument.value
        elif isinstance(argument, ast.Attribute):
            name = argument.attr.lower()
        else:
            raise ValueError('Unrecognized registry key: ' + entry['registration'])
        if call.func.id == 'register_adv_est':
            group, prefix, zh, en = 'advantage-estimators', 'advantage-', '优势估计', 'advantage estimation'
        elif call.func.id == 'register_policy_loss':
            group, prefix, zh, en = 'policy-losses', 'policy-loss-', '策略损失', 'policy loss'
        else:
            raise ValueError('Unexpected registry: ' + call.func.id)
        add(prefix + _slug(name), group, name.upper() + ' ' + zh,
            name.upper() + ' ' + en, 'verl/trainer/ppo/core_algos.py')

    add('workflow-sft', 'training-workflows', '监督微调 SFT（含多轮数据）',
        'Supervised fine-tuning, including multi-turn data', 'verl/trainer/sft_trainer.py',
        'verl/trainer/sft_trainer_ray.py', 'verl/trainer/config/sft_trainer_engine.yaml')
    add('workflow-ppo-driver', 'training-workflows', 'PPO/GRPO 训练主流程与 actor/critic/reference 协作',
        'PPO/GRPO driver and actor/critic/reference orchestration', 'verl/trainer/main_ppo.py',
        'verl/trainer/ppo/ray_trainer.py', 'docs/examples/ppo_code_architecture.rst')
    for folder in sorted({p.split('/')[1] for p in paths
                          if p.startswith('examples/') and len(p.split('/')) > 2
                          and p.split('/')[1].endswith('_trainer')}):
        name = folder.removesuffix('_trainer')
        candidates = sorted(p for p in paths if p.startswith('examples/' + folder + '/')
                            and p.endswith(('.md', '.sh', '.py', '.yaml')))
        readme = 'examples/' + folder + '/README.md'
        source = readme if readme in paths else (candidates[0] if candidates else '')
        display = {'on_policy_distillation': 'On-policy distillation',
                   'reinforce_plus_plus': 'REINFORCE++'}.get(name, name.upper())
        add('workflow-example-' + _slug(name), 'training-workflows',
            display + ' 官方训练示例入口', display + ' official training example entry point', source)
    add('workflow-fully-async', 'training-workflows', '完全异步训练与 rollout 分离（实验入口）',
        'Fully asynchronous training/rollout separation (experimental entry point)',
        'verl/experimental/fully_async_policy/fully_async_main.py',
        'verl/experimental/fully_async_policy/fully_async_trainer.py')
    add('workflow-one-step-off', 'training-workflows', 'One-step-off 异步流水线（实验入口）',
        'One-step-off asynchronous pipeline (experimental entry point)',
        'verl/experimental/one_step_off_policy/main_ppo.py')
    add('workflow-evaluation', 'training-workflows', '独立模型评估入口',
        'Standalone model evaluation entry point', 'verl/trainer/main_eval.py',
        'verl/trainer/config/evaluation.yaml')

    engine_names = {'fsdp':'FSDP / FSDP2', 'megatron':'Megatron', 'automodel':'AutoModel',
                    'torchtitan':'TorchTitan', 'veomni':'VeOmni', 'mindspeed':'MindSpeed'}
    engine_dirs = sorted({p.split('/')[3] for p in paths
                          if p.startswith('verl/workers/engine/') and len(p.split('/')) == 5
                          and p.endswith('.py')})
    for name in engine_dirs:
        candidates = sorted(p for p in paths if p.startswith('verl/workers/engine/' + name + '/')
                            and p.endswith('.py') and not p.endswith('/__init__.py'))
        canonical = 'verl/workers/engine/' + name + '/transformer_impl.py'
        init = 'verl/workers/engine/' + name + '/__init__.py'
        source = canonical if canonical in paths else (candidates[0] if candidates else init)
        title = engine_names.get(name, name)
        add('training-engine-' + _slug(name), 'training-engines', title + ' 训练引擎接入候选',
            title + ' training engine integration candidate', source, 'verl/trainer/config/engine/' + name + '.yaml')
    add('training-engine-fsdp-turbo', 'training-engines', 'FSDP Turbo 训练引擎接入',
        'FSDP Turbo training engine integration', 'verl/workers/engine/fsdp/fsdp_turbo_impl.py')
    rollout_names = {'vllm':'vLLM', 'sglang':'SGLang', 'trtllm':'TensorRT-LLM', 'naive':'Naive'}
    rollout_dirs = sorted({p.split('/')[3] for p in paths if p.startswith('verl/workers/rollout/')
                           and len(p.split('/')) == 5 and p.endswith('.py')})
    for folder in rollout_dirs:
        name = folder.removesuffix('_rollout')
        candidates = sorted(p for p in paths if p.startswith('verl/workers/rollout/' + folder + '/')
                            and p.endswith('.py') and not p.endswith('/__init__.py'))
        canonical = 'verl/workers/rollout/' + folder + '/' + name + '_rollout.py'
        source = canonical if canonical in paths else (candidates[0] if candidates else 'verl/workers/rollout/' + folder + '/__init__.py')
        title = rollout_names.get(name, name)
        add('rollout-engine-' + _slug(name), 'rollout-engines', title + ' 采样/生成后端',
            title + ' rollout/generation backend', source)
    add('rollout-engine-hf', 'rollout-engines', 'Hugging Face 采样/生成后端',
        'Hugging Face rollout/generation backend', 'verl/workers/rollout/hf_rollout.py')
    for name in ('vllm','sglang'):
        add('rollout-pd-' + name, 'rollout-engines', rollout_names[name] + ' prefill/decode 分离入口',
            rollout_names[name] + ' prefill/decode disaggregation entry point',
            'verl/workers/rollout/' + name + '_rollout/' + name + '_pd_replica.py')

    # Explicit capabilities complement backend and workflow enumeration.
    capabilities = [
        ('agent-single-turn','agentic-and-multimodal','单轮 Agent rollout','Single-turn agent rollout',
         ['verl/experimental/agent_loop/single_turn_agent_loop.py']),
        ('agent-tool-loop','agentic-and-multimodal','多轮 Agent 工具调用与解析','Multi-turn agent tool calling and parsing',
         ['verl/experimental/agent_loop/tool_agent_loop.py','verl/experimental/agent_loop/tool_parser.py']),
        ('agent-custom-tool','agentic-and-multimodal','自定义工具注册与函数工具','Custom tool registration and function tools',
         ['verl/tools/tool_registry.py','verl/tools/function_tool.py']),
        ('multimodal-data','agentic-and-multimodal','视觉多模态数据与位置编码','Vision multimodal data and position handling',
         ['verl/utils/dataset/vision_utils.py','tests/experimental/agent_loop/test_multi_modal.py','tests/experimental/agent_loop/test_multimodal_position_ids_on_cpu.py']),
        ('audio-input-contract','agentic-and-multimodal','音频输入/服务契约（由官方测试发现）','Audio input/server contracts discovered from official tests',
         ['tests/utils/test_audio_input_support_on_cpu.py','tests/experimental/agent_loop/test_audio_server_contract_on_cpu.py']),
        ('reward-custom-function','rewards','自定义奖励函数接口','Custom reward-function interface',
         ['verl/trainer/ppo/reward.py','docs/preparation/reward_function.rst']),
        ('reward-model','rewards','判别式/生成式奖励模型入口','Discriminative/generative reward model entry points',
         ['verl/experimental/reward_loop/reward_model.py','tests/experimental/reward_loop/test_reward_model_disrm.py','tests/experimental/reward_loop/test_reward_model_genrm.py']),
        ('reward-service','rewards','远程奖励服务与限流','Remote reward services and rate limiting',
         ['verl/experimental/reward_loop/reward_manager/remote.py','verl/experimental/reward_loop/reward_manager/limited.py']),
        ('reward-math','rewards','数学题规则奖励','Rule-based mathematical rewards',
         ['verl/utils/reward_score/gsm8k.py','verl/utils/reward_score/math_verify.py','verl/utils/reward_score/geo3k.py']),
        ('reward-code','rewards','代码执行与沙箱奖励','Code execution and sandbox rewards',
         ['verl/utils/reward_score/prime_code/testing_util.py','verl/utils/reward_score/sandbox_fusion/utils.py']),
        ('parallel-megatron','parallelism-and-scheduling','张量/流水线/专家/上下文并行配置','Tensor/pipeline/expert/context parallel configuration',
         ['verl/trainer/config/engine/megatron.yaml']),
        ('parallel-ulysses','parallelism-and-scheduling','Ulysses 序列并行','Ulysses sequence parallelism',
         ['verl/utils/ulysses.py','tests/models/test_transformers_ulysses.py']),
        ('parallel-ray','parallelism-and-scheduling','Ray worker 分组与分布式调度','Ray worker groups and distributed scheduling',
         ['verl/single_controller/ray/base.py','docs/single_controller.rst']),
        ('memory-offload','memory-and-precision','模型参数/优化器状态卸载配置','Parameter/optimizer offload configuration',
         ['verl/trainer/config/engine/fsdp.yaml','verl/trainer/config/engine/megatron.yaml']),
        ('memory-recompute-packing','memory-and-precision','梯度检查点与去 padding 配置','Gradient checkpointing and padding removal configuration',
         ['verl/trainer/config/model/hf_model.yaml']),
        ('dynamic-batching','memory-and-precision','按 token 预算动态批处理','Token-budget dynamic batching',
         ['verl/trainer/config/actor/actor.yaml','verl/trainer/config/rollout/rollout.yaml']),
        ('mixed-precision','memory-and-precision','BF16/FP16 混合精度配置','BF16/FP16 mixed-precision configuration',
         ['verl/trainer/config/engine/fsdp.yaml','verl/trainer/config/engine/automodel.yaml']),
        ('checkpoint-save-resume','checkpoint-and-export','训练 checkpoint 保存/恢复','Training checkpoint save and restore',
         ['verl/utils/checkpoint/checkpoint_manager.py','verl/utils/checkpoint/fsdp_checkpoint_manager.py','verl/utils/checkpoint/megatron_checkpoint_manager.py']),
        ('model-export','checkpoint-and-export','FSDP/Megatron 权重合并与导出','FSDP/Megatron weight merging and export',
         ['verl/model_merger/__main__.py','verl/model_merger/fsdp_model_merger.py','verl/model_merger/megatron_model_merger.py']),
        ('data-protocol','data-and-models','DataProto 与 TensorDict 批次交换','DataProto and TensorDict batch interchange',
         ['verl/protocol.py','tests/test_protocol_on_cpu.py']),
        ('data-rl-sft','data-and-models','RL/SFT 数据预处理与数据集','RL/SFT preprocessing and datasets',
         ['verl/utils/dataset/rl_dataset.py','verl/utils/dataset/multiturn_sft_dataset.py','docs/preparation/prepare_data.rst']),
        ('model-integration','data-and-models','LLM/VLM 模型注册与 HF 权重接入','LLM/VLM registration and Hugging Face weight integration',
         ['verl/models/registry.py','verl/models/weight_loader_registry.py','verl/trainer/config/model/hf_model.yaml']),
        ('generation-server','deployment-and-observability','独立生成服务入口','Standalone generation server entry point',
         ['verl/trainer/main_generation_server.py']),
        ('profiling-guidance','deployment-and-observability','训练/rollout 性能剖析指南（可选）','Optional training/rollout profiling guidance',
         ['docs/perf/verl_profiler_system.md','docs/perf/torch_profiling.md','docs/perf/nsight_profiling.md']),
        ('deployment-containers','deployment-and-observability','官方 CUDA 容器部署示例','Official CUDA container deployment examples',
         ['docker/Dockerfile.stable.vllm','docker/Dockerfile.stable.sglang','docker/Dockerfile.stable.trtllm']),
        ('deployment-ascend','deployment-and-observability','官方 Ascend 部署/平台指南（可选）','Official optional Ascend deployment/platform guidance',
         ['docs/ascend_tutorial/zh/get_start/quick_start.rst','docs/ascend_tutorial/zh/feature_support/ascend_backend_features.md']),
        ('deployment-rocm','deployment-and-observability','官方 AMD/ROCm 部署指南（可选）','Official optional AMD/ROCm deployment guidance',
         ['docs/amd_tutorial/amd_quick_start.rst','docs/amd_tutorial/amd_vllm_page.rst']),
        ('deployment-slurm','deployment-and-observability','Slurm 多节点启动示例','Slurm multi-node launch example',
         ['examples/tutorial/slurm/ray_on_slurm.slurm']),
        ('deployment-skypilot','deployment-and-observability','SkyPilot 集群启动示例','SkyPilot cluster launch examples',
         ['examples/tutorial/skypilot/verl-grpo.yaml','examples/tutorial/skypilot/verl-ppo.yaml']),
    ]
    for identifier, group, zh, en, sources in capabilities:
        add(identifier, group, zh, en, *sources)

    for source in sorted(paths):
        match = re.fullmatch(r'verl/checkpoint_engine/([^/]+)_checkpoint_engine\.py', source)
        if match:
            name = match.group(1)
            add('weight-sync-' + _slug(name), 'checkpoint-and-export',
                name.upper() + ' 训练/rollout 权重同步引擎',
                name.upper() + ' training/rollout weight synchronization engine', source)

    # These are documented options/extensions, explicitly not implementation or
    # acceptance assertions. Enumerate all documents in these focused categories.
    document_titles = {
        'baseline':('算法基线对照','Algorithm baseline comparisons'),
        'dapo':('DAPO 算法','DAPO algorithm'),
        'dppo':('DPPO 算法','DPPO algorithm'),
        'dro':('DRO 算法','DRO algorithm'),
        'entropy':('熵正则配置','Entropy regularization'),
        'gpg':('GPG 算法','GPG algorithm'),
        'grpo':('GRPO 算法','GRPO algorithm'),
        'opd':('在线策略蒸馏','On-policy distillation'),
        'opo':('OPO 算法','OPO algorithm'),
        'otb':('最优 token baseline','Optimal token baseline'),
        'ppo':('PPO 算法','PPO algorithm'),
        'rollout_corr':('rollout 策略偏差修正','Rollout policy correction'),
        'rollout_corr_math':('rollout 策略修正数学说明','Rollout correction mathematical guide'),
        'spin':('SPIN 扩展','SPIN extension'),
        'sppo':('SPPO 扩展','SPPO extension'),
        'agent_loop':('Agent 循环扩展','Agent loop extension'),
        'async-on-policy-distill':('异步在线蒸馏','Asynchronous on-policy distillation'),
        'attention_implementation':('注意力实现选择','Attention implementation selection'),
        'checkpoint':('checkpoint 使用指南','Checkpoint usage'),
        'deepseek_v4_integration':('DeepSeek V4 接入','DeepSeek V4 integration'),
        'delta_weight_sync':('增量权重同步','Delta weight synchronization'),
        'determinism':('确定性与复现配置','Determinism and reproducibility'),
        'dpo_extension':('DPO 扩展示例','DPO extension example'),
        'dynamic_context_parallel':('动态上下文并行','Dynamic context parallelism'),
        'dynamic_schedule':('异步训练动态资源调度','Dynamic asynchronous resource scheduling'),
        'fsdp_extension':('FSDP 自定义扩展','FSDP customization'),
        'fsdp_turbo_backend':('FSDP Turbo 配置','FSDP Turbo configuration'),
        'fully_async':('完全异步训练配置','Fully asynchronous training configuration'),
        'grafana_prometheus':('Grafana/Prometheus 监控','Grafana/Prometheus monitoring'),
        'megatron_extension':('Megatron 自定义扩展','Megatron customization'),
        'megatron_lite_backend':('Megatron Lite 配置','Megatron Lite configuration'),
        'mtp':('多 token 预测 MTP','Multi-token prediction'),
        'one_step_off':('One-step-off 配置','One-step-off configuration'),
        'placement':('训练/rollout 资源放置','Training/rollout resource placement'),
        'ppo_lora':('PPO/GRPO LoRA 微调','PPO/GRPO LoRA fine-tuning'),
        'reward_loop':('奖励循环扩展','Reward loop extension'),
        'rl_insight':('RL 指标诊断','RL metric diagnostics'),
        'rollout_trace':('rollout 轨迹追踪','Rollout tracing'),
        'rope':('RoPE 位置编码配置','RoPE position encoding configuration'),
        'skip_manager':('训练步骤跳过管理','Training-step skip management'),
        'v1_async_trainer':('V1 异步 trainer','V1 asynchronous trainer'),
        'fp8':('FP8 低精度','FP8 low precision'),
        'nvfp4_qat':('NVFP4 量化感知训练','NVFP4 quantization-aware training'),
        'transfer_queue':('训练数据传输队列','Training data transfer queue'),
        'rollout_kv_offload':('rollout KV cache 卸载','Rollout KV cache offload'),
        'multiturn':('SGLang 多轮交互','SGLang multi-turn interaction'),
        'sandbox_fusion':('SGLang 沙箱工具交互','SGLang sandbox tool interaction'),
        'search_tool_example':('搜索工具调用示例','Search-tool example'),
        'multi_modal_example':('视觉多模态训练示例','Vision multimodal training example'),
        'multinode':('多节点训练部署','Multi-node training deployment'),
    }
    focused_docs = ('docs/algo/', 'docs/advance/', 'docs/low_precision/', 'docs/data/', 'docs/sglang_multiturn/')
    extra_docs = {'docs/perf/rollout_kv_offload.md', 'docs/examples/multi_modal_example.rst',
                  'docs/start/multinode.rst'}
    for source in sorted(paths):
        if not (source.startswith(focused_docs) or source in extra_docs) or not source.endswith(('.md','.rst')):
            continue
        stem = source.rsplit('/',1)[-1].rsplit('.',1)[0]
        zh, en = document_titles.get(stem, (stem.replace('_',' '), stem.replace('_',' ').replace('-',' ')))
        add('optional-guide-' + _slug(source.removeprefix('docs/').rsplit('.',1)[0]),
            'optional-documented-features', zh + '（官方可选功能指南）',
            en + ' (official optional-feature guidance)', source)

    return sorted(records.values(), key=lambda record: (record['group'], record['id']))
